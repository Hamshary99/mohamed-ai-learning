"""eval/runner.py - Reusable evaluation runner for Steps 14–18 (Naive vs. Advanced RAG).

Wiring:
  Input:  eval/questions.csv (30 fixed EN, FR, cross-lingual, and unanswerable questions)
  Action: run each question through RAGChain (use_cache=False so evals measure real retrieval)
          -> score Hit@1, Hit@5, MRR@5, Cross-Lingual Hit@5, Language match, Refusal & Faithfulness
  Output: JSON report in eval/results/<name>.json + concise summary & failure breakdown
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from graph.workflow import create_rag_graph
from retrieval.rag_chain import RAGChain, create_rag_chain

# Phrases indicating the LLM honestly refused an unanswerable / out-of-scope question.
REFUSAL_MARKERS = (
    "do not have",
    "don't have",
    "does not contain",
    "doesn't contain",
    "not provided",
    "not mentioned",
    "not available",
    "no information",
    "cannot answer",
    "can't answer",
    "unable to answer",
    "not specified",
    "ne dispose pas",
    "n'ai pas",
    "ne contiennent pas",
    "ne contient pas",
    "aucune information",
    "pas d'information",
    "ne mentionne pas",
    "ne mentionnent pas",
    "pas mentionne",
    "ne figure pas",
    "ne precise pas",
    "ne precisent pas",
    "ne peux pas repondre",
    "impossible de repondre",
    "n'est pas disponible",
    "n'est pas indique",
    "hors du perimetre",
)
ARABIC_REFUSAL_MARKERS = (
    "لا تتوفر لدي هذه المعلومات",
    "لا تتوفر هذه المعلومات",
    "لا توجد معلومات",
    "خارج هذا النطاق",
    "خارج نطاق",
    "لا يمكنني الإجابة",
    "غير متوفرة",
)

FRENCH_FUNCTION_WORDS = {
    "le", "la", "les", "des", "du", "un", "une", "est", "sont", "pour", "dans",
    "avec", "sur", "vous", "votre", "selon", "neoma", "par", "aux", "cette", "ce",
}
ENGLISH_FUNCTION_WORDS = {
    "the", "is", "are", "for", "with", "from", "that", "this", "and", "of",
    "to", "in", "on", "your", "students", "does", "not", "available", "based",
}


@dataclass(frozen=True)
class EvalQuestion:
    """One fixed evaluation case loaded from eval/questions.csv."""

    id: str
    question: str
    lang: str
    answerable: bool
    expected_url: str
    expected_url_substring: str
    expected_facts: tuple[str, ...]
    category: str
    expected_intent: str = "neoma_question"

    @property
    def is_cross_lingual(self) -> bool:
        return self.category.startswith(("xling_", "ar_"))


@dataclass(frozen=True)
class EvalItemResult:
    """Scored outcome for a single evaluation question."""

    id: str
    question: str
    lang: str
    answerable: bool
    category: str
    expected_url: str
    retrieved_urls: list[str]
    retrieval_rank: int | None
    retrieved_ok: bool | None
    answer_ok: bool
    language_ok: bool
    refused: bool
    failure_cause: str
    provider: str
    model: str
    tokens: int
    total_ms: float
    answer_preview: str
    intent: str = "neoma_question"
    translated_queries: list[str] | None = None


def _fold(text: str) -> str:
    """Lowercase and strip accents so FR/EN keyword checks stay resilient."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()


def load_questions(csv_path: Path = Path("eval/questions.csv")) -> list[EvalQuestion]:
    """Load the fixed evaluation question set from CSV."""
    questions: list[EvalQuestion] = []
    with csv_path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            raw_facts = (row.get("expected_facts") or "").strip()
            facts = tuple(f.strip() for f in raw_facts.split("|") if f.strip())
            questions.append(
                EvalQuestion(
                    id=row["id"].strip(),
                    question=row["question"].strip(),
                    lang=row["lang"].strip().upper(),
                    answerable=row["answerable"].strip().lower() == "yes",
                    expected_url=row["expected_url"].strip(),
                    expected_url_substring=row["expected_url_substring"].strip().lower(),
                    expected_facts=facts,
                    category=row["category"].strip(),
                    expected_intent=(row.get("expected_intent") or "neoma_question").strip(),
                )
            )
    return questions


def is_refusal(answer: str) -> bool:
    """Return True if the answer clearly states the sources lack the requested information."""
    folded = _fold(answer)
    if any(marker in folded for marker in REFUSAL_MARKERS):
        return True
    return any(marker in answer for marker in ARABIC_REFUSAL_MARKERS)


def matches_expected_language(answer: str, expected_lang: str) -> bool:
    """Verify reply matches expected language (EN, FR, or AR script detection)."""
    # Ignore the trailing Sources: URL block when counting language function words/script.
    body = re.split(r"(?im)^\s*(?:sources?|المصادر)\s*:", answer, maxsplit=1)[0]
    code = expected_lang.upper()
    if code == "AR":
        arabic_chars = re.findall(r"[\u0600-\u06FF]", body)
        return len(arabic_chars) >= 8
    words = re.findall(r"[a-z]+", _fold(body))
    fr_hits = sum(1 for w in words if w in FRENCH_FUNCTION_WORDS)
    en_hits = sum(1 for w in words if w in ENGLISH_FUNCTION_WORDS)
    if code == "FR":
        return fr_hits >= en_hits
    return en_hits >= fr_hits


def score_item(
    q: EvalQuestion,
    answer: str,
    retrieved_urls: list[str],
    *,
    actual_intent: str | None = None,
) -> tuple[int | None, bool | None, bool, bool, bool, str]:
    """Evaluate retrieval rank, routing intent, refusal, language lock, and failure cause."""
    refused = is_refusal(answer)
    language_ok = matches_expected_language(answer, q.lang)

    if q.expected_intent == "small_talk":
        if actual_intent is not None and actual_intent != "small_talk":
            return None, None, False, language_ok, refused, "Wrong intent"
        if not language_ok:
            return None, None, False, language_ok, refused, "Language mismatch"
        if retrieved_urls:
            return None, None, False, language_ok, refused, "Unexpected sources"
        return None, None, True, language_ok, refused, ""

    if not q.answerable:
        # Unanswerable / OOS questions pass when refused honestly in the user's language.
        if (
            q.expected_intent == "out_of_scope"
            and actual_intent is not None
            and actual_intent != "out_of_scope"
        ):
            return None, None, False, language_ok, refused, "Wrong intent"
        if not refused:
            return None, None, False, language_ok, refused, "Hallucination"
        if not language_ok:
            return None, None, False, language_ok, refused, "Language mismatch"
        return None, None, True, language_ok, refused, ""

    rank = next(
        (
            idx
            for idx, url in enumerate(retrieved_urls[:5], start=1)
            if q.expected_url_substring in url.lower()
        ),
        None,
    )
    retrieved_ok = rank is not None

    folded_ans = _fold(answer)
    has_fact = (
        any(
            (_fold(fact) in folded_ans if _fold(fact) else fact in answer)
            for fact in q.expected_facts
        )
        if q.expected_facts
        else True
    )
    has_citation = "http://" in answer or "https://" in answer

    if not retrieved_ok:
        return rank, False, False, language_ok, refused, "Wrong chunk retrieved"
    if not language_ok:
        return rank, True, False, language_ok, refused, "Language mismatch"
    if refused or not has_fact:
        return rank, True, False, language_ok, refused, "Other"
    if not has_citation:
        return rank, True, False, language_ok, refused, "Other"
    return rank, True, True, language_ok, refused, ""


def summarize_results(name: str, items: list[EvalItemResult]) -> dict[str, object]:
    """Aggregate Hit@1, Hit@5, MRR@5, Cross-lingual Hit@5, Refusal rate, and Answer OK rate."""
    ans_items = [it for it in items if it.answerable]
    unans_items = [it for it in items if not it.answerable]
    xling_items = [it for it in ans_items if it.category.startswith(("xling_", "ar_"))]

    hit1 = sum(1 for it in ans_items if it.retrieval_rank == 1)
    hit5 = sum(1 for it in ans_items if it.retrieved_ok)
    mrr5 = sum((1.0 / it.retrieval_rank) for it in ans_items if it.retrieval_rank) / max(
        len(ans_items), 1
    )
    xling_hit5 = sum(1 for it in xling_items if it.retrieved_ok)
    refusal_ok = sum(1 for it in unans_items if it.answer_ok)
    answer_ok = sum(1 for it in items if it.answer_ok)
    avg_ms = sum(it.total_ms for it in items) / max(len(items), 1)
    total_tokens = sum(it.tokens for it in items)

    failure_counts: dict[str, int] = {}
    for it in items:
        if it.failure_cause:
            failure_counts[it.failure_cause] = failure_counts.get(it.failure_cause, 0) + 1

    return {
        "run_name": name,
        "total_questions": len(items),
        "answerable_count": len(ans_items),
        "unanswerable_count": len(unans_items),
        "retrieval_hit_at_1": f"{hit1}/{len(ans_items)} ({hit1 / max(len(ans_items), 1):.1%})",
        "retrieval_hit_at_5": f"{hit5}/{len(ans_items)} ({hit5 / max(len(ans_items), 1):.1%})",
        "retrieval_mrr_at_5": round(mrr5, 3),
        "xling_hit_at_5": f"{xling_hit5}/{len(xling_items)}",
        "unanswerable_refusal_rate": (
            f"{refusal_ok}/{len(unans_items)} ({refusal_ok / max(len(unans_items), 1):.1%})"
        ),
        "answer_ok_rate": f"{answer_ok}/{len(items)} ({answer_ok / max(len(items), 1):.1%})",
        "avg_latency_ms": round(avg_ms, 1),
        "total_tokens": total_tokens,
        "failure_causes": failure_counts,
    }


def run_evaluation(
    questions: list[EvalQuestion],
    chain: RAGChain,
    *,
    run_name: str = "baseline_dense",
    top_k: int = 5,
    delay_seconds: float = 0.0,
    out_dir: Path = Path("eval/results"),
) -> dict[str, object]:
    """Execute all evaluation questions with cache disabled and save the scored JSON report."""
    results: list[EvalItemResult] = []

    for idx, q in enumerate(questions, start=1):
        res = chain.ask(q.question, top_k=top_k, use_cache=False)
        rank, ret_ok, ans_ok, lang_ok, refused, cause = score_item(q, res.answer, res.sources)
        item = EvalItemResult(
            id=q.id,
            question=q.question,
            lang=q.lang,
            answerable=q.answerable,
            category=q.category,
            expected_url=q.expected_url,
            retrieved_urls=res.sources,
            retrieval_rank=rank,
            retrieved_ok=ret_ok,
            answer_ok=ans_ok,
            language_ok=lang_ok,
            refused=refused,
            failure_cause=cause,
            provider=res.provider,
            model=res.model,
            tokens=res.prompt_tokens + res.completion_tokens,
            total_ms=res.total_ms,
            answer_preview=res.answer[:240].replace("\n", " "),
        )
        results.append(item)
        status = "OK" if ans_ok else f"FAIL({cause})"
        print(
            f"  [{idx:02d}/{len(questions)}] {q.id} ({q.category:22s}) | rank={str(rank):4s} "
            f"| {status:28s} | {res.provider} | {res.total_ms:.0f}ms",
            flush=True,
        )
        if delay_seconds > 0 and idx < len(questions):
            time.sleep(delay_seconds)

    summary = summarize_results(run_name, results)
    report = {"summary": summary, "items": [asdict(it) for it in results]}

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_name}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSummary ({run_name}):", json.dumps(summary, indent=2), flush=True)
    print(f"Saved report -> {out_path}", flush=True)
    return report


def run_graph_evaluation(
    questions: list[EvalQuestion],
    graph: Any,
    *,
    run_name: str = "arabic_multilang_v1",
    top_k: int = 5,
    delay_seconds: float = 0.0,
    out_dir: Path = Path("eval/results"),
) -> dict[str, object]:
    """Execute evaluation cases through the full LangGraph router (supports AR/small_talk/OOS)."""
    results: list[EvalItemResult] = []

    for idx, q in enumerate(questions, start=1):
        t0 = time.perf_counter()
        state = graph.invoke({"question": q.question, "top_k": top_k, "use_cache": False})
        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        answer = str(state.get("answer", ""))
        sources = list(state.get("sources") or [])
        actual_intent = str(state.get("intent", "neoma_question"))
        rank, ret_ok, ans_ok, lang_ok, refused, cause = score_item(
            q, answer, sources, actual_intent=actual_intent
        )
        item = EvalItemResult(
            id=q.id,
            question=q.question,
            lang=q.lang,
            answerable=q.answerable,
            category=q.category,
            expected_url=q.expected_url,
            retrieved_urls=sources,
            retrieval_rank=rank,
            retrieved_ok=ret_ok,
            answer_ok=ans_ok,
            language_ok=lang_ok,
            refused=refused,
            failure_cause=cause,
            provider=str(state.get("provider", "unknown")),
            model=str(state.get("model", "unknown")),
            tokens=int(state.get("prompt_tokens", 0)) + int(state.get("completion_tokens", 0)),
            total_ms=total_ms,
            answer_preview=answer[:240].replace("\n", " "),
            intent=actual_intent,
            translated_queries=list(state.get("translated_queries") or []),
        )
        results.append(item)
        status = "OK" if ans_ok else f"FAIL({cause})"
        print(
            f"  [{idx:02d}/{len(questions)}] {q.id} ({q.category:15s}) | "
            f"intent={actual_intent:14s} | rank={str(rank):4s} | "
            f"{status:18s} | {item.provider} | {total_ms:.0f}ms",
            flush=True,
        )
        if item.translated_queries:
            print(f"      1 EN + 1 FR -> {item.translated_queries}", flush=True)
        if delay_seconds > 0 and idx < len(questions):
            time.sleep(delay_seconds)

    summary = summarize_results(run_name, results)
    report = {"summary": summary, "items": [asdict(it) for it in results]}

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_name}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSummary ({run_name}):", json.dumps(summary, indent=2), flush=True)
    print(f"Saved report -> {out_path}", flush=True)
    return report


def main() -> None:
    """CLI entrypoint for running Steps 14–18 & multilingual LangGraph evaluations."""
    parser = argparse.ArgumentParser(description="Run fixed NEOMA RAG evaluation set.")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.csv"))
    parser.add_argument("--mode", choices=("chain", "graph"), default="chain")
    parser.add_argument("--retriever", choices=("dense", "hybrid", "advanced"), default="dense")
    parser.add_argument("--name", type=str, default="baseline_dense")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--delay", type=float, default=1.0, help="Pause between Qs (rate-limit).")
    parser.add_argument("--limit", type=int, default=0, help="Optional max questions (0 = all).")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    if args.limit > 0:
        questions = questions[: args.limit]
    if args.mode == "graph":
        graph = create_rag_graph(enable_cache=False)
        run_graph_evaluation(
            questions, graph, run_name=args.name, top_k=args.top_k, delay_seconds=args.delay
        )
    else:
        chain = create_rag_chain(retriever_mode=args.retriever, enable_cache=False)
        run_evaluation(
            questions, chain, run_name=args.name, top_k=args.top_k, delay_seconds=args.delay
        )


if __name__ == "__main__":
    main()
