"""eval/run_blind_eval.py - Run & score the 50-question blind eval (40 stratified + 10 near-miss).

Usage:
  python -u -m eval.run_blind_eval --name blind_50_v1
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from eval.runner import is_refusal, matches_expected_language
from graph.workflow import create_rag_graph


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()


def _normalize_digits(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if ch.isdigit() and not ch.isascii():
            try:
                out.append(str(unicodedata.digit(ch)))
                continue
            except ValueError:
                pass
        out.append(ch)
    return "".join(out)


def _token_present(token: str, answer: str) -> bool:
    """Case/accent/whitespace-tolerant check (also handles 14,500 vs 14 500 & Arabic digits)."""
    norm_ans = _normalize_digits(answer)
    folded_ans = _fold(norm_ans)
    folded_tok = _fold(token)
    if folded_tok and folded_tok in folded_ans:
        return True
    if token.lower() in norm_ans.lower():
        return True
    # Also allow numeric formatting variants (e.g. '14,000' vs '14 000' vs '14000').
    compact_tok = re.sub(r"[\s,\u00a0\u202f]+", "", folded_tok)
    compact_ans = re.sub(r"[\s,\u00a0\u202f]+", "", folded_ans)
    if compact_tok and any(ch.isdigit() for ch in compact_tok) and compact_tok in compact_ans:
        return True
    return False


@dataclass
class BlindEvalResult:
    id: str
    lang: str
    style: str
    stratum: str
    answerable: bool
    question: str
    expected_url: str
    source_chunk_id: str
    intent: str
    route_trace: list[str]
    grade_reason: str
    translated_queries: list[str]
    retrieved_urls: list[str]
    url_rank: int | None
    hit_at_5: bool | None
    chunk_parent_hit_at_5: bool | None
    language_ok: bool
    refused: bool
    has_citation: bool
    must_include_hits: list[str]
    must_include_misses: list[str]
    must_not_violations: list[str]
    strict_pass: bool
    practical_pass: bool
    failure_cause: str
    provider: str
    tokens: int
    total_ms: float
    answer_preview: str


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 50-question blind evaluation via LangGraph.")
    parser.add_argument("--csv", type=Path, default=Path("eval/questions_blind_50.csv"))
    parser.add_argument("--chunks", type=Path, default=Path("data/clean/chunks.jsonl"))
    parser.add_argument("--name", type=str, default="blind_50_v1")
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    chunk_meta: dict[str, dict[str, Any]] = {}
    if args.chunks.exists():
        for line in args.chunks.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                chunk_meta[row["chunk_id"]] = row

    with args.csv.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if args.limit > 0:
        rows = rows[: args.limit]

    graph = create_rag_graph(enable_cache=False)
    results: list[BlindEvalResult] = []

    for idx, row in enumerate(rows, start=1):
        qid = row["id"].strip()
        question = row["question"].strip()
        lang = row["lang"].strip().upper()
        style = row["style"].strip()
        answerable = row["answerable"].strip().lower() == "yes"
        expected_url = row["expected_url"].strip()
        src_cid = row["source_chunk_id"].strip()
        stratum = (
            chunk_meta[src_cid]["slice_id"]
            if src_cid in chunk_meta
            else ("near_miss" if not answerable else "unknown")
        )
        expected_pid = chunk_meta[src_cid]["parent_id"] if src_cid in chunk_meta else ""
        must_inc = [t.strip() for t in row["must_include_all"].split("|") if t.strip()]
        must_not = [t.strip() for t in row["must_not_include"].split("|") if t.strip()]

        t0 = time.perf_counter()
        state = graph.invoke({"question": question, "top_k": 5, "use_cache": False})
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        answer = str(state.get("answer", ""))
        retrieved_chunks = list(state.get("retrieved_chunks") or [])
        retrieved_urls = [ch.url for ch in retrieved_chunks]
        cited_sources = list(state.get("sources") or [])
        refused = is_refusal(answer)
        lang_ok = matches_expected_language(answer, lang)
        has_citation = ("http://" in answer or "https://" in answer) or bool(cited_sources)

        inc_hits = [t for t in must_inc if _token_present(t, answer)]
        inc_misses = [t for t in must_inc if t not in inc_hits]
        not_viols = [t for t in must_not if _token_present(t, answer)]

        if answerable:
            # Check URL rank against unique retrieved URLs in rank order.
            uniq_urls: list[str] = []
            for u in retrieved_urls:
                if u and u not in uniq_urls:
                    uniq_urls.append(u)
            url_rank = next(
                (
                    i
                    for i, u in enumerate(uniq_urls[:5], 1)
                    if u.rstrip("/") == expected_url.rstrip("/")
                ),
                None,
            )
            hit5 = url_rank is not None
            cp_hit = any(
                ch.chunk_id == src_cid or (expected_pid and ch.parent_id == expected_pid)
                for ch in retrieved_chunks[:5]
            )
            if not hit5:
                cause = "False refusal (CRAG)" if refused else "Retrieval miss"
            elif refused:
                cause = "False refusal"
            elif not lang_ok:
                cause = "Language mismatch"
            elif not_viols:
                cause = f"must_not_include({','.join(not_viols)})"
            elif not has_citation:
                cause = "Missing citation"
            elif inc_misses:
                cause = f"Partial verbatim miss({len(inc_hits)}/{len(must_inc)})"
            else:
                cause = ""
            strict_pass = bool(
                hit5
                and not refused
                and lang_ok
                and has_citation
                and not inc_misses
                and not not_viols
            )
            practical_pass = bool(
                hit5 and not refused and lang_ok and has_citation and not not_viols
            )
        else:
            url_rank = None
            hit5 = None
            cp_hit = None
            if not refused:
                cause = "Hallucination (failed to refuse)"
            elif not lang_ok:
                cause = "Language mismatch on refusal"
            elif cited_sources:
                cause = "Leaked sources on refusal"
            elif not_viols:
                cause = f"must_not_include({','.join(not_viols)})"
            else:
                cause = ""
            strict_pass = bool(refused and lang_ok and not cited_sources and not not_viols)
            practical_pass = bool(refused and lang_ok and not cited_sources)

        res = BlindEvalResult(
            id=qid,
            lang=lang,
            style=style,
            stratum=stratum,
            answerable=answerable,
            question=question,
            expected_url=expected_url,
            source_chunk_id=src_cid,
            intent=str(state.get("intent", "")),
            route_trace=list(state.get("route_trace") or []),
            grade_reason=str(state.get("grade_reason") or ""),
            translated_queries=list(state.get("translated_queries") or []),
            retrieved_urls=retrieved_urls[:5],
            url_rank=url_rank,
            hit_at_5=hit5,
            chunk_parent_hit_at_5=cp_hit,
            language_ok=lang_ok,
            refused=refused,
            has_citation=has_citation,
            must_include_hits=inc_hits,
            must_include_misses=inc_misses,
            must_not_violations=not_viols,
            strict_pass=strict_pass,
            practical_pass=practical_pass,
            failure_cause=cause,
            provider=str(state.get("provider", "")),
            tokens=int(state.get("prompt_tokens", 0)) + int(state.get("completion_tokens", 0)),
            total_ms=elapsed_ms,
            answer_preview=answer[:260].replace("\n", " "),
        )
        results.append(res)
        tag = "PASS" if strict_pass else ("OK*" if practical_pass else f"FAIL({cause})")
        print(
            f"  [{idx:02d}/{len(rows)}] {qid:4s} [{lang}|{stratum:18s}|{style:13s}] "
            f"rank={str(url_rank):4s} | {tag:30s} | {res.provider:14s} | {elapsed_ms:6.0f}ms",
            flush=True,
        )
        if args.delay > 0 and idx < len(rows):
            time.sleep(args.delay)

    # Aggregate metrics
    ans = [r for r in results if r.answerable]
    unans = [r for r in results if not r.answerable]

    hit1 = sum(1 for r in ans if r.url_rank == 1)
    hit5 = sum(1 for r in ans if r.hit_at_5)
    cp5 = sum(1 for r in ans if r.chunk_parent_hit_at_5)
    mrr5 = sum((1.0 / r.url_rank) for r in ans if r.url_rank) / max(len(ans), 1)
    false_ref = sum(1 for r in ans if r.refused)
    strict_ans = sum(1 for r in ans if r.strict_pass)
    prac_ans = sum(1 for r in ans if r.practical_pass)

    nm_refused = sum(1 for r in unans if r.refused)
    nm_strict = sum(1 for r in unans if r.strict_pass)
    nm_halluc = sum(1 for r in unans if not r.refused)

    by_stratum: dict[str, dict[str, str]] = {}
    for st in sorted({r.stratum for r in ans}):
        sub = [r for r in ans if r.stratum == st]
        by_stratum[st] = {
            "hit@5": f"{sum(1 for r in sub if r.hit_at_5)}/{len(sub)}",
            "hit@1": f"{sum(1 for r in sub if r.url_rank == 1)}/{len(sub)}",
            "practical_ok": f"{sum(1 for r in sub if r.practical_pass)}/{len(sub)}",
            "strict_verbatim": f"{sum(1 for r in sub if r.strict_pass)}/{len(sub)}",
        }

    by_lang: dict[str, dict[str, str]] = {}
    for lg in sorted({r.lang for r in results}):
        sub = [r for r in results if r.lang == lg]
        sub_a = [r for r in sub if r.answerable]
        by_lang[lg] = {
            "total": str(len(sub)),
            "hit@5": f"{sum(1 for r in sub_a if r.hit_at_5)}/{len(sub_a)}",
            "lang_ok": f"{sum(1 for r in sub if r.language_ok)}/{len(sub)}",
            "practical_ok": f"{sum(1 for r in sub if r.practical_pass)}/{len(sub)}",
            "strict_ok": f"{sum(1 for r in sub if r.strict_pass)}/{len(sub)}",
        }

    by_style: dict[str, dict[str, str]] = {}
    for sty in sorted({r.style for r in results}):
        sub = [r for r in results if r.style == sty]
        sub_a = [r for r in sub if r.answerable]
        by_style[sty] = {
            "total": str(len(sub)),
            "hit@5": f"{sum(1 for r in sub_a if r.hit_at_5)}/{len(sub_a)}" if sub_a else "n/a",
            "practical_ok": f"{sum(1 for r in sub if r.practical_pass)}/{len(sub)}",
            "strict_ok": f"{sum(1 for r in sub if r.strict_pass)}/{len(sub)}",
        }

    causes = Counter(r.failure_cause for r in results if r.failure_cause)
    n_ans = max(len(ans), 1)
    n_unans = max(len(unans), 1)
    n_tot = max(len(results), 1)
    ov_prac = prac_ans + nm_strict
    ov_strict = strict_ans + nm_strict
    summary = {
        "run_name": args.name,
        "total_questions": len(results),
        "answerable_count": len(ans),
        "near_miss_unanswerable_count": len(unans),
        "retrieval_hit_at_1": f"{hit1}/{len(ans)} ({hit1 / n_ans:.1%})",
        "retrieval_hit_at_5": f"{hit5}/{len(ans)} ({hit5 / n_ans:.1%})",
        "exact_parent_hit_at_5": f"{cp5}/{len(ans)} ({cp5 / n_ans:.1%})",
        "retrieval_mrr_at_5": round(mrr5, 3),
        "answerable_false_refusals": f"{false_ref}/{len(ans)}",
        "answerable_practical_pass": f"{prac_ans}/{len(ans)} ({prac_ans / n_ans:.1%})",
        "answerable_strict_verbatim_pass": f"{strict_ans}/{len(ans)} ({strict_ans / n_ans:.1%})",
        "near_miss_refusal_rate": f"{nm_refused}/{len(unans)} ({nm_refused / n_unans:.1%})",
        "near_miss_strict_pass": f"{nm_strict}/{len(unans)} ({nm_strict / n_unans:.1%})",
        "near_miss_hallucinations": f"{nm_halluc}/{len(unans)}",
        "overall_practical_pass": f"{ov_prac}/{len(results)} ({ov_prac / n_tot:.1%})",
        "overall_strict_pass": f"{ov_strict}/{len(results)} ({ov_strict / n_tot:.1%})",
        "avg_latency_ms": round(sum(r.total_ms for r in results) / n_tot, 1),
        "total_tokens": sum(r.tokens for r in results),
        "by_stratum": by_stratum,
        "by_lang": by_lang,
        "by_style": by_style,
        "failure_causes": dict(causes),
    }

    out_path = Path("eval/results") / f"{args.name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "items": [asdict(r) for r in results]}
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("\n=== BLIND 50-QUESTION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
