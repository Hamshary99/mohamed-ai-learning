"""eval/benchmark_embeddings.py - Step 9 multilingual embedding benchmark (20 questions).

Compares zero-PyTorch cloud embedding models head-to-head on 20 verified NEOMA questions
(7 EN, 7 FR, 6 cross-lingual: 3 FR->EN and 3 EN->FR) against a 120-chunk pool drawn from
data/clean/chunks.jsonl, measuring:
- Hit@1, Hit@5 (Recall@5), MRR@5, Cross-Lingual Hit@5
- Avg query latency (ms), vector dimensions, and L2 norm (Cosine vs. Dot Product)
"""

import argparse
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from dotenv import load_dotenv


@dataclass(frozen=True)
class EvalQuery:
    """One ground-truth retrieval test case verified against actual chunk text."""

    question: str
    query_lang: str
    expected_url_substring: str
    is_cross_lingual: bool = False


EVAL_QUERIES: tuple[EvalQuery, ...] = (
    # --- 7 English -> English ---
    EvalQuery(
        question=(
            "What are the tuition fees, administrative fee, and mandatory gap semester fee "
            "for Master in Management?"
        ),
        query_lang="en",
        expected_url_substring="/programmes/master-management",
    ),
    EvalQuery(
        question=(
            "What tuition fee exemption does a CROUS Level 4 scholarship student get "
            "in PGE 2nd and 3rd years for 2026/2027?"
        ),
        query_lang="en",
        expected_url_substring="mim-support-schemes-crousscholarship-students-2026-27",
    ),
    EvalQuery(
        question=(
            "What health care and wellness services are available on NEOMA campuses "
            "for students with disabilities?"
        ),
        query_lang="en",
        expected_url_substring="/students/student-support/student-wellness",
    ),
    EvalQuery(
        question="How are the two NEOMA Reims campus sites connected by tramway?",
        query_lang="en",
        expected_url_substring="/about-neoma/campuses/reims",
    ),
    EvalQuery(
        question="How big is the NEOMA Rouen campus and what surrounds it?",
        query_lang="en",
        expected_url_substring="/about-neoma/campuses/rouen",
    ),
    EvalQuery(
        question="Does NEOMA have a permanent 100% virtual campus?",
        query_lang="en",
        expected_url_substring="/about-neoma/campuses/a-fourth-100-virtual-campus",
    ),
    EvalQuery(
        question="What is NEOMA's international ranking for Master in Management in 2026?",
        query_lang="en",
        expected_url_substring="/about-neoma/about-neoma-business-school/rankings",
    ),
    # --- 7 French -> French ---
    EvalQuery(
        question="Quels sont les frais de scolarité et les campus du Global BBA à NEOMA ?",
        query_lang="fr",
        expected_url_substring="/formations/global-bba",
    ),
    EvalQuery(
        question=(
            "Quelles solutions existent pour financer ses études à NEOMA "
            "(bourses, prêts bancaires) ?"
        ),
        query_lang="fr",
        expected_url_substring="/etudiants/accompagnement/financement-des-etudes",
    ),
    EvalQuery(
        question="Où se situe le campus de Paris de NEOMA Business School ?",
        query_lang="fr",
        expected_url_substring="/decouvrez-neoma-bs/campus/paris",
    ),
    EvalQuery(
        question=(
            "Sur quel campus se déroule le MSc Artificial Intelligence for Business "
            "à NEOMA ?"
        ),
        query_lang="fr",
        expected_url_substring="/formations/msc-artificial-intelligence-business",
    ),
    EvalQuery(
        question=(
            "Comment NEOMA aide-t-elle les étudiants dans leurs démarches administratives ?"
        ),
        query_lang="fr",
        expected_url_substring="/etudiants/aide-aux-demarches-administratives",
    ),
    EvalQuery(
        question=(
            "Quels dispositifs de soutien et exonérations existent pour les boursiers "
            "du CROUS en Programme Grande Ecole à la rentrée 2026 ?"
        ),
        query_lang="fr",
        expected_url_substring="pge-dispositifs-boursiers-crous-2026",
    ),
    EvalQuery(
        question=(
            "Quelle est la procédure interne de signalement et d'enquête pour harcèlement "
            "ou violences sexistes à NEOMA ?"
        ),
        query_lang="fr",
        expected_url_substring="procedure-neoma-harcelement",
    ),
    # --- 6 Cross-Lingual (3 FR -> EN-only + 3 EN -> FR-only) ---
    EvalQuery(
        question=(
            "Comment demander l'aide au logement CAF en France en tant qu'étudiant "
            "international à NEOMA ?"
        ),
        query_lang="fr",
        expected_url_substring="/step-7-5-housing-allowance",
        is_cross_lingual=True,
    ),
    EvalQuery(
        question=(
            "Quelle est la procédure Etudes en France pour obtenir un visa étudiant à NEOMA ?"
        ),
        query_lang="fr",
        expected_url_substring="/step-2-visa",
        is_cross_lingual=True,
    ),
    EvalQuery(
        question=(
            "Comment valider mon visa étudiant de type D après mon arrivée en France "
            "pour un séjour de plus de 3 mois ?"
        ),
        query_lang="fr",
        expected_url_substring="/step-7-3-visa-validation",
        is_cross_lingual=True,
    ),
    EvalQuery(
        question=(
            "What is NEOMA's Erasmus+ 2021-2027 strategy and policy declaration "
            "from the International Office?"
        ),
        query_lang="en",
        expected_url_substring="declaration-de-politiqueerasmus21-27",
        is_cross_lingual=True,
    ),
    EvalQuery(
        question=(
            "What are the Erasmus+ charter mobility modalities and rules for NEOMA students?"
        ),
        query_lang="en",
        expected_url_substring="erasmus_modalites.pdf",
        is_cross_lingual=True,
    ),
    EvalQuery(
        question=(
            "What is the Rouen Normandie regional student guide and the Sup'Cup "
            "inter-university sports challenge?"
        ),
        query_lang="en",
        expected_url_substring="guide-etudiant-final-web.pdf",
        is_cross_lingual=True,
    ),
)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two dense vectors."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def l2_norm(vec: list[float]) -> float:
    """Compute Euclidean (L2) norm to verify if vectors are unit-normalized."""
    return math.sqrt(sum(x * x for x in vec))


def build_benchmark_pool(
    chunks_path: Path, max_per_target: int = 3, distractors: int = 60
) -> list[dict[str, str]]:
    """Build a realistic ~120-chunk pool: target chunks + hard distractors across slices."""
    all_chunks = [
        json.loads(ln)
        for ln in chunks_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    selected: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    for q in EVAL_QUERIES:
        matches = [c for c in all_chunks if q.expected_url_substring in c["doc_url"].lower()]
        for ch in matches[:max_per_target]:
            if ch["chunk_id"] not in seen_ids:
                selected.append(ch)
                seen_ids.add(ch["chunk_id"])

    remaining = [c for c in all_chunks if c["chunk_id"] not in seen_ids]
    step = max(1, len(remaining) // max(1, distractors))
    for ch in remaining[::step][:distractors]:
        selected.append(ch)
        seen_ids.add(ch["chunk_id"])

    return selected


def _parse_gemini_retry_seconds(resp: httpx.Response, default: float = 62.0) -> float:
    """Extract retry delay seconds from a Gemini 429 response body or header."""
    header = resp.headers.get("retry-after")
    if header and header.isdigit():
        return float(header) + 1.0
    match = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', resp.text)
    if match:
        return math.ceil(float(match.group(1))) + 2.0
    return default


def embed_gemini(
    texts: list[str],
    api_key: str,
    model: str = "gemini-embedding-001",
    task_type: str = "RETRIEVAL_DOCUMENT",
    output_dim: int = 768,
) -> list[list[float]]:
    """Embed texts via Google Gemini batchEmbedContents with header auth & 429 retry."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}"
        ":batchEmbedContents"
    )
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    vectors: list[list[float]] = []
    batch_size = 50

    with httpx.Client(timeout=60.0) as client:
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            payload = {
                "requests": [
                    {
                        "model": f"models/{model}",
                        "content": {"parts": [{"text": text}]},
                        "taskType": task_type,
                        "outputDimensionality": output_dim,
                    }
                    for text in batch
                ]
            }
            for attempt in range(3):
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code == 429 and attempt < 2:
                    wait_s = _parse_gemini_retry_seconds(resp)
                    msg = resp.json().get("error", {}).get("message", "rate limited")
                    print(f"  [429] {msg[:110]} -> sleeping {wait_s:.0f}s ...")
                    time.sleep(wait_s)
                    continue
                if resp.status_code >= 400:
                    detail = resp.text[:240]
                    raise RuntimeError(f"HTTP {resp.status_code}: {detail}")
                data = resp.json()
                vectors.extend(item["values"] for item in data["embeddings"])
                break

    return vectors


def embed_openai_compatible(
    texts: list[str],
    api_key: str,
    base_url: str,
    model: str,
) -> list[list[float]]:
    """Embed texts via any OpenAI-compatible /embeddings endpoint (OpenRouter, Mistral)."""
    url = f"{base_url.rstrip('/')}/embeddings"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    vectors: list[list[float]] = []
    batch_size = 32

    with httpx.Client(timeout=60.0) as client:
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = client.post(url, headers=headers, json={"model": model, "input": batch})
            resp.raise_for_status()
            data = resp.json()
            ordered = sorted(data["data"], key=lambda item: item["index"])
            vectors.extend(item["embedding"] for item in ordered)

    return vectors


def embed_jina(
    texts: list[str],
    api_key: str,
    model: str = "jina-embeddings-v3",
    task: str = "retrieval.passage",
    dimensions: int = 768,
) -> list[list[float]]:
    """Embed texts via Jina AI /v1/embeddings with multilingual task adapters & MRL."""
    url = "https://api.jina.ai/v1/embeddings"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    vectors: list[list[float]] = []
    batch_size = 64
    total_tokens = 0

    with httpx.Client(timeout=60.0) as client:
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            payload = {
                "model": model,
                "task": task,
                "dimensions": dimensions,
                "embedding_type": "float",
                "input": batch,
            }
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}")
            data = resp.json()
            total_tokens += int(data.get("usage", {}).get("total_tokens", 0))
            ordered = sorted(data["data"], key=lambda item: item["index"])
            vectors.extend(item["embedding"] for item in ordered)

    print(f"  [jina {task}] {len(texts)} texts -> {total_tokens:,} tokens")
    return vectors


def embed_cloudflare(
    texts: list[str],
    account_id: str,
    api_token: str,
    model: str = "@cf/baai/bge-m3",
) -> list[list[float]]:
    """Embed texts via Cloudflare Workers AI REST endpoint (@cf/baai/bge-m3)."""
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"}
    vectors: list[list[float]] = []
    batch_size = 32

    with httpx.Client(timeout=60.0) as client:
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = client.post(url, headers=headers, json={"text": batch})
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}")
            data = resp.json()
            if not data.get("success", False):
                raise RuntimeError(f"Cloudflare API error: {data.get('errors')}")
            vectors.extend(data["result"]["data"])

    return vectors


def evaluate_model(
    name: str,
    pool: list[dict[str, str]],
    doc_vectors: list[list[float]],
    query_vectors: list[list[float]],
    avg_query_ms: float,
) -> dict[str, object]:
    """Compute Hit@1, Hit@5, MRR@5, Cross-Lingual Hit@1/5, dims, and vector L2 norm."""
    hit1 = 0
    hit5 = 0
    mrr5 = 0.0
    xling_total = 0
    xling_hit1 = 0
    xling_hit5 = 0
    non_top1: list[str] = []
    misses: list[str] = []

    for q, q_vec in zip(EVAL_QUERIES, query_vectors, strict=True):
        scored = [
            (cosine_similarity(q_vec, d_vec), ch["doc_url"])
            for d_vec, ch in zip(doc_vectors, pool, strict=True)
        ]
        scored.sort(key=lambda item: item[0], reverse=True)

        top_urls: list[str] = []
        for _, url in scored:
            if url not in top_urls:
                top_urls.append(url)
            if len(top_urls) == 5:
                break

        rank = next(
            (
                idx
                for idx, url in enumerate(top_urls, start=1)
                if q.expected_url_substring in url.lower()
            ),
            None,
        )
        if q.is_cross_lingual:
            xling_total += 1
        if rank == 1:
            hit1 += 1
            if q.is_cross_lingual:
                xling_hit1 += 1
        if rank is not None:
            hit5 += 1
            mrr5 += 1.0 / rank
            if q.is_cross_lingual:
                xling_hit5 += 1
            if rank > 1:
                non_top1.append(f"rank={rank}: {q.question[:50]}... (top1={top_urls[0]})")
        else:
            misses.append(f"{q.question[:55]}... (top1={top_urls[0]})")

    n = len(EVAL_QUERIES)
    avg_norm = sum(l2_norm(v) for v in doc_vectors[:10]) / min(10, len(doc_vectors))
    return {
        "model": name,
        "dims": len(doc_vectors[0]),
        "avg_l2_norm": round(avg_norm, 4),
        "hit_at_1": f"{hit1}/{n} ({hit1 / n:.0%})",
        "hit_at_5": f"{hit5}/{n} ({hit5 / n:.0%})",
        "mrr_at_5": round(mrr5 / n, 3),
        "xling_hit_at_1": f"{xling_hit1}/{xling_total}",
        "xling_hit_at_5": f"{xling_hit5}/{xling_total}",
        "avg_query_ms": round(avg_query_ms, 1),
        "non_top1": non_top1,
        "misses": misses,
    }


def run_benchmark(
    chunks_path: Path = Path("data/clean/chunks.jsonl"),
    out_path: Path = Path("eval/embedding_benchmark_results.json"),
    only: str | None = None,
) -> list[dict[str, object]]:
    """Run the 20-question Step 9 benchmark across configured cloud embedding models."""
    load_dotenv()
    pool = build_benchmark_pool(chunks_path)
    doc_texts = [c["text"] for c in pool]
    query_texts = [q.question for q in EVAL_QUERIES]
    print(
        f"Benchmark pool: {len(pool)} chunks | "
        f"{len(EVAL_QUERIES)} queries (7 EN, 7 FR, 6 FR<->EN)"
    )

    embed_key = os.getenv("EMBEDDING_API_KEY", "").strip()
    jina_key = os.getenv("JINA_API_KEY", "").strip() or (
        embed_key if embed_key.startswith("jina_") else ""
    )
    gemini_key = (
        embed_key
        if embed_key and not embed_key.startswith("jina_")
        else os.getenv("PRIMARY_CHAT_API_KEY", "").strip()
    )
    openrouter_key = os.getenv("FAST_ROUTER_API_KEY", "").strip()
    cf_account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    cf_api_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()

    candidates: list[tuple[str, object]] = []
    if cf_account_id and cf_api_token:
        candidates.append(
            (
                "cloudflare @cf/baai/bge-m3 (1024d)",
                lambda texts, is_q: embed_cloudflare(
                    texts,
                    account_id=cf_account_id,
                    api_token=cf_api_token,
                    model="@cf/baai/bge-m3",
                ),
            )
        )
    if jina_key:
        candidates.append(
            (
                "jina-embeddings-v3 (768d MRL)",
                lambda texts, is_q: embed_jina(
                    texts,
                    api_key=jina_key,
                    model="jina-embeddings-v3",
                    task="retrieval.query" if is_q else "retrieval.passage",
                    dimensions=768,
                ),
            )
        )
    if gemini_key:
        candidates.append(
            (
                "gemini-embedding-001 (768d MRL)",
                lambda texts, is_q: embed_gemini(
                    texts,
                    api_key=gemini_key,
                    model="gemini-embedding-001",
                    task_type="RETRIEVAL_QUERY" if is_q else "RETRIEVAL_DOCUMENT",
                    output_dim=768,
                ),
            )
        )
    if openrouter_key:
        candidates.append(
            (
                "nvidia/nemotron-3.5-embed-1b:free",
                lambda texts, is_q: embed_openai_compatible(
                    texts,
                    api_key=openrouter_key,
                    base_url="https://openrouter.ai/api/v1",
                    model="nvidia/nemotron-3.5-embed-1b:free",
                ),
            )
        )
        candidates.append(
            (
                "nvidia/nemotron-3.5-embed-8b:free",
                lambda texts, is_q: embed_openai_compatible(
                    texts,
                    api_key=openrouter_key,
                    base_url="https://openrouter.ai/api/v1",
                    model="nvidia/nemotron-3.5-embed-8b:free",
                ),
            )
        )

    if only:
        candidates = [(n, fn) for n, fn in candidates if only.lower() in n.lower()]

    results: list[dict[str, object]] = []
    for name, fn in candidates:
        print(f"\nRunning: {name} ...")
        try:
            doc_vecs = fn(doc_texts, False)
            t0 = time.perf_counter()
            q_vecs = fn(query_texts, True)
            elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / len(query_texts)
            res = evaluate_model(name, pool, doc_vecs, q_vecs, elapsed_ms)
            results.append(res)
            print(" ", res)
        except Exception as exc:
            print(f"  [FAILED] {name}: {exc}")

    if results:
        merged = list(results)
        if only and out_path.exists():
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            new_names = {r["model"] for r in results}
            merged = [r for r in existing if r.get("model") not in new_names] + results
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(merged, indent=2, ensure_ascii=False) + "\n"
        out_path.write_text(payload, encoding="utf-8")
        print(f"\nSaved benchmark results -> {out_path}")

    return results


def main() -> None:
    """CLI entrypoint for Step 9 embedding benchmark."""
    parser = argparse.ArgumentParser(description="Benchmark multilingual embedding models")
    parser.add_argument("--chunks", type=Path, default=Path("data/clean/chunks.jsonl"))
    parser.add_argument("--only", type=str, default=None, help="Filter model name substring")
    args = parser.parse_args()
    run_benchmark(chunks_path=args.chunks, only=args.only)


if __name__ == "__main__":
    main()
