"""graph/workflow.py - Step 19 LangGraph StateGraph wiring router, CRAG gate, and query expander.

Graph Topology:
  check_cache ──(HIT)──▶ END
       │ (MISS)
       ▼
  classify_intent ──(small_talk)───▶ small_talk ──▶ END
       │          ──(out_of_scope)─▶ refuse ──────▶ END
       │ (neoma_question)
       ▼
    retrieve ◀──────────────┐
       │                    │ (retry_count < max_retries)
       ▼                    │
  grade_relevance ──(weak)──┴──▶ expand_query (2 EN + 2 FR)
       │          ──(weak & exhausted)──▶ refuse ──▶ END
       │ (relevant)
       ▼
    generate ──▶ END
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from graph.nodes import GraphNodes
from graph.state import RAGState
from ingestion.indexer import DEFAULT_PARENTS_COLLECTION
from models.chat import ChatModel, create_chat_with_fallbacks
from models.observability import (
    RequestTraceLogger,
    build_langgraph_run_config,
    resolve_trace_log_path,
)
from retrieval.advanced import AdvancedRetriever, create_advanced_retriever
from retrieval.cache import (
    LiveCorpusVersion,
    SemanticQueryCache,
    compute_corpus_version,
    create_semantic_cache,
)


def build_rag_graph(
    *,
    retriever: AdvancedRetriever,
    chat_model: ChatModel,
    router_model: ChatModel | None = None,
    cache: SemanticQueryCache | None = None,
    corpus_version: str | Callable[[], str] = "v1",
    max_retries: int = 1,
) -> Any:
    """Assemble and compile the LangGraph StateGraph with conditional routing and CRAG loop."""
    nodes = GraphNodes(
        retriever=retriever,
        chat_model=chat_model,
        router_model=router_model,
        cache=cache,
        corpus_version=corpus_version,
        max_retries=max_retries,
    )

    def route_entry(state: RAGState) -> str:
        return "contextualize_question" if state.get("chat_history") else "check_cache"

    def route_after_cache(state: RAGState) -> str:
        return "end" if state.get("cache_hit") else "classify_intent"

    def route_after_intent(state: RAGState) -> str:
        intent = state.get("intent", "neoma_question")
        if intent == "small_talk":
            return "small_talk"
        if intent == "out_of_scope":
            return "refuse"
        return "retrieve"

    def route_after_grade(state: RAGState) -> str:
        if state.get("relevant"):
            return "generate"
        if state.get("retry_count", 0) < nodes.max_retries:
            return "expand_query"
        return "refuse"

    builder: StateGraph = StateGraph(RAGState)
    builder.add_node("contextualize_question", nodes.contextualize_question)
    builder.add_node("check_cache", nodes.check_cache)
    builder.add_node("classify_intent", nodes.classify_intent)
    builder.add_node("small_talk", nodes.small_talk)
    builder.add_node("retrieve", nodes.retrieve)
    builder.add_node("grade_relevance", nodes.grade_relevance)
    builder.add_node("expand_query", nodes.expand_query)
    builder.add_node("generate", nodes.generate)
    builder.add_node("refuse", nodes.refuse)

    builder.add_conditional_edges(
        START,
        route_entry,
        {"contextualize_question": "contextualize_question", "check_cache": "check_cache"},
    )
    builder.add_edge("contextualize_question", "check_cache")
    builder.add_conditional_edges(
        "check_cache",
        route_after_cache,
        {"end": END, "classify_intent": "classify_intent"},
    )
    builder.add_conditional_edges(
        "classify_intent",
        route_after_intent,
        {"small_talk": "small_talk", "refuse": "refuse", "retrieve": "retrieve"},
    )
    builder.add_edge("retrieve", "grade_relevance")
    builder.add_conditional_edges(
        "grade_relevance",
        route_after_grade,
        {"generate": "generate", "expand_query": "expand_query", "refuse": "refuse"},
    )
    builder.add_edge("expand_query", "retrieve")
    builder.add_edge("small_talk", END)
    builder.add_edge("generate", END)
    builder.add_edge("refuse", END)

    return builder.compile()


def create_rag_graph(
    *,
    chunks_path: Path | None = None,
    parents_path: Path | None = None,
    enable_cache: bool | None = None,
    max_retries: int = 1,
) -> Any:
    """Factory wiring All-in-Qdrant AdvancedRetriever, FallbackChat, FAST_ROUTER & Cache."""
    retriever = create_advanced_retriever(chunks_path=chunks_path, parents_path=parents_path)
    chat_model = create_chat_with_fallbacks()
    # Utility chain: Gemini Flash Lite first so Cloudflare's 10,000 daily free Neurons stay
    # reserved strictly for bge-m3 embeddings & emergency fallback (never starved by routing).
    router_model = create_chat_with_fallbacks(
        roles=("PRIMARY_CHAT", "FAST_ROUTER", "FALLBACK_CHAT")
    )
    cache = create_semantic_cache(
        client=retriever.client,
        dimensions=retriever.embedder.dimensions,
        enabled=enable_cache,
    )
    parents_collection = os.getenv("QDRANT_PARENTS_COLLECTION", DEFAULT_PARENTS_COLLECTION).strip()
    corpus_version: str | Callable[[], str] = (
        compute_corpus_version(chunks_path)
        if chunks_path is not None
        else LiveCorpusVersion(client=retriever.client, parents_collection=parents_collection)
    )
    return build_rag_graph(
        retriever=retriever,
        chat_model=chat_model,
        router_model=router_model,
        cache=cache,
        corpus_version=corpus_version,
        max_retries=max_retries,
    )


def format_graph_result(question: str, result: dict[str, Any]) -> str:
    """Format one graph invocation with chunk scores, CRAG tier, expansions, answer, and metrics."""
    lines = [
        "=" * 88,
        f"Query:    {question}",
        f"Route:    {' -> '.join(result.get('route_trace', []))}",
        (
            f"Intent:   {result.get('intent')} | Lang: {result.get('lang')} | "
            f"Cache: {result.get('cache_hit')}"
        ),
    ]

    chunks = result.get("retrieved_chunks") or []
    if chunks:
        lines.append(f"Retrieved Chunks (top {len(chunks)}):")
        for idx, ch in enumerate(chunks, start=1):
            sec = f" — {ch.section}" if ch.section else ""
            lines.append(f"  #{idx} score={ch.score:.3f} [{ch.lang}] {ch.title}{sec}")
            lines.append(f"     {ch.url}")

    if result.get("grade_reason"):
        reason = str(result.get("grade_reason"))
        tier = (
            "Tier 1 (score gate)"
            if reason.startswith(("score_gate_pass", "low_retrieval_score"))
            else "Tier 2 (LLM judge)"
        )
        lines.append(f"CRAG:     relevant={result.get('relevant')} | {tier} | {reason}")

    if result.get("rewritten_question"):
        lines.append(f"Rewritten: {result['rewritten_question']}")

    if result.get("translated_queries"):
        lines.append("Translated Queries (1 EN + 1 FR):")
        for idx, tq in enumerate(result["translated_queries"], start=1):
            lines.append(f"  {idx}. {tq}")

    if result.get("expanded_queries"):
        lines.append("Expanded Queries (2 EN + 2 FR):")
        for idx, eq in enumerate(result["expanded_queries"], start=1):
            lines.append(f"  {idx}. {eq}")

    lines.extend(
        [
            "-" * 88,
            str(result.get("answer", "")),
            "-" * 88,
            (
                f"Provider: {result.get('provider')}/{result.get('model')} | "
                f"Tokens: {result.get('prompt_tokens', 0)}+"
                f"{result.get('completion_tokens', 0)} | "
                f"Retries: {result.get('retry_count', 0)}"
            ),
            f"Timings:  {result.get('stage_timings_ms')}",
        ]
    )
    if result.get("sources"):
        lines.append("Sources:")
        for url in result["sources"]:
            lines.append(f"  - {url}")
    lines.append("=" * 88)
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint to run one question through the compiled LangGraph workflow."""
    parser = argparse.ArgumentParser(description="Run Step 19 LangGraph Agentic RAG workflow.")
    parser.add_argument("question", type=str, help="User message in English or French.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--stream", action="store_true", help="Stream answer tokens live to stdout."
    )
    args = parser.parse_args()

    graph = create_rag_graph(enable_cache=not args.no_cache)
    run_config = build_langgraph_run_config(metadata={"entrypoint": "cli", "stream": args.stream})
    if args.stream:
        run_config.setdefault("configurable", {})["on_token"] = lambda delta: print(
            delta, end="", flush=True
        )
        print()
    result = graph.invoke(
        {"question": args.question, "top_k": args.top_k, "use_cache": not args.no_cache},
        config=run_config,
    )
    if args.stream:
        print("\n")
    trace = RequestTraceLogger(resolve_trace_log_path()).record_from_state(
        args.question,
        result,
        trace_id=run_config["run_id"],
    )
    print("\n" + format_graph_result(args.question, result))
    print(f"Trace ID: {trace.trace_id} | LangSmith enabled: {trace.langsmith_enabled}")


if __name__ == "__main__":
    main()
