"""Benchmark Dense-only vs. Hybrid (RRF) vs. Hybrid + OpenAI Reranking retrieval."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from app.config import get_settings
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import OpenAIReranker
from app.schemas.rag import RetrievedChunk

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = ROOT_DIR / "data" / "evaluation" / "baseline_queries.json"


def _matches_expected_disease(chunks: list[RetrievedChunk], expected_disease: str) -> bool:
    if expected_disease == "out_of_scope":
        return True
    target = expected_disease.lower()
    return any(target in c.disease.lower() for c in chunks)


def evaluate_mode(
    mode_name: str,
    queries: list[dict],
    retrieve_fn,
) -> dict:
    """Run a retrieval mode across queries and record Hit@K, latency, and tokens."""
    in_scope = [q for q in queries if q["disease"] != "out_of_scope"]
    hits = 0
    latencies_ms: list[float] = []
    total_tokens = 0

    for item in in_scope:
        start = time.perf_counter()
        chunks, tokens = retrieve_fn(item["query"])
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies_ms.append(elapsed_ms)
        total_tokens += tokens
        if _matches_expected_disease(chunks, item["disease"]):
            hits += 1

    count = len(in_scope) or 1
    return {
        "mode": mode_name,
        "queries_evaluated": len(in_scope),
        "disease_hit_at_k": round(hits / count, 4),
        "avg_latency_ms": round(sum(latencies_ms) / count, 2),
        "total_tokens": total_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Dense, Hybrid, and Hybrid+Rerank.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--yes", action="store_true", help="Skip confirmation prompt.")
    args = parser.parse_args()

    queries = json.loads(args.dataset.read_text(encoding="utf-8"))
    in_scope_count = sum(1 for q in queries if q["disease"] != "out_of_scope")
    print(
        f"Benchmark will run 3 retrieval modes across {in_scope_count} in-scope queries "
        f"(~{in_scope_count * 3} query embeddings + {in_scope_count} OpenAI rerank calls, "
        f"estimated cost < $0.02)."
    )
    if not args.yes:
        ans = input("Proceed? [y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            print("Aborted.")
            return

    settings = get_settings()
    dense = DenseRetriever(settings=settings)
    hybrid = HybridRetriever(settings=settings)
    reranker = OpenAIReranker(settings=settings)

    results = [
        evaluate_mode(
            "dense_only",
            queries,
            lambda q: (dense.retrieve(q, top_k=settings.RERANK_TOP_K), 0),
        ),
        evaluate_mode(
            "hybrid_rrf",
            queries,
            lambda q: (
                hybrid.retrieve(
                    q,
                    retrieval_top_k=settings.RETRIEVAL_TOP_K,
                    fusion_top_k=settings.FUSION_TOP_K,
                )[: settings.RERANK_TOP_K],
                0,
            ),
        ),
        evaluate_mode(
            "hybrid_rrf_rerank",
            queries,
            lambda q: reranker.rerank(
                q,
                hybrid.retrieve(
                    q,
                    retrieval_top_k=settings.RETRIEVAL_TOP_K,
                    fusion_top_k=settings.FUSION_TOP_K,
                ),
                top_k=settings.RERANK_TOP_K,
            ),
        ),
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
