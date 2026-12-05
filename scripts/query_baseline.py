"""CLI for running synthetic healthcare queries against the baseline RAG pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.generation.baseline_rag import BaselineRAGPipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = ROOT_DIR / "data" / "evaluation" / "baseline_queries.json"


def _print_response(resp) -> None:
    print(f"\nQuery: {resp.query}")
    print(f"Fallback: {resp.is_fallback} | Tokens used: {resp.tokens_used}")
    print(f"Answer:\n{resp.answer}\n")
    if resp.citations:
        print("Citations:")
        for c in resp.citations:
            page_info = f"p.{c.page_number}" if c.page_number is not None else "web"
            print(f"  - [{c.chunk_id}] {c.publisher} — {c.title} ({c.section}, {page_info})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Query Aarogya-RAG baseline pipeline.")
    parser.add_argument("--query", type=str, help="Single synthetic query to run.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve.")
    parser.add_argument(
        "--dataset",
        type=Path,
        help="Optional JSON file of synthetic queries to benchmark.",
    )
    args = parser.parse_args()

    pipeline = BaselineRAGPipeline()

    if args.query:
        _print_response(pipeline.answer(args.query, top_k=args.top_k))
        return

    if args.dataset:
        items = json.loads(args.dataset.read_text(encoding="utf-8"))
        for item in items:
            _print_response(pipeline.answer(item["query"], top_k=args.top_k))
        return

    print("Aarogya-RAG Baseline CLI (type 'exit' to quit)")
    while True:
        user_q = input("\nSynthetic Query> ").strip()
        if not user_q or user_q.lower() in ("exit", "quit"):
            break
        _print_response(pipeline.answer(user_q, top_k=args.top_k))


if __name__ == "__main__":
    main()
