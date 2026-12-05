"""Compare direct multilingual retrieval vs. English-normalized retrieval consistency."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import get_settings
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.query_processor import QueryProcessor

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = ROOT_DIR / "data" / "evaluation" / "multilingual_queries.json"


def overlap_at_k(ids_a: list[str], ids_b: list[str]) -> float:
    """Compute overlap ratio |A ∩ B| / max(len(A), 1)."""
    if not ids_a:
        return 0.0
    return round(len(set(ids_a) & set(ids_b)) / len(ids_a), 4)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare direct multilingual vs. normalized English retrieval."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--yes", action="store_true", help="Skip confirmation prompt.")
    args = parser.parse_args()

    triplets = json.loads(args.dataset.read_text(encoding="utf-8"))
    print(
        f"Benchmarking {len(triplets)} EN/HI/Hinglish triplets "
        f"(~{len(triplets) * 2} OpenAI normalization calls + {len(triplets) * 5} embeddings, "
        f"estimated cost < $0.02)."
    )
    if not args.yes:
        ans = input("Proceed? [y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            print("Aborted.")
            return

    settings = get_settings()
    processor = QueryProcessor(settings=settings)
    retriever = HybridRetriever(settings=settings)

    direct_overlaps: list[float] = []
    norm_overlaps: list[float] = []
    direct_hits = 0
    norm_hits = 0
    total_non_en = 0

    for item in triplets:
        disease = item["disease"].lower()
        en_ids = [
            c.chunk_id
            for c in retriever.retrieve(item["en"], fusion_top_k=args.top_k)
        ]

        for lang_key in ("hi", "hinglish"):
            total_non_en += 1
            raw_q = item[lang_key]

            direct_chunks = retriever.retrieve(raw_q, fusion_top_k=args.top_k)
            direct_ids = [c.chunk_id for c in direct_chunks]
            direct_overlaps.append(overlap_at_k(en_ids, direct_ids))
            if any(disease in c.disease.lower() for c in direct_chunks):
                direct_hits += 1

            processed = processor.process(raw_q)
            norm_chunks = retriever.retrieve(processed.normalized_query, fusion_top_k=args.top_k)
            norm_ids = [c.chunk_id for c in norm_chunks]
            norm_overlaps.append(overlap_at_k(en_ids, norm_ids))
            if any(disease in c.disease.lower() for c in norm_chunks):
                norm_hits += 1

    report = {
        "triplets": len(triplets),
        "non_english_queries": total_non_en,
        "direct_multilingual": {
            "avg_overlap_with_english_at_k": round(sum(direct_overlaps) / total_non_en, 4),
            "disease_hit_at_k": round(direct_hits / total_non_en, 4),
        },
        "english_normalized": {
            "avg_overlap_with_english_at_k": round(sum(norm_overlaps) / total_non_en, 4),
            "disease_hit_at_k": round(norm_hits / total_non_en, 4),
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
