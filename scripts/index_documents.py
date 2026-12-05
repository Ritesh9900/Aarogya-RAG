"""CLI script to generate dense + BM25 embeddings and index chunks into Qdrant."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.config import get_settings
from app.embeddings.openai_embeddings import OpenAIEmbeddingService
from app.embeddings.sparse_embeddings import SparseEmbeddingService
from app.ingestion.metadata import ProcessedChunk
from app.retrieval.vector_store import QdrantVectorStore

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "chunks.jsonl"
EMBEDDING_COST_PER_1M_TOKENS_USD = 0.02


def load_chunks(chunks_path: Path) -> list[ProcessedChunk]:
    """Load ProcessedChunk records from a JSONL file."""
    chunks: list[ProcessedChunk] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                chunks.append(ProcessedChunk.model_validate_json(stripped))
    return chunks


def estimate_embedding_cost_usd(chunks: list[ProcessedChunk]) -> tuple[int, float]:
    """Estimate total tokens and USD cost for text-embedding-3-small."""
    total_tokens = sum(c.token_count for c in chunks)
    cost_usd = (total_tokens / 1_000_000) * EMBEDDING_COST_PER_1M_TOKENS_USD
    return total_tokens, cost_usd


def index_chunks(
    chunks: list[ProcessedChunk],
    *,
    store: QdrantVectorStore,
    dense_service: OpenAIEmbeddingService,
    sparse_service: SparseEmbeddingService,
    auto_confirm: bool = False,
) -> dict[str, int | float]:
    """Idempotently embed and upsert new or updated chunks into Qdrant."""
    store.ensure_collection()
    pending = store.filter_unchanged_chunks(chunks)
    skipped = len(chunks) - len(pending)

    if not pending:
        print(f"All {len(chunks)} chunks are already indexed and unchanged. Skipping OpenAI API calls.")
        return {"total": len(chunks), "skipped": skipped, "indexed": 0, "tokens_used": 0}

    est_tokens, est_cost = estimate_embedding_cost_usd(pending)
    print(
        f"Chunks to embed: {len(pending)} (skipping {skipped} unchanged) | "
        f"Estimated tokens: {est_tokens:,} | Estimated cost: ${est_cost:.5f}"
    )

    if not auto_confirm:
        answer = input("Proceed with OpenAI embedding generation? [y/N]: ").strip().lower()
        if answer not in ("y", "yes"):
            print("Aborted by user.")
            return {"total": len(chunks), "skipped": skipped, "indexed": 0, "tokens_used": 0}

    texts = [c.text for c in pending]
    dense_result = dense_service.embed_texts_with_usage(texts)
    sparse_vectors = sparse_service.embed_documents(texts)
    upserted = store.upsert_chunks(pending, dense_result.vectors, sparse_vectors)

    print(
        f"Indexed {upserted} chunks into '{store.collection_name}'. "
        f"API tokens consumed: {dense_result.total_tokens:,}"
    )
    return {
        "total": len(chunks),
        "skipped": skipped,
        "indexed": upserted,
        "tokens_used": dense_result.total_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Index processed chunks into Qdrant.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--yes", action="store_true", help="Skip cost confirmation prompt.")
    args = parser.parse_args()

    settings = get_settings()
    chunks = load_chunks(args.chunks)
    store = QdrantVectorStore(settings=settings)
    dense_service = OpenAIEmbeddingService(settings=settings)
    sparse_service = SparseEmbeddingService()

    index_chunks(
        chunks,
        store=store,
        dense_service=dense_service,
        sparse_service=sparse_service,
        auto_confirm=args.yes,
    )


if __name__ == "__main__":
    main()
