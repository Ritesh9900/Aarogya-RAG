"""Hybrid retriever combining OpenAI dense search, FastEmbed BM25, RRF, and metadata filters."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from qdrant_client import models

from app.config import Settings, get_settings
from app.embeddings.openai_embeddings import OpenAIEmbeddingService
from app.embeddings.sparse_embeddings import SparseEmbeddingService
from app.retrieval.vector_store import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME, QdrantVectorStore
from app.schemas.rag import RetrievedChunk


def build_metadata_filter(
    *,
    disease: str | None = None,
    doc_type: str | None = None,
    language: str | None = None,
    publisher: str | None = None,
) -> models.Filter | None:
    """Build a Qdrant payload Filter from optional metadata criteria."""
    conditions: list[models.Condition] = []
    for field, value in (
        ("disease", disease),
        ("doc_type", doc_type),
        ("language", language),
        ("publisher", publisher),
    ):
        if value and value.strip():
            conditions.append(
                models.FieldCondition(
                    key=field,
                    match=models.MatchValue(value=value.strip()),
                )
            )
    if not conditions:
        return None
    return models.Filter(must=conditions)


def _scored_point_to_chunk(hit: Any) -> RetrievedChunk:
    payload = hit.payload or {}
    return RetrievedChunk(
        chunk_id=str(payload.get("chunk_id", hit.id)),
        document_id=str(payload.get("document_id", "")),
        title=str(payload.get("title", "")),
        section=str(payload.get("section", "General")),
        source=str(payload.get("source", "")),
        publisher=str(payload.get("publisher", "")),
        year=str(payload.get("year", "")),
        licence=str(payload.get("licence", "")),
        language=str(payload.get("language", "en")),
        disease=str(payload.get("disease", "")),
        doc_type=str(payload.get("doc_type", "")),
        page_number=payload.get("page_number"),
        source_url=str(payload.get("source_url", "")),
        content_sha256=str(payload.get("content_sha256", "")),
        text=str(payload.get("text", "")),
        score=float(getattr(hit, "score", 0.0)),
    )


def deduplicate_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Remove duplicate chunks by content_sha256 (or chunk_id fallback)."""
    seen: set[str] = set()
    unique: list[RetrievedChunk] = []
    for chunk in chunks:
        key = chunk.content_sha256 or chunk.chunk_id
        if key not in seen:
            seen.add(key)
            unique.append(chunk)
    return unique


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    *,
    k: int = 60,
    top_n: int = 10,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked chunk lists using Reciprocal Rank Fusion (1 / (k + rank))."""
    scores: dict[str, float] = defaultdict(float)
    by_key: dict[str, RetrievedChunk] = {}

    for chunks in ranked_lists:
        for rank, chunk in enumerate(chunks, start=1):
            key = chunk.content_sha256 or chunk.chunk_id
            scores[key] += 1.0 / (k + rank)
            if key not in by_key:
                by_key[key] = chunk

    ordered_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:top_n]
    return [
        by_key[key].model_copy(update={"score": round(scores[key], 6)})
        for key in ordered_keys
    ]


class HybridRetriever:
    """Qdrant hybrid retriever using Prefetch (dense + BM25) and RRF fusion."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        embedding_service: OpenAIEmbeddingService | None = None,
        sparse_service: SparseEmbeddingService | None = None,
        vector_store: QdrantVectorStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedding_service = embedding_service or OpenAIEmbeddingService(settings=self.settings)
        self.sparse_service = sparse_service or SparseEmbeddingService()
        self.vector_store = vector_store or QdrantVectorStore(settings=self.settings)

    def retrieve(
        self,
        query: str,
        *,
        retrieval_top_k: int | None = None,
        fusion_top_k: int | None = None,
        query_filter: models.Filter | None = None,
    ) -> list[RetrievedChunk]:
        """Run dense + sparse prefetch in Qdrant and return deduplicated RRF-fused chunks."""
        if not query or not query.strip():
            return []

        per_branch_k = (
            retrieval_top_k if retrieval_top_k is not None else self.settings.RETRIEVAL_TOP_K
        )
        fused_k = fusion_top_k if fusion_top_k is not None else self.settings.FUSION_TOP_K

        cleaned_query = query.strip()
        dense_vec = self.embedding_service.embed_query(cleaned_query)
        sparse_vec = self.sparse_service.embed_query(cleaned_query)

        result = self.vector_store.client.query_points(
            collection_name=self.vector_store.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vec,
                    using=DENSE_VECTOR_NAME,
                    limit=per_branch_k,
                    filter=query_filter,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_vec.indices,
                        values=sparse_vec.values,
                    ),
                    using=SPARSE_VECTOR_NAME,
                    limit=per_branch_k,
                    filter=query_filter,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=fused_k,
            with_payload=True,
        )

        chunks = [_scored_point_to_chunk(hit) for hit in result.points]
        return deduplicate_chunks(chunks)[:fused_k]
