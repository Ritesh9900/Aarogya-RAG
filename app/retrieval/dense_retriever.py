"""Baseline dense similarity retriever backed by OpenAI embeddings and Qdrant."""

from __future__ import annotations

from qdrant_client import models

from app.config import Settings, get_settings
from app.embeddings.openai_embeddings import OpenAIEmbeddingService
from app.retrieval.vector_store import QdrantVectorStore
from app.schemas.rag import RetrievedChunk


class DenseRetriever:
    """Retrieves top-K chunks from Qdrant using OpenAI dense embeddings."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        embedding_service: OpenAIEmbeddingService | None = None,
        vector_store: QdrantVectorStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedding_service = embedding_service or OpenAIEmbeddingService(settings=self.settings)
        self.vector_store = vector_store or QdrantVectorStore(settings=self.settings)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        min_score: float = 0.0,
        query_filter: models.Filter | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and return top-K matching chunks from Qdrant."""
        if not query or not query.strip():
            return []

        k = top_k if top_k is not None else self.settings.RERANK_TOP_K
        query_vector = self.embedding_service.embed_query(query.strip())
        hits = self.vector_store.search_dense(
            query_vector,
            limit=k,
            query_filter=query_filter,
        )

        chunks: list[RetrievedChunk] = []
        for hit in hits:
            score = float(hit.score)
            if score < min_score:
                continue
            payload = hit.payload or {}
            chunks.append(
                RetrievedChunk(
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
                    text=str(payload.get("text", "")),
                    score=score,
                )
            )
        return chunks
