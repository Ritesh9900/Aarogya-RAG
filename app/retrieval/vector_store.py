"""Qdrant vector store with named dense/BM25 sparse vectors and idempotent upserts."""

from __future__ import annotations

import uuid
from typing import Any

from qdrant_client import QdrantClient, models

from app.config import Settings, get_settings
from app.embeddings.sparse_embeddings import SparseVectorData
from app.ingestion.metadata import ProcessedChunk

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"
DENSE_VECTOR_SIZE = 1536
PAYLOAD_INDEX_FIELDS = ("disease", "doc_type", "language", "publisher", "document_id")


def chunk_point_id(content_sha256: str) -> str:
    """Return a deterministic UUID5 string derived from chunk content SHA-256."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, content_sha256))


class QdrantVectorStore:
    """Manages Qdrant collection setup, idempotent indexing, and vector search."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: QdrantClient | None = None,
        dense_size: int = DENSE_VECTOR_SIZE,
    ) -> None:
        self.settings = settings or get_settings()
        self.collection_name = self.settings.QDRANT_COLLECTION
        self.dense_size = dense_size
        self.client = client or QdrantClient(url=self.settings.QDRANT_URL, timeout=30)

    def ensure_collection(self) -> None:
        """Create the Qdrant collection and payload indexes if they do not exist."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=self.dense_size,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )
            for field in PAYLOAD_INDEX_FIELDS:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )

    def filter_unchanged_chunks(
        self,
        chunks: list[ProcessedChunk],
        *,
        batch_size: int = 128,
    ) -> list[ProcessedChunk]:
        """Return only chunks not yet indexed or whose hash/version changed."""
        if not chunks or not self.client.collection_exists(self.collection_name):
            return list(chunks)

        pending: list[ProcessedChunk] = []
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            ids = [chunk_point_id(c.content_sha256) for c in batch]
            existing = self.client.retrieve(
                collection_name=self.collection_name,
                ids=ids,
                with_payload=["content_sha256", "year"],
                with_vectors=False,
            )
            existing_by_id = {str(pt.id): (pt.payload or {}) for pt in existing}
            for chunk, point_id in zip(batch, ids, strict=True):
                payload = existing_by_id.get(point_id)
                if (
                    payload is not None
                    and payload.get("content_sha256") == chunk.content_sha256
                    and payload.get("year") == chunk.year
                ):
                    continue
                pending.append(chunk)
        return pending

    def upsert_chunks(
        self,
        chunks: list[ProcessedChunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseVectorData],
        *,
        batch_size: int = 64,
    ) -> int:
        """Upsert chunks with dense + BM25 sparse vectors and full metadata payloads."""
        if not (len(chunks) == len(dense_vectors) == len(sparse_vectors)):
            raise ValueError("chunks, dense_vectors, and sparse_vectors must have equal length.")
        if not chunks:
            return 0

        self.ensure_collection()
        total_upserted = 0
        for start in range(0, len(chunks), batch_size):
            end = start + batch_size
            points: list[models.PointStruct] = []
            for chunk, dense, sparse in zip(
                chunks[start:end],
                dense_vectors[start:end],
                sparse_vectors[start:end],
                strict=True,
            ):
                payload: dict[str, Any] = chunk.model_dump()
                points.append(
                    models.PointStruct(
                        id=chunk_point_id(chunk.content_sha256),
                        vector={
                            DENSE_VECTOR_NAME: dense,
                            SPARSE_VECTOR_NAME: models.SparseVector(
                                indices=sparse.indices,
                                values=sparse.values,
                            ),
                        },
                        payload=payload,
                    )
                )
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
            total_upserted += len(points)
        return total_upserted

    def count_points(self) -> int:
        """Return total points stored in the collection."""
        if not self.client.collection_exists(self.collection_name):
            return 0
        return int(self.client.count(collection_name=self.collection_name, exact=True).count)

    def search_dense(
        self,
        query_vector: list[float],
        *,
        limit: int = 20,
        query_filter: models.Filter | None = None,
    ) -> list[models.ScoredPoint]:
        """Run dense cosine similarity search."""
        result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            using=DENSE_VECTOR_NAME,
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
        )
        return list(result.points)

    def search_sparse(
        self,
        sparse_vector: SparseVectorData,
        *,
        limit: int = 20,
        query_filter: models.Filter | None = None,
    ) -> list[models.ScoredPoint]:
        """Run BM25 sparse keyword search."""
        result = self.client.query_points(
            collection_name=self.collection_name,
            query=models.SparseVector(
                indices=sparse_vector.indices,
                values=sparse_vector.values,
            ),
            using=SPARSE_VECTOR_NAME,
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
        )
        return list(result.points)
