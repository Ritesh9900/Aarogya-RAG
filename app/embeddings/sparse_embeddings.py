"""Lightweight CPU BM25 sparse embedding service powered by FastEmbed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SparseVectorData:
    """Sparse vector representation compatible with Qdrant SparseVector."""

    indices: list[int]
    values: list[float]


class SparseEmbeddingService:
    """Injectable BM25 sparse encoder using Qdrant/bm25 via FastEmbed."""

    def __init__(
        self,
        model_name: str = "Qdrant/bm25",
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self._model = model

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed import SparseTextEmbedding

            self._model = SparseTextEmbedding(model_name=self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[SparseVectorData]:
        """Generate BM25 sparse vectors for a list of document chunks."""
        if not texts:
            return []
        model = self._get_model()
        results: list[SparseVectorData] = []
        for emb in model.embed(texts):
            results.append(
                SparseVectorData(
                    indices=[int(i) for i in emb.indices],
                    values=[float(v) for v in emb.values],
                )
            )
        return results

    def embed_query(self, text: str) -> SparseVectorData:
        """Generate a BM25 sparse vector for a single query string."""
        model = self._get_model()
        emb = next(iter(model.query_embed(text)))
        return SparseVectorData(
            indices=[int(i) for i in emb.indices],
            values=[float(v) for v in emb.values],
        )
