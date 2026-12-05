"""Centralized OpenAI embedding service with batching and token tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from openai import OpenAI, OpenAIError

from app.config import Settings, get_settings


class EmbeddingServiceError(RuntimeError):
    """Raised when an OpenAI embedding call fails."""


@dataclass(frozen=True)
class EmbeddingBatchResult:
    """Dense embedding vectors and total API tokens consumed."""

    vectors: list[list[float]]
    total_tokens: int


class OpenAIEmbeddingService:
    """Reusable, injectable wrapper for OpenAI text embeddings."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if client is not None:
            self._client = client
        else:
            if not self.settings.OPENAI_API_KEY.strip():
                raise EmbeddingServiceError("OPENAI_API_KEY is not configured.")
            self._client = OpenAI(
                api_key=self.settings.OPENAI_API_KEY,
                timeout=30.0,
                max_retries=2,
            )

    def embed_texts_with_usage(
        self,
        texts: list[str],
        *,
        batch_size: int = 64,
    ) -> EmbeddingBatchResult:
        """Embed texts in batches and return vectors plus total API tokens used."""
        if not texts:
            return EmbeddingBatchResult(vectors=[], total_tokens=0)

        vectors: list[list[float]] = []
        total_tokens = 0
        try:
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                response = self._client.embeddings.create(
                    model=self.settings.OPENAI_EMBEDDING_MODEL,
                    input=batch,
                )
                vectors.extend(list(item.embedding) for item in response.data)
                usage = getattr(response, "usage", None)
                if usage is not None:
                    total_tokens += int(getattr(usage, "total_tokens", 0) or 0)
            return EmbeddingBatchResult(vectors=vectors, total_tokens=total_tokens)
        except OpenAIError as exc:
            raise EmbeddingServiceError(f"OpenAI embedding request failed: {exc}") from exc

    def embed_texts(self, texts: list[str], *, batch_size: int = 64) -> list[list[float]]:
        """Embed a list of texts using the configured OpenAI embedding model."""
        return self.embed_texts_with_usage(texts, batch_size=batch_size).vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        return self.embed_texts([text])[0]
