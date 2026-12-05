"""Centralized OpenAI embedding service."""

from __future__ import annotations

from typing import Any

from openai import OpenAI, OpenAIError

from app.config import Settings, get_settings


class EmbeddingServiceError(RuntimeError):
    """Raised when an OpenAI embedding call fails."""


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

    def embed_texts(self, texts: list[str], *, batch_size: int = 64) -> list[list[float]]:
        """Embed a list of texts using the configured OpenAI embedding model."""
        if not texts:
            return []
        vectors: list[list[float]] = []
        try:
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                response = self._client.embeddings.create(
                    model=self.settings.OPENAI_EMBEDDING_MODEL,
                    input=batch,
                )
                vectors.extend(list(item.embedding) for item in response.data)
            return vectors
        except OpenAIError as exc:
            raise EmbeddingServiceError(f"OpenAI embedding request failed: {exc}") from exc

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        return self.embed_texts([text])[0]
