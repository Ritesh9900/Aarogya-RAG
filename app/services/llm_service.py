"""Centralized OpenAI LLM service layer."""

from __future__ import annotations

from typing import Any

from openai import OpenAI, OpenAIError

from app.config import Settings, get_settings


class LLMServiceError(RuntimeError):
    """Raised when an OpenAI LLM call fails."""


class LLMService:
    """Reusable, injectable wrapper for OpenAI LLM inference."""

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
                raise LLMServiceError("OPENAI_API_KEY is not configured.")
            self._client = OpenAI(
                api_key=self.settings.OPENAI_API_KEY,
                timeout=30.0,
                max_retries=2,
            )

    def generate_text(
        self,
        prompt: str,
        *,
        model: str | None = None,
        max_output_tokens: int = 500,
    ) -> str:
        """Generate a text response via the OpenAI Responses API."""
        target_model = model or self.settings.OPENAI_MODEL
        try:
            response = self._client.responses.create(
                model=target_model,
                input=prompt,
                max_output_tokens=max_output_tokens,
                store=False,
            )
            return str(response.output_text)
        except OpenAIError as exc:
            raise LLMServiceError(f"OpenAI LLM request failed: {exc}") from exc
