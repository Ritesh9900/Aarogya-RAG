"""Centralized OpenAI LLM service layer with timeouts, retries, and usage tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import OpenAI, OpenAIError
from pydantic import BaseModel

from app.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


class LLMServiceError(RuntimeError):
    """Raised when an OpenAI LLM call fails."""


@dataclass(frozen=True)
class StructuredLLMResult:
    """Structured Pydantic output alongside token usage."""

    parsed: Any
    total_tokens: int


def _extract_total_tokens(raw_message: Any) -> int:
    """Extract total_tokens from LangChain AIMessage metadata if present."""
    usage_meta = getattr(raw_message, "usage_metadata", None)
    if isinstance(usage_meta, dict) and "total_tokens" in usage_meta:
        return int(usage_meta["total_tokens"] or 0)
    resp_meta = getattr(raw_message, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
        if isinstance(token_usage, dict):
            return int(token_usage.get("total_tokens", 0) or 0)
    return 0


class LLMService:
    """Reusable, injectable wrapper for OpenAI LLM inference and structured outputs."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: Any | None = None,
        chat_model: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client
        self._chat_model = chat_model

        if self._client is None and self._chat_model is None:
            if not self.settings.OPENAI_API_KEY.strip():
                raise LLMServiceError("OPENAI_API_KEY is not configured.")
            self._client = OpenAI(
                api_key=self.settings.OPENAI_API_KEY,
                timeout=30.0,
                max_retries=2,
            )

    def _get_chat_model(self, *, model: str | None = None, temperature: float | None = None) -> Any:
        if self._chat_model is not None:
            return self._chat_model
        if not self.settings.OPENAI_API_KEY.strip():
            raise LLMServiceError("OPENAI_API_KEY is not configured.")
        kwargs: dict[str, Any] = {
            "model": model or self.settings.OPENAI_MODEL,
            "api_key": self.settings.OPENAI_API_KEY,
            "timeout": 30.0,
            "max_retries": 2,
            "use_responses_api": True,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        self._chat_model = ChatOpenAI(**kwargs)
        return self._chat_model

    def generate_text(
        self,
        prompt: str,
        *,
        model: str | None = None,
        max_output_tokens: int = 500,
    ) -> str:
        """Generate a text response via the OpenAI Responses API."""
        if self._client is None:
            if not self.settings.OPENAI_API_KEY.strip():
                raise LLMServiceError("OPENAI_API_KEY is not configured.")
            self._client = OpenAI(
                api_key=self.settings.OPENAI_API_KEY,
                timeout=30.0,
                max_retries=2,
            )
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

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        model: str | None = None,
        temperature: float | None = None,
    ) -> StructuredLLMResult:
        """Generate a validated Pydantic structured output with token tracking."""
        chat = self._get_chat_model(model=model, temperature=temperature)
        try:
            structured = chat.with_structured_output(response_model, include_raw=True)
            result = structured.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ]
            )
            if isinstance(result, dict) and "parsed" in result:
                parsed = result["parsed"]
                if parsed is None:
                    parsing_err = result.get("parsing_error")
                    raise LLMServiceError(f"Structured output parsing failed: {parsing_err}")
                tokens = _extract_total_tokens(result.get("raw"))
                return StructuredLLMResult(parsed=parsed, total_tokens=tokens)
            return StructuredLLMResult(parsed=result, total_tokens=0)
        except (OpenAIError, ValueError, TypeError) as exc:
            raise LLMServiceError(f"OpenAI structured request failed: {exc}") from exc
