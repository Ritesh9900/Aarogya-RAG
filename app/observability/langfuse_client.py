"""Fail-safe, privacy-aware Langfuse Cloud observability for Aarogya-RAG (Langfuse v5 SDK)."""

from __future__ import annotations

import contextvars
import logging
import time
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

from app.config import Settings, get_settings
from evaluation.custom_evaluators import estimate_cost_usd

logger = logging.getLogger("aarogya.observability")

_active_root_var: contextvars.ContextVar[Any | None] = contextvars.ContextVar(
    "aarogya_active_langfuse_root",
    default=None,
)

SENSITIVE_KEYS = frozenset(
    {"sanitized_query", "normalized_query", "generated_answer", "final_response", "query", "answer"}
)


def sanitize_trace_metadata(
    data: dict[str, Any],
    *,
    capture_raw_io: bool = False,
) -> dict[str, Any]:
    """Strip raw query/response text unless LANGFUSE_CAPTURE_RAW_IO is explicitly enabled."""
    if capture_raw_io:
        return dict(data)
    return {k: v for k, v in data.items() if k not in SENSITIVE_KEYS}


class LangfuseTracer:
    """Privacy-first Langfuse Cloud tracer with graceful no-op fallback."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client

        if self._client is None and self.is_enabled:
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=self.settings.LANGFUSE_PUBLIC_KEY,
                    secret_key=self.settings.LANGFUSE_SECRET_KEY,
                    host=self.settings.LANGFUSE_HOST,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Langfuse initialization failed; tracing disabled: %s", exc)
                self._client = None

    @property
    def is_enabled(self) -> bool:
        return bool(
            self.settings.LANGFUSE_ENABLED
            and self.settings.LANGFUSE_PUBLIC_KEY.strip()
            and self.settings.LANGFUSE_SECRET_KEY.strip()
        )

    @contextmanager
    def trace_workflow(self, *, request_id: str, name: str = "aarogya_rag_workflow"):
        """Context manager creating a per-request Langfuse span/trace without leaking PII."""
        if self._client is None or not self.settings.LANGFUSE_ENABLED:
            yield None
            return

        root_cm = None
        root_obs = None
        token = None
        start = time.perf_counter()
        try:
            root_cm = self._client.start_as_current_observation(
                name=name,
                as_type="span",
                metadata={
                    "request_id": request_id,
                    "model": self.settings.OPENAI_MODEL,
                    "embedding_model": self.settings.OPENAI_EMBEDDING_MODEL,
                    "prompt_version": self.settings.PROMPT_VERSION,
                    "capture_raw_io": self.settings.LANGFUSE_CAPTURE_RAW_IO,
                },
            )
            root_obs = root_cm.__enter__()
            token = _active_root_var.set(root_obs)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse trace start failed: %s", exc)
            root_cm = None
            root_obs = None

        try:
            yield root_obs
        finally:
            total_ms = round((time.perf_counter() - start) * 1000, 2)
            if token is not None:
                _active_root_var.reset(token)
            if root_obs is not None:
                try:
                    root_obs.update(
                        metadata={"total_latency_ms": total_ms, "request_id": request_id}
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Langfuse root update failed: %s", exc)
            if root_cm is not None:
                try:
                    root_cm.__exit__(None, None, None)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Langfuse root exit failed: %s", exc)
            try:
                if hasattr(self._client, "flush"):
                    self._client.flush()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Langfuse flush failed: %s", exc)

    def instrument_node(self, node_name: str, fn: Callable[[dict], dict]) -> Callable[[dict], dict]:
        """Wrap a LangGraph node to record execution latency and sanitized metadata."""

        def wrapped(state: dict) -> dict:
            start = time.perf_counter()
            result = fn(state)
            latency_ms = round((time.perf_counter() - start) * 1000, 2)

            root_obs = _active_root_var.get()
            if root_obs is not None and self._client is not None:
                try:
                    raw_meta = {
                        "node": node_name,
                        "latency_ms": latency_ms,
                        "model": self.settings.OPENAI_MODEL,
                        "prompt_version": self.settings.PROMPT_VERSION,
                        "language": result.get("language") or state.get("language"),
                        "intent": result.get("intent") or state.get("intent"),
                        "retry_count": result.get("retry_count", state.get("retry_count", 0)),
                        "is_emergency": result.get(
                            "is_emergency", state.get("is_emergency", False)
                        ),
                        "is_blocked": result.get("is_blocked", state.get("is_blocked", False)),
                        "is_verified": result.get("is_verified", state.get("is_verified", False)),
                        "tokens_used": result.get("tokens_used", state.get("tokens_used", 0)),
                        "estimated_cost_usd": estimate_cost_usd(
                            int(result.get("tokens_used", state.get("tokens_used", 0)) or 0)
                        ),
                        "error": result.get("error"),
                    }
                    sanitized_meta = sanitize_trace_metadata(
                        raw_meta,
                        capture_raw_io=self.settings.LANGFUSE_CAPTURE_RAW_IO,
                    )
                    child = self._client.start_observation(
                        name=node_name,
                        as_type="span",
                        metadata=sanitized_meta,
                    )
                    child.end()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Langfuse span recording failed for %s: %s", node_name, exc)

            return result

        return wrapped

    def log_eval_score(self, *, trace_id: str, name: str, value: float, comment: str = "") -> None:
        """Record an automated evaluation score (e.g., RAGAS faithfulness) on a trace."""
        if self._client is None or not self.settings.LANGFUSE_ENABLED:
            return
        try:
            self._client.create_score(
                trace_id=trace_id,
                name=name,
                value=value,
                comment=comment,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse score logging failed: %s", exc)
