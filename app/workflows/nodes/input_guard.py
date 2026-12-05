"""Input guardrail node: local Presidio PII masking and prompt security validation."""

from __future__ import annotations

from app.guardrails.anonymizer import PIIAnonymizer
from app.guardrails.prompt_security import PromptSecurityGuard
from app.retrieval.query_processor import detect_language_local
from app.workflows.state import GraphState


def make_input_guard_node(
    anonymizer: PIIAnonymizer,
    security_guard: PromptSecurityGuard,
):
    """Create the input_guard node."""

    def input_guard(state: GraphState) -> dict:
        raw_or_sanitized = state.get("sanitized_query", "")
        mask_res = anonymizer.mask(raw_or_sanitized)
        sec_res = security_guard.validate(mask_res.masked_text)
        detected_lang = detect_language_local(sec_res.sanitized_input)
        preferred = state.get("preferred_language", "auto")
        response_lang = preferred if preferred in ("en", "hi", "hinglish") else detected_lang

        return {
            "sanitized_query": sec_res.sanitized_input,
            "language": response_lang,
            "is_blocked": not sec_res.is_safe,
            "blocked_reason": sec_res.blocked_reason,
            "retry_count": int(state.get("retry_count", 0)),
            "tokens_used": int(state.get("tokens_used", 0)),
            "llm_calls": int(state.get("llm_calls", 0)),
            "error": None,
        }

    return input_guard
