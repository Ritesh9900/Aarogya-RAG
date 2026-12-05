"""Fallback node: returns controlled safe fallback or emergency guidance."""

from __future__ import annotations

from app.guardrails.fallback import get_fallback_response
from app.workflows.state import GraphState


def fallback_node(state: GraphState) -> dict:
    """Return a controlled language-aware fallback response."""
    lang = state.get("language", "en")
    if state.get("is_emergency"):
        reason = "emergency"
    elif state.get("is_blocked"):
        reason = "unsupported_or_blocked"
    else:
        reason = "insufficient_evidence"

    return {
        "is_verified": False,
        "citations": [],
        "final_response": get_fallback_response(reason, lang),  # type: ignore[arg-type]
    }
