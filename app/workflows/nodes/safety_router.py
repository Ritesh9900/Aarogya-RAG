"""Safety router node: local deterministic emergency red-flag screening."""

from __future__ import annotations

from app.guardrails.emergency_screening import EmergencyScreener
from app.workflows.state import GraphState


def make_safety_router_node(screener: EmergencyScreener):
    """Create the safety_router node."""

    def safety_router(state: GraphState) -> dict:
        if state.get("is_blocked"):
            return {"is_emergency": False}
        result = screener.screen(state.get("sanitized_query", ""))
        return {
            "is_emergency": result.is_emergency,
            "intent": "emergency" if result.is_emergency else state.get("intent", "routine"),
        }

    return safety_router
