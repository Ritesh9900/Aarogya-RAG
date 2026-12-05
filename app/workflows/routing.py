"""Deterministic conditional edge routing for the Aarogya-RAG StateGraph."""

from __future__ import annotations

from app.config import Settings
from app.workflows.state import GraphState


def route_after_safety(state: GraphState) -> str:
    """Route to emergency/blocked fallback or continue to query_processor."""
    if state.get("is_emergency") or state.get("is_blocked") or state.get("error"):
        return "fallback"
    return "query_processor"


def route_after_evidence(state: GraphState, *, settings: Settings) -> str:
    """Route to generator if evidence is sufficient, query_rewriter if retries remain, else fallback."""
    if state.get("error"):
        return "fallback"
    if state.get("evidence_sufficient"):
        return "generator"
    retries = int(state.get("retry_count", 0))
    llm_calls = int(state.get("llm_calls", 0))
    tokens_used = int(state.get("tokens_used", 0))
    within_budget = (
        llm_calls < settings.MAX_LLM_CALLS_PER_REQUEST
        and tokens_used < settings.MAX_TOKENS_PER_REQUEST
    )
    if retries < settings.MAX_RETRIEVAL_RETRIES and within_budget:
        return "query_rewriter"
    return "fallback"


def route_after_verifier(state: GraphState) -> str:
    """End workflow if verified, otherwise route to safe fallback."""
    if state.get("is_verified") and not state.get("error"):
        return "end"
    return "fallback"
