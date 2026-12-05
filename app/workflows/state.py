"""LangGraph state definition (never retains raw unmasked sensitive queries)."""

from __future__ import annotations

from typing import Any, TypedDict


class GraphState(TypedDict, total=False):
    """Shared state passed across Aarogya-RAG LangGraph nodes."""

    request_id: str
    sanitized_query: str
    preferred_language: str
    normalized_query: str
    language: str
    intent: str
    is_emergency: bool
    is_blocked: bool
    blocked_reason: str | None
    retrieved_documents: list[Any]
    evidence_sufficient: bool
    retry_count: int
    generated_answer: str
    cited_chunk_ids: list[str]
    citations: list[dict[str, Any]]
    is_verified: bool
    final_response: str
    tokens_used: int
    llm_calls: int
    error: str | None
