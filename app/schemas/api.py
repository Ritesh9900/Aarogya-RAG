"""Pydantic request and response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

EDUCATIONAL_DISCLAIMER = (
    "Aarogya-RAG is an educational healthcare information prototype grounded in official "
    "WHO, ICMR, and MoHFW sources. It is not a medical diagnosis, triage, or prescribing tool."
)


class QueryRequest(BaseModel):
    """Incoming clinical advisory query."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=1500,
        description="Synthetic or user healthcare question in English, Hindi, or Hinglish.",
        examples=["Diabetes ke common symptoms kya hain?"],
    )
    language: Literal["auto", "en", "hi", "hinglish"] = Field(
        default="auto",
        description="Preferred response language ('auto' uses automatic detection).",
    )


class CitationOut(BaseModel):
    """Verified source citation returned to the client."""

    chunk_id: str
    title: str
    publisher: str
    year: str
    section: str
    page_number: int | None = None
    source_url: str


class QueryResponse(BaseModel):
    """Structured response returned by POST /api/v1/query."""

    request_id: str
    answer: str
    language: str
    intent: str
    is_emergency: bool
    is_verified: bool
    is_fallback: bool
    citations: list[CitationOut] = Field(default_factory=list)
    tokens_used: int = 0
    disclaimer: str = EDUCATIONAL_DISCLAIMER


class HealthResponse(BaseModel):
    """Liveness and readiness probe response."""

    status: str
    qdrant_connected: bool | None = None


class ErrorResponse(BaseModel):
    """Standardized error payload without leaking internal traces or PII."""

    request_id: str
    error: str
    detail: str
