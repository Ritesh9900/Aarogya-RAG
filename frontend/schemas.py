"""Pydantic schemas mirroring the FastAPI backend API contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

LanguagePreference = Literal["auto", "en", "hi", "hinglish"]


class QueryRequestPayload(BaseModel):
    """Request payload sent to POST /api/v1/query."""

    query: str = Field(..., min_length=1, max_length=1500)
    language: LanguagePreference = "auto"


class CitationItem(BaseModel):
    """Verified source citation returned by FastAPI."""

    chunk_id: str
    title: str
    publisher: str
    year: str
    section: str
    page_number: int | None = None
    source_url: str


class QueryResponsePayload(BaseModel):
    """Validated response contract from POST /api/v1/query."""

    request_id: str
    answer: str
    language: str
    intent: str
    is_emergency: bool
    is_verified: bool
    is_fallback: bool
    citations: list[CitationItem] = Field(default_factory=list)
    tokens_used: int = 0
    disclaimer: str = ""


class HealthStatusPayload(BaseModel):
    """Response from GET /health/live or GET /health/ready."""

    status: str
    qdrant_connected: bool | None = None
