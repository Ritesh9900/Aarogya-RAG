"""Pydantic schemas for retrieval, grounded generation, and citations."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    """A retrieved knowledge-base chunk with score and provenance metadata."""

    chunk_id: str
    document_id: str
    title: str
    section: str
    source: str
    publisher: str
    year: str
    licence: str
    language: str
    disease: str
    doc_type: str
    page_number: int | None = None
    source_url: str
    content_sha256: str = ""
    text: str
    score: float = 0.0


class RerankOutput(BaseModel):
    """Structured output returned by the OpenAI LLM reranker."""

    ranked_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Candidate chunk_ids ordered from most relevant to least relevant.",
    )


class GroundedAnswerOutput(BaseModel):
    """Structured output returned by the LLM for grounded RAG generation."""

    answer: str = Field(
        description="Concise, evidence-backed response in the user's language, citing chunk IDs."
    )
    cited_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Exact chunk_id values from the provided context used to support the answer.",
    )
    evidence_sufficient: bool = Field(
        description="True only if the provided context directly supports answering the query."
    )


class Citation(BaseModel):
    """Resolved source citation mapped from retrieved chunk metadata."""

    chunk_id: str
    title: str
    publisher: str
    year: str
    section: str
    page_number: int | None = None
    source_url: str


class RAGResponse(BaseModel):
    """Final response returned by the baseline RAG pipeline."""

    query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    evidence_sufficient: bool
    is_fallback: bool
    tokens_used: int = 0
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
