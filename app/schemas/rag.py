"""Pydantic schemas for retrieval, grounded generation, and citations."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

LanguageCode = Literal["en", "hi", "hinglish"]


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


class QueryNormalizationOutput(BaseModel):
    """Structured output from OpenAI for language classification and English normalization."""

    original_language: LanguageCode
    normalized_query: str = Field(
        description=(
            "Clean English clinical search query preserving medical terms, numbers, "
            "units, and negation."
        )
    )
    response_language: LanguageCode
    intent: str = Field(
        description=(
            "Clinical intent such as symptom_inquiry, management_guidance, "
            "diagnosis_screening, prevention, medication_info, or general_info."
        )
    )


class ProcessedQuery(BaseModel):
    """Processed query metadata returned by QueryProcessor."""

    original_query: str
    original_language: LanguageCode
    normalized_query: str
    response_language: LanguageCode
    intent: str
    used_llm: bool = False
    tokens_used: int = 0


class RAGResponse(BaseModel):
    """Final response returned by the baseline/advanced RAG pipeline."""

    query: str
    normalized_query: str = ""
    response_language: LanguageCode = "en"
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    evidence_sufficient: bool
    is_fallback: bool
    tokens_used: int = 0
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
