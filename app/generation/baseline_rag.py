"""Baseline dense RAG pipeline with structured output, citation mapping, and safe fallback."""

from __future__ import annotations

from app.config import Settings, get_settings
from app.generation.prompts import (
    BASELINE_SYSTEM_PROMPT,
    SAFE_FALLBACK_MESSAGE,
    build_user_prompt,
)
from app.retrieval.dense_retriever import DenseRetriever
from app.schemas.rag import (
    Citation,
    GroundedAnswerOutput,
    RAGResponse,
    RetrievedChunk,
)
from app.services.llm_service import LLMService


def map_citations(
    cited_chunk_ids: list[str],
    retrieved_chunks: list[RetrievedChunk],
) -> list[Citation]:
    """Resolve LLM-cited chunk IDs against retrieved chunks, dropping unverified IDs."""
    by_id = {chunk.chunk_id: chunk for chunk in retrieved_chunks}
    citations: list[Citation] = []
    seen: set[str] = set()
    for cid in cited_chunk_ids:
        if cid in by_id and cid not in seen:
            seen.add(cid)
            ch = by_id[cid]
            citations.append(
                Citation(
                    chunk_id=ch.chunk_id,
                    title=ch.title,
                    publisher=ch.publisher,
                    year=ch.year,
                    section=ch.section,
                    page_number=ch.page_number,
                    source_url=ch.source_url,
                )
            )
    return citations


class BaselineRAGPipeline:
    """End-to-end naive/baseline RAG pipeline using dense Qdrant search + OpenAI."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        retriever: DenseRetriever | None = None,
        llm_service: LLMService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever or DenseRetriever(settings=self.settings)
        self.llm_service = llm_service or LLMService(settings=self.settings)

    def answer(
        self,
        query: str,
        *,
        top_k: int | None = None,
        min_score: float = 0.0,
    ) -> RAGResponse:
        """Retrieve relevant chunks and generate a citation-backed answer or safe fallback."""
        chunks = self.retriever.retrieve(query, top_k=top_k, min_score=min_score)
        if not chunks:
            return RAGResponse(
                query=query,
                answer=SAFE_FALLBACK_MESSAGE,
                citations=[],
                evidence_sufficient=False,
                is_fallback=True,
                tokens_used=0,
                retrieved_chunks=[],
            )

        user_prompt = build_user_prompt(query, chunks)
        llm_result = self.llm_service.generate_structured(
            system_prompt=BASELINE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=GroundedAnswerOutput,
        )
        parsed: GroundedAnswerOutput = llm_result.parsed
        citations = map_citations(parsed.cited_chunk_ids, chunks)

        if not parsed.evidence_sufficient or not citations:
            return RAGResponse(
                query=query,
                answer=SAFE_FALLBACK_MESSAGE,
                citations=[],
                evidence_sufficient=False,
                is_fallback=True,
                tokens_used=llm_result.total_tokens,
                retrieved_chunks=chunks,
            )

        return RAGResponse(
            query=query,
            answer=parsed.answer,
            citations=citations,
            evidence_sufficient=True,
            is_fallback=False,
            tokens_used=llm_result.total_tokens,
            retrieved_chunks=chunks,
        )
