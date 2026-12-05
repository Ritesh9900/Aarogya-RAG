"""Advanced RAG pipeline: Multilingual QueryProcessor + Hybrid Qdrant + RRF + Reranking."""

from __future__ import annotations

from qdrant_client import models

from app.config import Settings, get_settings
from app.generation.baseline_rag import map_citations
from app.generation.prompts import (
    BASELINE_SYSTEM_PROMPT,
    SAFE_FALLBACK_MESSAGE,
    build_context_within_budget,
    build_multilingual_user_prompt,
)
from app.retrieval.hybrid_retriever import HybridRetriever, build_metadata_filter
from app.retrieval.query_processor import QueryProcessor
from app.retrieval.reranker import OpenAIReranker
from app.schemas.rag import GroundedAnswerOutput, RAGResponse
from app.services.llm_service import LLMService


class AdvancedRAGPipeline:
    """Upgraded RAG pipeline with cross-lingual normalization, hybrid search, and reranking."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        query_processor: QueryProcessor | None = None,
        hybrid_retriever: HybridRetriever | None = None,
        reranker: OpenAIReranker | None = None,
        llm_service: LLMService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm_service = llm_service or LLMService(settings=self.settings)
        self.query_processor = query_processor or QueryProcessor(
            settings=self.settings,
            llm_service=self.llm_service,
        )
        self.hybrid_retriever = hybrid_retriever or HybridRetriever(settings=self.settings)
        self.reranker = reranker or OpenAIReranker(
            settings=self.settings,
            llm_service=self.llm_service,
        )

    def answer(
        self,
        query: str,
        *,
        retrieval_top_k: int | None = None,
        fusion_top_k: int | None = None,
        rerank_top_k: int | None = None,
        enable_rerank: bool = True,
        disease: str | None = None,
        doc_type: str | None = None,
        language: str | None = None,
        publisher: str | None = None,
        context_token_budget: int | None = None,
    ) -> RAGResponse:
        """Normalize query, run hybrid retrieval + optional rerank, and answer in user language."""
        processed = self.query_processor.process(query)
        search_query = processed.normalized_query or query

        query_filter: models.Filter | None = build_metadata_filter(
            disease=disease,
            doc_type=doc_type,
            language=language,
            publisher=publisher,
        )
        fused = self.hybrid_retriever.retrieve(
            search_query,
            retrieval_top_k=retrieval_top_k,
            fusion_top_k=fusion_top_k,
            query_filter=query_filter,
        )
        if not fused:
            return RAGResponse(
                query=query,
                normalized_query=search_query,
                response_language=processed.response_language,
                answer=SAFE_FALLBACK_MESSAGE,
                citations=[],
                evidence_sufficient=False,
                is_fallback=True,
                tokens_used=processed.tokens_used,
                retrieved_chunks=[],
            )

        final_k = rerank_top_k if rerank_top_k is not None else self.settings.RERANK_TOP_K
        rerank_tokens = 0
        if enable_rerank:
            selected, rerank_tokens = self.reranker.rerank(search_query, fused, top_k=final_k)
        else:
            selected = fused[:final_k]

        budget = (
            context_token_budget
            if context_token_budget is not None
            else self.settings.CONTEXT_TOKEN_BUDGET
        )
        context_str, budgeted_chunks = build_context_within_budget(selected, max_tokens=budget)
        user_prompt = build_multilingual_user_prompt(
            original_query=query,
            context_str=context_str,
            response_language=processed.response_language,
        )

        llm_result = self.llm_service.generate_structured(
            system_prompt=BASELINE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=GroundedAnswerOutput,
        )
        total_tokens = processed.tokens_used + rerank_tokens + llm_result.total_tokens
        parsed: GroundedAnswerOutput = llm_result.parsed
        citations = map_citations(parsed.cited_chunk_ids, budgeted_chunks)

        if not parsed.evidence_sufficient or not citations:
            return RAGResponse(
                query=query,
                normalized_query=search_query,
                response_language=processed.response_language,
                answer=SAFE_FALLBACK_MESSAGE,
                citations=[],
                evidence_sufficient=False,
                is_fallback=True,
                tokens_used=total_tokens,
                retrieved_chunks=budgeted_chunks,
            )

        return RAGResponse(
            query=query,
            normalized_query=search_query,
            response_language=processed.response_language,
            answer=parsed.answer,
            citations=citations,
            evidence_sufficient=True,
            is_fallback=False,
            tokens_used=total_tokens,
            retrieved_chunks=budgeted_chunks,
        )
