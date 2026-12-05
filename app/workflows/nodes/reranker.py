"""Reranker node: OpenAI structured relevance ranking within request budget."""

from __future__ import annotations

from app.config import Settings
from app.retrieval.reranker import OpenAIReranker
from app.services.llm_service import LLMServiceError
from app.workflows.state import GraphState


def make_reranker_node(reranker: OpenAIReranker, settings: Settings):
    """Create the reranker node."""

    def reranker_node(state: GraphState) -> dict:
        docs = state.get("retrieved_documents", [])
        if not docs:
            return {"retrieved_documents": []}

        llm_calls = int(state.get("llm_calls", 0))
        tokens_used = int(state.get("tokens_used", 0))
        if (
            llm_calls >= settings.MAX_LLM_CALLS_PER_REQUEST
            or tokens_used >= settings.MAX_TOKENS_PER_REQUEST
        ):
            return {"retrieved_documents": docs[: settings.RERANK_TOP_K]}

        query = state.get("normalized_query") or state.get("sanitized_query", "")
        try:
            ranked, tok = reranker.rerank(query, docs, top_k=settings.RERANK_TOP_K)
            return {
                "retrieved_documents": ranked,
                "llm_calls": llm_calls + (1 if len(docs) > 1 else 0),
                "tokens_used": tokens_used + tok,
            }
        except LLMServiceError as exc:
            return {"error": str(exc)}

    return reranker_node
