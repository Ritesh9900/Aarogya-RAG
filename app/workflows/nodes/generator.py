"""Answer generator node: produces grounded response in user's language with citations."""

from __future__ import annotations

from app.config import Settings
from app.generation.prompts import (
    BASELINE_SYSTEM_PROMPT,
    build_context_within_budget,
    build_multilingual_user_prompt,
)
from app.schemas.rag import GroundedAnswerOutput
from app.services.llm_service import LLMService, LLMServiceError
from app.workflows.state import GraphState


def make_generator_node(llm_service: LLMService, settings: Settings):
    """Create the generator node."""

    def generator(state: GraphState) -> dict:
        docs = state.get("retrieved_documents", [])
        llm_calls = int(state.get("llm_calls", 0))
        tokens_used = int(state.get("tokens_used", 0))

        if (
            llm_calls >= settings.MAX_LLM_CALLS_PER_REQUEST
            or tokens_used >= settings.MAX_TOKENS_PER_REQUEST
        ):
            return {"error": "request_budget_exceeded"}

        context_str, budgeted_docs = build_context_within_budget(
            docs, max_tokens=settings.CONTEXT_TOKEN_BUDGET
        )
        user_prompt = build_multilingual_user_prompt(
            original_query=state.get("sanitized_query", ""),
            context_str=context_str,
            response_language=state.get("language", "en"),
        )
        try:
            res = llm_service.generate_structured(
                system_prompt=BASELINE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                response_model=GroundedAnswerOutput,
            )
            parsed: GroundedAnswerOutput = res.parsed
            return {
                "retrieved_documents": budgeted_docs,
                "generated_answer": parsed.answer,
                "cited_chunk_ids": parsed.cited_chunk_ids,
                "evidence_sufficient": parsed.evidence_sufficient,
                "llm_calls": llm_calls + 1,
                "tokens_used": tokens_used + res.total_tokens,
            }
        except LLMServiceError as exc:
            return {"error": str(exc)}

    return generator
