"""Query processor node: multilingual detection and English normalization."""

from __future__ import annotations

from app.config import Settings
from app.retrieval.query_processor import QueryProcessor
from app.services.llm_service import LLMServiceError
from app.workflows.state import GraphState


def make_query_processor_node(processor: QueryProcessor, settings: Settings):
    """Create the query_processor node."""

    def query_processor(state: GraphState) -> dict:
        sanitized = state.get("sanitized_query", "")
        llm_calls = int(state.get("llm_calls", 0))
        tokens_used = int(state.get("tokens_used", 0))

        try:
            processed = processor.process(sanitized)
            new_calls = llm_calls + (1 if processed.used_llm else 0)
            new_tokens = tokens_used + processed.tokens_used
            if (
                new_calls > settings.MAX_LLM_CALLS_PER_REQUEST
                or new_tokens > settings.MAX_TOKENS_PER_REQUEST
            ):
                return {"error": "request_budget_exceeded"}
            preferred = state.get("preferred_language", "auto")
            response_lang = (
                preferred if preferred in ("en", "hi", "hinglish") else processed.response_language
            )
            return {
                "normalized_query": processed.normalized_query,
                "language": response_lang,
                "intent": processed.intent,
                "llm_calls": new_calls,
                "tokens_used": new_tokens,
            }
        except LLMServiceError as exc:
            return {"error": str(exc)}

    return query_processor
