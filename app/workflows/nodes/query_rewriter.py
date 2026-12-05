"""Query rewriter node for bounded Corrective RAG retrieval retries."""

from __future__ import annotations

from app.services.llm_service import LLMService, LLMServiceError
from app.workflows.state import GraphState


def make_query_rewriter_node(llm_service: LLMService):
    """Create the query_rewriter node."""

    def query_rewriter(state: GraphState) -> dict:
        current_q = state.get("normalized_query") or state.get("sanitized_query", "")
        retry_count = int(state.get("retry_count", 0))
        llm_calls = int(state.get("llm_calls", 0))

        prompt = (
            "Rewrite the following clinical search query to improve retrieval from "
            "WHO, ICMR, and MoHFW medical guidelines. Keep it concise, in English, "
            "and preserve all medical terms, numbers, and negation. Return only the rewritten query.\n\n"
            f"Query: {current_q}"
        )
        try:
            rewritten = llm_service.generate_text(prompt, max_output_tokens=120).strip()
            return {
                "normalized_query": rewritten or current_q,
                "retry_count": retry_count + 1,
                "llm_calls": llm_calls + 1,
            }
        except LLMServiceError as exc:
            return {"retry_count": retry_count + 1, "error": str(exc)}

    return query_rewriter
