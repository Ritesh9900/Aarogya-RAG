"""Evidence grader node: assesses whether retrieved chunks support answering the query."""

from __future__ import annotations

from app.config import Settings
from app.guardrails.evidence_validator import EvidenceValidator
from app.services.llm_service import LLMServiceError
from app.workflows.state import GraphState


def make_evidence_grader_node(validator: EvidenceValidator, settings: Settings):
    """Create the evidence_grader node."""

    def evidence_grader(state: GraphState) -> dict:
        docs = state.get("retrieved_documents", [])
        if not docs:
            return {"evidence_sufficient": False}

        llm_calls = int(state.get("llm_calls", 0))
        tokens_used = int(state.get("tokens_used", 0))
        if (
            llm_calls >= settings.MAX_LLM_CALLS_PER_REQUEST
            or tokens_used >= settings.MAX_TOKENS_PER_REQUEST
        ):
            return {"evidence_sufficient": False, "error": "request_budget_exceeded"}

        query = state.get("normalized_query") or state.get("sanitized_query", "")
        try:
            res = validator.validate(query, docs)
            return {
                "evidence_sufficient": res.evidence_sufficient,
                "llm_calls": llm_calls + 1,
                "tokens_used": tokens_used + res.tokens_used,
            }
        except LLMServiceError as exc:
            return {"evidence_sufficient": False, "error": str(exc)}

    return evidence_grader
