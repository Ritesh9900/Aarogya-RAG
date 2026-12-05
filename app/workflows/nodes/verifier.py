"""Response verifier node: validates citations, prescribing policy, and PII leakage."""

from __future__ import annotations

from app.guardrails.output_validator import OutputValidator
from app.workflows.state import GraphState


def make_verifier_node(output_validator: OutputValidator):
    """Create the verifier node."""

    def verifier(state: GraphState) -> dict:
        if not state.get("evidence_sufficient"):
            return {"is_verified": False, "citations": []}

        answer = state.get("generated_answer", "")
        cited_ids = state.get("cited_chunk_ids", [])
        docs = state.get("retrieved_documents", [])

        res = output_validator.validate(
            answer_text=answer,
            cited_chunk_ids=cited_ids,
            retrieved_chunks=docs,
        )
        if not res.is_valid:
            return {"is_verified": False, "citations": []}

        return {
            "is_verified": True,
            "citations": [c.model_dump() for c in res.valid_citations],
            "final_response": answer,
        }

    return verifier
