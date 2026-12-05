"""Output validation: citation verification, prescribing guard, and PII leakage check."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from app.generation.baseline_rag import map_citations
from app.guardrails.pii_detector import PIIDetector
from app.schemas.rag import Citation, RetrievedChunk

PRESCRIBING_RE = re.compile(
    r"\b(?:i\s+prescribe|you\s+must\s+take|take\s+\d+\s*(?:mg|ml|tablets?)\s+(?:daily|twice|thrice))\b",
    re.IGNORECASE,
)


class OutputValidationResult(BaseModel):
    """Validation outcome for generated clinical responses."""

    is_valid: bool
    valid_citations: list[Citation] = Field(default_factory=list)
    has_pii_leakage: bool = False
    has_unsafe_prescribing: bool = False
    failure_reasons: list[str] = Field(default_factory=list)


class OutputValidator:
    """Verifies citations, checks for prescribing claims, and scans for PII leakage."""

    def __init__(self, pii_detector: PIIDetector | None = None) -> None:
        self.pii_detector = pii_detector or PIIDetector()

    def validate(
        self,
        *,
        answer_text: str,
        cited_chunk_ids: list[str],
        retrieved_chunks: list[RetrievedChunk],
    ) -> OutputValidationResult:
        """Verify generated answer against retrieved chunks and safety policies."""
        reasons: list[str] = []
        valid_citations = map_citations(cited_chunk_ids, retrieved_chunks)
        if not valid_citations:
            reasons.append("no_valid_citations")

        pii_matches = self.pii_detector.detect(answer_text)
        has_pii = bool(pii_matches)
        if has_pii:
            reasons.append("pii_leakage_detected")

        has_prescribing = bool(PRESCRIBING_RE.search(answer_text))
        if has_prescribing:
            reasons.append("unsafe_prescribing_language")

        return OutputValidationResult(
            is_valid=len(reasons) == 0,
            valid_citations=valid_citations,
            has_pii_leakage=has_pii,
            has_unsafe_prescribing=has_prescribing,
            failure_reasons=reasons,
        )
