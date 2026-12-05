"""PII anonymization using Microsoft Presidio before any external API call."""

from __future__ import annotations

from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig, RecognizerResult
from pydantic import BaseModel

from app.guardrails.pii_detector import PIIDetector, PIIEntityMatch


class MaskingResult(BaseModel):
    """Result of PII detection and masking."""

    masked_text: str
    has_pii: bool
    entity_types: list[str]
    entities_count: int


class PIIAnonymizer:
    """Masks detected PII with typed placeholders before OpenAI or Langfuse calls."""

    def __init__(self, detector: PIIDetector | None = None) -> None:
        self.detector = detector or PIIDetector()
        self._anonymizer = AnonymizerEngine()

    def mask(self, text: str) -> MaskingResult:
        """Detect and mask PII entities in text."""
        matches: list[PIIEntityMatch] = self.detector.detect(text)
        if not matches:
            return MaskingResult(
                masked_text=text,
                has_pii=False,
                entity_types=[],
                entities_count=0,
            )

        recognizer_results = [
            RecognizerResult(
                entity_type=m.entity_type,
                start=m.start,
                end=m.end,
                score=m.score,
            )
            for m in matches
        ]
        operators = {
            m.entity_type: OperatorConfig("replace", {"new_value": f"<{m.entity_type}>"})
            for m in matches
        }
        anonymized = self._anonymizer.anonymize(
            text=text,
            analyzer_results=recognizer_results,
            operators=operators,
        )
        unique_types = sorted({m.entity_type for m in matches})
        return MaskingResult(
            masked_text=anonymized.text,
            has_pii=True,
            entity_types=unique_types,
            entities_count=len(matches),
        )
