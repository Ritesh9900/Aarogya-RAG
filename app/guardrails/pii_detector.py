"""Microsoft Presidio PII detector with lightweight NLP and Indian/multilingual recognizers."""

from __future__ import annotations

import spacy
from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpArtifacts, NlpEngine
from pydantic import BaseModel


class BlankSpacyNlpEngine(NlpEngine):
    """Lightweight spaCy blank-model NlpEngine (avoids 500MB transformer/spacy downloads)."""

    def __init__(self, languages: tuple[str, ...] = ("en", "hi")) -> None:
        self._nlp = spacy.blank("en")
        self._languages = languages

    def load(self) -> None:
        return None

    def is_loaded(self) -> bool:
        return True

    def process_text(self, text: str, language: str) -> NlpArtifacts:
        doc = self._nlp(text)
        return NlpArtifacts(
            entities=[],
            tokens=doc,
            tokens_indices=[t.idx for t in doc],
            lemmas=[t.text.lower() for t in doc],
            nlp_engine=self,
            language=language,
        )

    def process_batch(
        self, texts: list[str], language: str, **kwargs: object
    ) -> list[tuple[str, NlpArtifacts]]:
        return [(t, self.process_text(t, language)) for t in texts]

    def is_stopword(self, word: str, language: str) -> bool:
        return False

    def is_punct(self, word: str, language: str) -> bool:
        return word in ".,;:!?()[]{}\"'"

    def get_supported_entities(self) -> list[str]:
        return []

    def get_supported_languages(self) -> list[str]:
        return list(self._languages)


class PIIEntityMatch(BaseModel):
    """Detected PII entity metadata (never stores raw sensitive text in logs)."""

    entity_type: str
    start: int
    end: int
    score: float


def _build_indian_recognizers() -> list[PatternRecognizer]:
    """Create custom Presidio PatternRecognizers for Indian & multilingual PII."""
    in_phone = PatternRecognizer(
        supported_entity="IN_PHONE",
        patterns=[
            Pattern(
                name="indian_mobile",
                regex=r"(?:\+91[\-\s]?|0)?[6-9]\d{9}\b",
                score=0.85,
            )
        ],
        context=["phone", "mobile", "call", "number", "फोन", "नंबर", "मोबाइल"],
        supported_language="en",
    )
    in_aadhaar = PatternRecognizer(
        supported_entity="IN_AADHAAR",
        patterns=[
            Pattern(
                name="aadhaar_12_digit",
                regex=r"\b[2-9]\d{3}[\s\-]?\d{4}[\s\-]?\d{4}\b",
                score=0.8,
            )
        ],
        context=["aadhaar", "aadhar", "uid", "आधार"],
        supported_language="en",
    )
    in_pan = PatternRecognizer(
        supported_entity="IN_PAN",
        patterns=[
            Pattern(
                name="pan_card",
                regex=r"\b[A-Z]{5}\d{4}[A-Z]\b",
                score=0.85,
            )
        ],
        context=["pan", "पैन"],
        supported_language="en",
    )
    patient_id = PatternRecognizer(
        supported_entity="PATIENT_ID",
        patterns=[
            Pattern(
                name="patient_or_abha_id",
                regex=r"\b(?:UHID|MRN|PT|PAT|ABHA)[\-:\s]?\d{4,14}\b",
                score=0.85,
            )
        ],
        context=["patient", "uhid", "abha", "mrn", "id", "मरीज"],
        supported_language="en",
    )
    email_rec = PatternRecognizer(
        supported_entity="EMAIL_ADDRESS",
        patterns=[
            Pattern(
                name="email",
                regex=r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b",
                score=0.9,
            )
        ],
        supported_language="en",
    )
    hindi_hinglish_name = PatternRecognizer(
        supported_entity="PERSON_HINT",
        patterns=[
            Pattern(
                name="hinglish_self_intro",
                regex=r"(?i)\b(?:my name is|mera naam|naam)\s+([a-zA-Z]{2,20}(?:\s+[a-zA-Z]{2,20})?)",
                score=0.75,
            ),
            Pattern(
                name="hindi_self_intro",
                regex=r"(?:मेरा नाम|नाम)\s+([^\s,।?!]{2,20}(?:\s+[^\s,।?!]{2,20})?)",
                score=0.75,
            ),
        ],
        supported_language="en",
    )
    return [in_phone, in_aadhaar, in_pan, patient_id, email_rec, hindi_hinglish_name]


class PIIDetector:
    """Detects PII across English, Hindi, and Hinglish text using Presidio."""

    def __init__(self) -> None:
        nlp_engine = BlankSpacyNlpEngine(languages=("en", "hi"))
        registry = RecognizerRegistry(supported_languages=["en"])
        for rec in _build_indian_recognizers():
            registry.add_recognizer(rec)

        self._analyzer = AnalyzerEngine(
            nlp_engine=nlp_engine,
            registry=registry,
            supported_languages=["en"],
        )

    def detect(self, text: str) -> list[PIIEntityMatch]:
        """Return detected PII entities in text."""
        if not text or not text.strip():
            return []
        results = self._analyzer.analyze(text=text, language="en")
        return [
            PIIEntityMatch(
                entity_type=r.entity_type,
                start=r.start,
                end=r.end,
                score=round(float(r.score), 4),
            )
            for r in results
        ]
