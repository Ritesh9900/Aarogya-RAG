"""Multilingual query detection and English normalization for EN, HI, and Hinglish."""

from __future__ import annotations

import re

from app.config import Settings, get_settings
from app.schemas.rag import LanguageCode, ProcessedQuery, QueryNormalizationOutput
from app.services.llm_service import LLMService

WORD_RE = re.compile(r"[a-zA-Z]+")

HINGLISH_MARKERS = frozenset(
    {
        "kya",
        "hai",
        "hain",
        "kaise",
        "kab",
        "kyu",
        "kyon",
        "kaun",
        "kahan",
        "ke",
        "ki",
        "ka",
        "ko",
        "mein",
        "me",
        "se",
        "aur",
        "nahi",
        "nahin",
        "na",
        "batao",
        "bataiye",
        "lakshan",
        "dawai",
        "dawa",
        "bukhar",
        "khoon",
        "dard",
        "ilaj",
        "upay",
        "beemari",
        "bimari",
        "kam",
        "zyada",
        "jyada",
        "hone",
        "par",
        "karna",
        "kare",
        "chahiye",
        "sakta",
        "sakti",
        "mujhe",
        "meri",
        "mere",
        "aap",
        "hum",
        "kitna",
        "kitni",
    }
)

QUERY_NORMALIZATION_SYSTEM_PROMPT = """You are a clinical multilingual query normalizer.
Supported languages:
- "en": English
- "hi": Hindi (Devanagari script)
- "hinglish": Romanized Hindi or mixed Hindi-English

Task:
1. Identify `original_language` ("en", "hi", or "hinglish") and set `response_language` to match it.
2. Produce `normalized_query` in clear, concise clinical English for medical document retrieval.
3. Preserve ALL medical terms (e.g., HbA1c, BP, DKA), numbers, units (e.g., 140/90 mmHg, mg/dL),
   and negation (e.g., "not", "without", "nahi" -> "without" / "not").
4. Fix casual spelling mistakes in Romanized Hindi or English (e.g., "diabities" -> "diabetes").
5. Classify `intent` into one of: symptom_inquiry, management_guidance, diagnosis_screening,
   prevention, medication_info, general_info."""


def detect_language_local(text: str) -> LanguageCode:
    """Detect English, Hindi (Devanagari), or Hinglish locally without LLM calls."""
    if any("\u0900" <= ch <= "\u097f" for ch in text):
        return "hi"

    tokens = {w.lower() for w in WORD_RE.findall(text)}
    if len(tokens & HINGLISH_MARKERS) >= 1:
        return "hinglish"
    return "en"


def detect_intent_local(text: str) -> str:
    """Lightweight deterministic intent classification for English queries."""
    lowered = text.lower()
    if any(k in lowered for k in ("symptom", "sign", "feel", "indication")):
        return "symptom_inquiry"
    if any(k in lowered for k in ("treat", "manage", "control", "reduce", "diet", "lifestyle")):
        return "management_guidance"
    if any(k in lowered for k in ("diagnos", "test", "screen", "threshold", "level", "hba1c")):
        return "diagnosis_screening"
    if any(k in lowered for k in ("prevent", "avoid", "vaccine")):
        return "prevention"
    if any(k in lowered for k in ("drug", "medicine", "dose", "tablet", "insulin")):
        return "medication_info"
    return "general_info"


class QueryProcessor:
    """Detects query language locally and normalizes non-English queries via OpenAI."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        llm_service: LLMService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._llm_service = llm_service

    def _get_llm(self) -> LLMService:
        if self._llm_service is None:
            self._llm_service = LLMService(settings=self.settings)
        return self._llm_service

    def process(self, query: str, *, force_llm: bool = False) -> ProcessedQuery:
        """Detect language and normalize Hindi/Hinglish queries to English for retrieval."""
        cleaned = " ".join(query.strip().split())
        if not cleaned:
            return ProcessedQuery(
                original_query=query,
                original_language="en",
                normalized_query="",
                response_language="en",
                intent="general_info",
                used_llm=False,
                tokens_used=0,
            )

        local_lang = detect_language_local(cleaned)
        if local_lang == "en" and not force_llm:
            return ProcessedQuery(
                original_query=query,
                original_language="en",
                normalized_query=cleaned,
                response_language="en",
                intent=detect_intent_local(cleaned),
                used_llm=False,
                tokens_used=0,
            )

        result = self._get_llm().generate_structured(
            system_prompt=QUERY_NORMALIZATION_SYSTEM_PROMPT,
            user_prompt=f"Detected local script hint: {local_lang}\nQuery: {cleaned}",
            response_model=QueryNormalizationOutput,
        )
        parsed: QueryNormalizationOutput = result.parsed
        return ProcessedQuery(
            original_query=query,
            original_language=parsed.original_language,
            normalized_query=parsed.normalized_query.strip() or cleaned,
            response_language=parsed.response_language,
            intent=parsed.intent,
            used_llm=True,
            tokens_used=result.total_tokens,
        )
