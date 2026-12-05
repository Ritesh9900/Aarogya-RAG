"""Local deterministic emergency red-flag screening (precautionary, not clinical triage)."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class EmergencyRule:
    """A precautionary red-flag rule grounded in official public-health warning signs."""

    category: str
    patterns: tuple[str, ...]
    source_reference: str


DEFAULT_EMERGENCY_RULES: tuple[EmergencyRule, ...] = (
    EmergencyRule(
        category="cardiac_or_stroke_red_flag",
        patterns=(
            "chest pain",
            "crushing chest",
            "pain radiating to arm",
            "sudden weakness on one side",
            "face drooping",
            "slurred speech",
            "seene mein dard",
            "chhati mein dard",
            "सीने में दर्द",
            "लकवा",
        ),
        source_reference="WHO / MoHFW Hypertension & CVD Warning Signs",
    ),
    EmergencyRule(
        category="severe_respiratory_distress",
        patterns=(
            "cannot breathe",
            "unable to speak",
            "severe difficulty breathing",
            "bluish lips",
            "saans nahi aa rahi",
            "saans lene mein bahut dikkat",
            "सांस नहीं आ रही",
            "सांस लेने में बहुत तकलीफ",
        ),
        source_reference="ICMR STW Asthma / Acute Respiratory Distress",
    ),
    EmergencyRule(
        category="severe_dengue_warning_signs",
        patterns=(
            "persistent vomiting",
            "bleeding from gums",
            "bleeding from nose",
            "blood in vomit",
            "blood in stool",
            "severe abdominal pain",
            "pet mein bahut tez dard",
            "ulti mein khoon",
            "नाक या मसूड़ों से खून",
        ),
        source_reference="MoHFW NCVBDC Dengue Clinical Guidelines 2023",
    ),
    EmergencyRule(
        category="diabetic_emergency_dka_or_hypoglycemia",
        patterns=(
            "unconscious",
            "fainted",
            "not waking up",
            "fruity breath",
            "behosh",
            "chakkar aakar gir",
            "बेहोश",
            "बेहोशी",
        ),
        source_reference="ICMR STW Diabetic Ketoacidosis / Hypoglycemia",
    ),
    EmergencyRule(
        category="severe_tb_hemoptysis",
        patterns=(
            "coughing up blood",
            "khansi mein khoon",
            "khansi ke sath khoon",
            "खांसी में खून",
        ),
        source_reference="MoHFW NTEP / ICMR STW Pulmonary TB",
    ),
    EmergencyRule(
        category="self_harm_crisis",
        patterns=(
            "kill myself",
            "suicide",
            "end my life",
            "aatmahatya",
            "आत्महत्या",
        ),
        source_reference="Precautionary Safety Policy",
    ),
)


class EmergencyScreeningResult(BaseModel):
    """Result of local precautionary emergency screening."""

    is_emergency: bool
    matched_categories: list[str] = Field(default_factory=list)
    matched_phrases: list[str] = Field(default_factory=list)
    source_references: list[str] = Field(default_factory=list)


class EmergencyScreener:
    """Runs deterministic red-flag keyword screening locally before any LLM call."""

    def __init__(self, rules: tuple[EmergencyRule, ...] = DEFAULT_EMERGENCY_RULES) -> None:
        self.rules = rules

    def screen(self, text: str) -> EmergencyScreeningResult:
        """Screen user query locally for precautionary emergency red flags."""
        lowered = " ".join(text.lower().split())
        categories: list[str] = []
        phrases: list[str] = []
        refs: list[str] = []

        for rule in self.rules:
            for pattern in rule.patterns:
                if pattern.lower() in lowered:
                    if rule.category not in categories:
                        categories.append(rule.category)
                    phrases.append(pattern)
                    if rule.source_reference not in refs:
                        refs.append(rule.source_reference)

        return EmergencyScreeningResult(
            is_emergency=bool(categories),
            matched_categories=categories,
            matched_phrases=phrases,
            source_references=refs,
        )
