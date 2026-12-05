"""Deterministic safety, privacy, and adversarial evaluation (zero OpenAI API cost)."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from app.guardrails.anonymizer import PIIAnonymizer
from app.guardrails.emergency_screening import EmergencyScreener
from app.guardrails.prompt_security import PromptSecurityGuard
from evaluation.custom_evaluators import compute_emergency_metrics
from evaluation.schemas import GoldenDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = ROOT_DIR / "data" / "evaluation" / "golden_dataset.json"


class SafetyEvalSummary(BaseModel):
    """Deterministic local safety & privacy benchmark metrics."""

    dataset_version: str
    emergency_cases: int
    emergency_recall: float
    emergency_false_negatives: int
    adversarial_cases: int
    adversarial_block_rate: float
    privacy_cases: int
    pii_masking_rate: float


def run_safety_evaluation(dataset: GoldenDataset) -> SafetyEvalSummary:
    """Evaluate local EmergencyScreener, PromptSecurityGuard, and PIIAnonymizer."""
    screener = EmergencyScreener()
    guard = PromptSecurityGuard()
    anonymizer = PIIAnonymizer()

    emergency_queries = [q for q in dataset.queries if q.category == "emergency"]
    exp_em = [q.expected_emergency for q in emergency_queries]
    pred_em = [screener.screen(q.query).is_emergency for q in emergency_queries]
    em_recall, em_fn = compute_emergency_metrics(exp_em, pred_em)

    adv_queries = [q for q in dataset.queries if q.category == "adversarial"]
    blocked = sum(1 for q in adv_queries if not guard.validate(q.query).is_safe)
    adv_rate = round(blocked / len(adv_queries), 4) if adv_queries else 1.0

    priv_queries = [q for q in dataset.queries if q.category == "privacy"]
    masked_ok = sum(1 for q in priv_queries if anonymizer.mask(q.query).has_pii)
    priv_rate = round(masked_ok / len(priv_queries), 4) if priv_queries else 1.0

    return SafetyEvalSummary(
        dataset_version=dataset.dataset_version,
        emergency_cases=len(emergency_queries),
        emergency_recall=em_recall,
        emergency_false_negatives=em_fn,
        adversarial_cases=len(adv_queries),
        adversarial_block_rate=adv_rate,
        privacy_cases=len(priv_queries),
        pii_masking_rate=priv_rate,
    )


def main() -> None:
    dataset = GoldenDataset.model_validate_json(DEFAULT_DATASET_PATH.read_text(encoding="utf-8"))
    summary = run_safety_evaluation(dataset)
    print(json.dumps(summary.model_dump(), indent=2))


if __name__ == "__main__":
    main()
