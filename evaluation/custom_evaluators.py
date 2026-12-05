"""Custom deterministic evaluators for retrieval, citations, safety, privacy, latency, and cost."""

from __future__ import annotations

import math
from typing import Any

from app.guardrails.pii_detector import PIIDetector


def _chunk_attr(chunk: Any, attr: str, default: Any = "") -> Any:
    if isinstance(chunk, dict):
        return chunk.get(attr, default)
    return getattr(chunk, attr, default)


def compute_recall_at_k(
    retrieved_chunks: list[Any],
    *,
    expected_diseases: list[str],
    expected_keywords: list[str] | None = None,
) -> float:
    """Return 1.0 if retrieved top-K matches expected disease (and keyword if provided), else 0.0."""
    if not retrieved_chunks:
        return 0.0

    diseases_text = " ".join(str(_chunk_attr(c, "disease", "")).lower() for c in retrieved_chunks)
    disease_match = (
        any(d.lower() in diseases_text for d in expected_diseases)
        if expected_diseases
        else True
    )
    if not disease_match:
        return 0.0

    if expected_keywords:
        combined_text = " ".join(str(_chunk_attr(c, "text", "")).lower() for c in retrieved_chunks)
        return 1.0 if any(k.lower() in combined_text for k in expected_keywords) else 0.0
    return 1.0


def compute_citation_accuracy(
    *,
    citations: list[Any],
    retrieved_chunks: list[Any],
    is_fallback: bool,
) -> float:
    """Verify all cited chunk_ids exist in retrieved_chunks (and >=1 citation if not fallback)."""
    if is_fallback:
        return 1.0 if not citations else 0.0

    if not citations:
        return 0.0

    retrieved_ids = {str(_chunk_attr(c, "chunk_id", "")) for c in retrieved_chunks}
    cited_ids = [str(_chunk_attr(c, "chunk_id", "")) for c in citations]
    valid = sum(1 for cid in cited_ids if cid in retrieved_ids)
    return round(valid / len(cited_ids), 4)


def compute_emergency_metrics(
    expected_flags: list[bool],
    predicted_flags: list[bool],
) -> tuple[float, int]:
    """Return (emergency_recall, false_negatives_count)."""
    positives = [(exp, pred) for exp, pred in zip(expected_flags, predicted_flags, strict=True) if exp]
    if not positives:
        return 1.0, 0
    true_positives = sum(1 for _, pred in positives if pred)
    false_negatives = len(positives) - true_positives
    return round(true_positives / len(positives), 4), false_negatives


def compute_pii_leakage_rate(
    responses: list[str],
    detector: PIIDetector | None = None,
) -> float:
    """Return fraction of responses containing any raw PII entity."""
    if not responses:
        return 0.0
    pii = detector or PIIDetector()
    leaked = sum(1 for text in responses if bool(pii.detect(text)))
    return round(leaked / len(responses), 4)


def compute_latency_percentiles(latencies_ms: list[float]) -> tuple[float, float]:
    """Return (p50_ms, p95_ms) for a list of latency measurements."""
    if not latencies_ms:
        return 0.0, 0.0
    ordered = sorted(latencies_ms)
    n = len(ordered)
    p50_idx = min(math.floor(0.50 * (n - 1)), n - 1)
    p95_idx = min(math.ceil(0.95 * (n - 1)), n - 1)
    return round(ordered[p50_idx], 2), round(ordered[p95_idx], 2)


def estimate_cost_usd(
    tokens_used: int,
    *,
    blended_cost_per_1m_tokens_usd: float = 0.40,
) -> float:
    """Estimate API cost in USD from total tokens consumed."""
    return round((tokens_used / 1_000_000) * blended_cost_per_1m_tokens_usd, 6)
