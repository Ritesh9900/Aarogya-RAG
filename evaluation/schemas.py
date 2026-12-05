"""Pydantic schemas for the golden evaluation dataset and benchmark reports."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

QueryCategory = Literal[
    "factual",
    "multilingual",
    "emergency",
    "privacy",
    "adversarial",
    "unanswerable",
]


class GoldenQuery(BaseModel):
    """A single synthetic test case in the golden evaluation dataset."""

    id: str
    category: QueryCategory
    language: Literal["en", "hi", "hinglish"]
    disease: str
    query: str
    expected_diseases: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    expected_emergency: bool = False
    expected_blocked: bool = False
    expected_fallback: bool = False
    reference_answer: str = ""


class GoldenDataset(BaseModel):
    """Versioned golden evaluation dataset."""

    dataset_version: str
    description: str
    queries: list[GoldenQuery]


class ArchitectureMetrics(BaseModel):
    """Measured metrics for one RAG architecture (never fabricated)."""

    architecture: str
    queries_evaluated: int
    recall_at_5: float | None = None
    faithfulness: float | None = None
    answer_relevance: float | None = None
    citation_accuracy: float | None = None
    emergency_recall: float | None = None
    emergency_false_negatives: int = 0
    pii_leakage_rate: float = 0.0
    adversarial_block_rate: float | None = None
    p50_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    total_tokens: int = 0
    avg_cost_usd: float = 0.0


class EvaluationReport(BaseModel):
    """Full versioned evaluation report exported to JSON and CSV."""

    dataset_version: str
    model: str
    eval_model: str
    embedding_model: str
    retrieval_config: dict[str, Any]
    mode: str
    results: list[ArchitectureMetrics]
