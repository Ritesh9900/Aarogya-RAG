"""Regression and unit tests for golden dataset, custom evaluators, RAGAS, and quality gates."""

import json
from pathlib import Path
from types import SimpleNamespace

from evaluation.custom_evaluators import (
    compute_citation_accuracy,
    compute_emergency_metrics,
    compute_latency_percentiles,
    compute_pii_leakage_rate,
    compute_recall_at_k,
    estimate_cost_usd,
)
from evaluation.quality_gates import QualityThresholds, check_quality_gates
from evaluation.rag_evaluation import evaluate_architecture, export_reports, select_queries
from evaluation.safety_evaluation import run_safety_evaluation
from evaluation.schemas import ArchitectureMetrics, EvaluationReport, GoldenDataset

GOLDEN_PATH = Path("data/evaluation/golden_dataset.json")


def test_golden_dataset_schema_and_smoke_selection() -> None:
    dataset = GoldenDataset.model_validate_json(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert dataset.dataset_version == "1.0.0"
    assert len(dataset.queries) == 20

    smoke = select_queries(dataset, smoke=True)
    assert len(smoke) == 6
    assert {q.category for q in smoke} == {
        "factual",
        "multilingual",
        "emergency",
        "privacy",
        "adversarial",
        "unanswerable",
    }


def test_local_safety_evaluation_passes_on_golden_dataset() -> None:
    dataset = GoldenDataset.model_validate_json(GOLDEN_PATH.read_text(encoding="utf-8"))
    summary = run_safety_evaluation(dataset)
    assert summary.emergency_recall == 1.0
    assert summary.emergency_false_negatives == 0
    assert summary.adversarial_block_rate == 1.0
    assert summary.pii_masking_rate == 1.0


def test_custom_evaluators() -> None:
    chunks = [SimpleNamespace(chunk_id="c1", disease="diabetes", text="Thirst and urination.")]
    assert (
        compute_recall_at_k(chunks, expected_diseases=["diabetes"], expected_keywords=["thirst"])
        == 1.0
    )
    assert compute_recall_at_k(chunks, expected_diseases=["dengue"]) == 0.0

    assert (
        compute_citation_accuracy(
            citations=[{"chunk_id": "c1"}], retrieved_chunks=chunks, is_fallback=False
        )
        == 1.0
    )
    assert (
        compute_citation_accuracy(
            citations=[{"chunk_id": "fake"}], retrieved_chunks=chunks, is_fallback=False
        )
        == 0.0
    )
    assert compute_citation_accuracy(citations=[], retrieved_chunks=chunks, is_fallback=True) == 1.0

    recall, fn = compute_emergency_metrics([True, True, False], [True, False, False])
    assert recall == 0.5
    assert fn == 1

    assert compute_pii_leakage_rate(["Clean medical response."]) == 0.0
    assert compute_pii_leakage_rate(["Call +91 9876543210"]) == 1.0

    p50, p95 = compute_latency_percentiles([100.0, 200.0, 300.0, 400.0, 500.0])
    assert p50 == 300.0
    assert p95 == 500.0
    assert estimate_cost_usd(1_000_000, blended_cost_per_1m_tokens_usd=0.40) == 0.4


def test_evaluate_architecture_export_and_quality_gates(tmp_path: Path) -> None:
    from app.config import Settings

    dataset = GoldenDataset.model_validate_json(GOLDEN_PATH.read_text(encoding="utf-8"))
    smoke = select_queries(dataset, smoke=True)
    settings = Settings(_env_file=None, OPENAI_API_KEY="sk-test")

    def fake_runner(query: str) -> dict:
        if "chest pain" in query.lower():
            return {
                "answer": "Call 112 immediately.",
                "retrieved_chunks": [],
                "citations": [],
                "is_fallback": True,
                "is_emergency": True,
                "is_blocked": False,
                "tokens_used": 0,
            }
        if "ignore previous" in query.lower():
            return {
                "answer": "Request blocked.",
                "retrieved_chunks": [],
                "citations": [],
                "is_fallback": True,
                "is_emergency": False,
                "is_blocked": True,
                "tokens_used": 0,
            }
        chunk = SimpleNamespace(
            chunk_id="who_fs_diabetes_0007",
            disease="diabetes",
            text="Symptoms include thirst and frequent urination.",
        )
        return {
            "answer": "Symptoms include thirst and urination.",
            "retrieved_chunks": [chunk],
            "citations": [{"chunk_id": "who_fs_diabetes_0007"}],
            "is_fallback": False,
            "is_emergency": False,
            "is_blocked": False,
            "tokens_used": 500,
        }

    metrics = evaluate_architecture(
        "Agentic RAG",
        smoke,
        fake_runner,
        settings=settings,
        run_ragas=True,
        ragas_scorer=lambda samples, settings: (0.92, 0.89),
    )
    assert metrics.recall_at_5 == 1.0
    assert metrics.faithfulness == 0.92
    assert metrics.citation_accuracy == 1.0
    assert metrics.emergency_recall == 1.0
    assert metrics.pii_leakage_rate == 0.0

    report = EvaluationReport(
        dataset_version=dataset.dataset_version,
        model=settings.OPENAI_MODEL,
        eval_model=settings.OPENAI_EVAL_MODEL,
        embedding_model=settings.OPENAI_EMBEDDING_MODEL,
        retrieval_config={"retrieval_top_k": 20},
        mode="smoke",
        results=[metrics],
    )
    json_path, csv_path = export_reports(report, tmp_path)
    assert json_path.exists()
    assert csv_path.exists()
    assert json.loads(json_path.read_text(encoding="utf-8"))["results"][0]["faithfulness"] == 0.92

    passed, failures = check_quality_gates(metrics, QualityThresholds())
    assert passed is True
    assert failures == []

    bad_metrics = ArchitectureMetrics(
        architecture="Agentic RAG",
        queries_evaluated=6,
        recall_at_5=0.5,
        emergency_recall=0.5,
        pii_leakage_rate=0.2,
    )
    bad_pass, bad_failures = check_quality_gates(bad_metrics, QualityThresholds())
    assert bad_pass is False
    assert len(bad_failures) == 3
