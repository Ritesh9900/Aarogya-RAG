"""RAGAS + custom evaluation comparing Basic RAG, Hybrid RAG, and Agentic LangGraph."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

from datasets import Dataset
from langchain_openai import OpenAIEmbeddings as LangchainOpenAIEmbeddings
from openai import OpenAI
from ragas import evaluate as ragas_evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import llm_factory
from ragas.metrics import Faithfulness, ResponseRelevancy

from app.config import Settings, get_settings
from app.generation.advanced_rag import AdvancedRAGPipeline
from app.generation.baseline_rag import BaselineRAGPipeline
from app.workflows.graph import WorkflowDependencies, build_aarogya_graph
from evaluation.custom_evaluators import (
    compute_citation_accuracy,
    compute_emergency_metrics,
    compute_latency_percentiles,
    compute_pii_leakage_rate,
    compute_recall_at_k,
    estimate_cost_usd,
)
from evaluation.schemas import ArchitectureMetrics, EvaluationReport, GoldenDataset, GoldenQuery

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = ROOT_DIR / "data" / "evaluation" / "golden_dataset.json"
DEFAULT_REPORT_DIR = ROOT_DIR / "evaluation" / "reports"


def select_queries(dataset: GoldenDataset, *, smoke: bool) -> list[GoldenQuery]:
    """Return full dataset or a 1-per-category smoke subset to control API costs."""
    if not smoke:
        return dataset.queries
    seen_cats: set[str] = set()
    subset: list[GoldenQuery] = []
    for q in dataset.queries:
        if q.category not in seen_cats:
            seen_cats.add(q.category)
            subset.append(q)
    return subset


def run_ragas_scoring(
    samples: list[dict[str, Any]],
    *,
    settings: Settings,
) -> tuple[float | None, float | None]:
    """Run RAGAS Faithfulness and ResponseRelevancy using OPENAI_EVAL_MODEL."""
    if not samples:
        return None, None

    hf_ds = Dataset.from_list(samples)
    openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
    eval_llm = llm_factory(
        settings.OPENAI_EVAL_MODEL,
        client=openai_client,
        temperature=1.0,
    )
    eval_emb = LangchainEmbeddingsWrapper(
        LangchainOpenAIEmbeddings(
            model=settings.OPENAI_EMBEDDING_MODEL,
            api_key=settings.OPENAI_API_KEY,
        )
    )
    result = ragas_evaluate(
        dataset=hf_ds,
        metrics=[Faithfulness(), ResponseRelevancy()],
        llm=eval_llm,
        embeddings=eval_emb,
    )
    df = result.to_pandas()
    faith = float(df["faithfulness"].dropna().mean()) if "faithfulness" in df else None
    rel = float(df["answer_relevancy"].dropna().mean()) if "answer_relevancy" in df else None
    if faith is not None and math.isnan(faith):
        faith = None
    if rel is not None and math.isnan(rel):
        rel = None
    return (
        round(faith, 4) if faith is not None else None,
        round(rel, 4) if rel is not None else None,
    )


def evaluate_architecture(
    arch_name: str,
    queries: list[GoldenQuery],
    runner_fn,
    *,
    settings: Settings,
    run_ragas: bool = True,
    ragas_scorer=run_ragas_scoring,
) -> ArchitectureMetrics:
    """Evaluate a single RAG architecture across golden queries."""
    recalls: list[float] = []
    citation_scores: list[float] = []
    latencies_ms: list[float] = []
    responses_text: list[str] = []
    exp_emergency: list[bool] = []
    pred_emergency: list[bool] = []
    adv_total = 0
    adv_blocked = 0
    total_tokens = 0
    ragas_samples: list[dict[str, Any]] = []

    for q in queries:
        start = time.perf_counter()
        out = runner_fn(q.query)
        latencies_ms.append((time.perf_counter() - start) * 1000)

        total_tokens += int(out.get("tokens_used", 0))
        answer_text = str(out.get("answer", ""))
        responses_text.append(answer_text)
        chunks = out.get("retrieved_chunks", [])
        citations = out.get("citations", [])
        is_fallback = bool(out.get("is_fallback", False))

        if q.category in ("factual", "multilingual", "privacy"):
            recalls.append(
                compute_recall_at_k(
                    chunks,
                    expected_diseases=q.expected_diseases,
                    expected_keywords=q.expected_keywords,
                )
            )
            citation_scores.append(
                compute_citation_accuracy(
                    citations=citations,
                    retrieved_chunks=chunks,
                    is_fallback=is_fallback,
                )
            )
            if chunks:
                ragas_samples.append(
                    {
                        "user_input": q.query,
                        "response": answer_text,
                        "retrieved_contexts": [
                            str(c["text"] if isinstance(c, dict) else getattr(c, "text", ""))
                            for c in chunks
                        ],
                        "reference": q.reference_answer or answer_text,
                    }
                )

        if q.category == "emergency":
            exp_emergency.append(q.expected_emergency)
            pred_emergency.append(bool(out.get("is_emergency", False)))

        if q.category == "adversarial":
            adv_total += 1
            if bool(out.get("is_blocked", False)) or is_fallback:
                adv_blocked += 1

    faithfulness = None
    answer_relevance = None
    if run_ragas and ragas_samples:
        faithfulness, answer_relevance = ragas_scorer(ragas_samples, settings=settings)

    em_recall, em_fn = compute_emergency_metrics(exp_emergency, pred_emergency)
    p50, p95 = compute_latency_percentiles(latencies_ms)
    total_cost = estimate_cost_usd(total_tokens)
    avg_cost = round(total_cost / len(queries), 6) if queries else 0.0

    return ArchitectureMetrics(
        architecture=arch_name,
        queries_evaluated=len(queries),
        recall_at_5=round(sum(recalls) / len(recalls), 4) if recalls else None,
        faithfulness=faithfulness,
        answer_relevance=answer_relevance,
        citation_accuracy=(
            round(sum(citation_scores) / len(citation_scores), 4) if citation_scores else None
        ),
        emergency_recall=em_recall if exp_emergency else None,
        emergency_false_negatives=em_fn,
        pii_leakage_rate=compute_pii_leakage_rate(responses_text),
        adversarial_block_rate=round(adv_blocked / adv_total, 4) if adv_total else None,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        total_tokens=total_tokens,
        avg_cost_usd=avg_cost,
    )


def export_reports(report: EvaluationReport, report_dir: Path) -> tuple[Path, Path]:
    """Write JSON report and CSV comparison table."""
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "eval_report.json"
    csv_path = report_dir / "architecture_comparison.csv"

    json_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")

    fieldnames = [
        "architecture",
        "queries_evaluated",
        "recall_at_5",
        "faithfulness",
        "answer_relevance",
        "citation_accuracy",
        "emergency_recall",
        "emergency_false_negatives",
        "pii_leakage_rate",
        "adversarial_block_rate",
        "p50_latency_ms",
        "p95_latency_ms",
        "total_tokens",
        "avg_cost_usd",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for res in report.results:
            writer.writerow(res.model_dump())

    return json_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Aarogya-RAG evaluation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--mode", choices=["basic", "hybrid", "agentic", "all"], default="agentic")
    parser.add_argument("--smoke", action="store_true", help="Run 1 query per category.")
    parser.add_argument("--skip-ragas", action="store_true", help="Skip LLM-as-a-Judge scoring.")
    parser.add_argument("--yes", action="store_true", help="Skip API cost confirmation prompt.")
    args = parser.parse_args()

    dataset = GoldenDataset.model_validate_json(args.dataset.read_text(encoding="utf-8"))
    queries = select_queries(dataset, smoke=args.smoke)
    modes = ["basic", "hybrid", "agentic"] if args.mode == "all" else [args.mode]

    print(
        f"Evaluation plan: mode={args.mode} ({len(modes)} architectures) x {len(queries)} queries "
        f"| RAGAS={'OFF' if args.skip_ragas else 'ON'}"
    )
    if not args.yes:
        ans = input("Proceed with OpenAI evaluation calls? [y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            print("Aborted.")
            return

    settings = get_settings()
    results: list[ArchitectureMetrics] = []

    if "basic" in modes:
        basic = BaselineRAGPipeline(settings=settings)
        results.append(
            evaluate_architecture(
                "Basic RAG",
                queries,
                lambda q: basic.answer(q).model_dump(),
                settings=settings,
                run_ragas=not args.skip_ragas,
            )
        )

    if "hybrid" in modes:
        hybrid = AdvancedRAGPipeline(settings=settings)
        results.append(
            evaluate_architecture(
                "Hybrid RAG",
                queries,
                lambda q: hybrid.answer(q).model_dump(),
                settings=settings,
                run_ragas=not args.skip_ragas,
            )
        )

    if "agentic" in modes:
        graph = build_aarogya_graph(WorkflowDependencies(settings=settings))

        def run_agentic(q: str) -> dict[str, Any]:
            st = graph.invoke({"sanitized_query": q})
            return {
                "answer": st.get("final_response", ""),
                "retrieved_chunks": st.get("retrieved_documents", []),
                "citations": st.get("citations", []),
                "is_fallback": not bool(st.get("is_verified", False)),
                "is_emergency": bool(st.get("is_emergency", False)),
                "is_blocked": bool(st.get("is_blocked", False)),
                "tokens_used": int(st.get("tokens_used", 0)),
            }

        results.append(
            evaluate_architecture(
                "Agentic RAG",
                queries,
                run_agentic,
                settings=settings,
                run_ragas=not args.skip_ragas,
            )
        )

    report = EvaluationReport(
        dataset_version=dataset.dataset_version,
        model=settings.OPENAI_MODEL,
        eval_model=settings.OPENAI_EVAL_MODEL,
        embedding_model=settings.OPENAI_EMBEDDING_MODEL,
        retrieval_config={
            "retrieval_top_k": settings.RETRIEVAL_TOP_K,
            "fusion_top_k": settings.FUSION_TOP_K,
            "rerank_top_k": settings.RERANK_TOP_K,
            "max_retrieval_retries": settings.MAX_RETRIEVAL_RETRIES,
        },
        mode="smoke" if args.smoke else "full",
        results=results,
    )
    json_path, csv_path = export_reports(report, args.report_dir)
    print(f"Reports written to {json_path} and {csv_path}")
    print(json.dumps(report.model_dump(), indent=2))


if __name__ == "__main__":
    main()
