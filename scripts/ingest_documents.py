"""CLI entrypoint to run offline document ingestion and quality evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from app.ingestion.pipeline import run_ingestion_pipeline

ROOT_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    chunks, report = run_ingestion_pipeline(
        manifest_path=ROOT_DIR / "data" / "metadata" / "sources.csv",
        raw_dir=ROOT_DIR / "data" / "raw",
        output_jsonl_path=ROOT_DIR / "data" / "processed" / "chunks.jsonl",
        report_path=ROOT_DIR / "data" / "processed" / "ingestion_quality_report.json",
    )
    print(f"Exported {len(chunks)} chunks to data/processed/chunks.jsonl")
    print("Ingestion Quality Report:")
    print(json.dumps(report.model_dump(), indent=2))


if __name__ == "__main__":
    main()
