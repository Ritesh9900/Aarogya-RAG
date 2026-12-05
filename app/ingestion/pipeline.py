"""End-to-end offline document ingestion and chunking pipeline."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from langchain_core.documents import Document

from app.ingestion.chunker import chunk_documents, count_tokens
from app.ingestion.cleaner import clean_text
from app.ingestion.loaders import load_html, load_pdf_with_stats
from app.ingestion.metadata import ProcessedChunk, enrich_and_deduplicate
from app.ingestion.quality import IngestionQualityReport, evaluate_ingestion_quality

DEFAULT_SKIP_DOC_IDS = frozenset({"dghs_faq_diabetes_hi", "dghs_faq_hypertension_hi"})


def _primary_disease(disease_field: str) -> str:
    return disease_field.split(";")[0].strip().lower() or "general"


def run_ingestion_pipeline(
    *,
    manifest_path: Path,
    raw_dir: Path,
    output_jsonl_path: Path,
    report_path: Path,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
    min_chunk_tokens: int = 20,
    skip_doc_ids: frozenset[str] = DEFAULT_SKIP_DOC_IDS,
) -> tuple[list[ProcessedChunk], IngestionQualityReport]:
    """Load, clean, chunk, deduplicate, and evaluate documents from sources.csv."""
    loaded_docs: list[Document] = []
    files_attempted = 0
    files_succeeded = 0
    total_pdf_pages = 0
    extracted_pdf_pages = 0

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    parse_start = time.perf_counter()
    for row in rows:
        doc_id = row["doc_id"]
        if doc_id in skip_doc_ids:
            continue

        primary_disease = _primary_disease(row["disease"])
        pdf_path = raw_dir / primary_disease / f"{doc_id}.pdf"
        html_path = raw_dir / primary_disease / f"{doc_id}.html"
        if not pdf_path.exists() and not html_path.exists():
            continue

        files_attempted += 1
        base_meta = {
            "document_id": doc_id,
            "title": row["title"],
            "source": row["publisher"],
            "publisher": row["publisher"],
            "year": row["published_year"],
            "licence": row["license"],
            "language": row["language"],
            "disease": row["disease"],
            "doc_type": row["doc_type"],
            "source_url": row["url"],
        }

        if pdf_path.exists():
            raw_docs, doc_pages, doc_non_empty = load_pdf_with_stats(pdf_path, base_meta)
            total_pdf_pages += doc_pages
            extracted_pdf_pages += doc_non_empty
        else:
            raw_docs = load_html(html_path, base_meta)

        if raw_docs:
            files_succeeded += 1
        for doc in raw_docs:
            cleaned = clean_text(doc.page_content)
            if cleaned:
                loaded_docs.append(Document(page_content=cleaned, metadata=doc.metadata))

    parsing_latency = time.perf_counter() - parse_start

    raw_chunks = chunk_documents(
        loaded_docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    filtered_chunks = [c for c in raw_chunks if count_tokens(c.page_content) >= min_chunk_tokens]
    processed_chunks, dup_count = enrich_and_deduplicate(filtered_chunks)
    report = evaluate_ingestion_quality(
        processed_chunks,
        files_attempted=files_attempted,
        files_succeeded=files_succeeded,
        total_pdf_pages=total_pdf_pages,
        extracted_pdf_pages=extracted_pdf_pages,
        parsing_latency_seconds=parsing_latency,
        duplicate_chunks_removed=dup_count,
    )

    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl_path.open("w", encoding="utf-8") as f:
        for chunk in processed_chunks:
            f.write(chunk.model_dump_json() + "\n")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report.model_dump(), indent=2),
        encoding="utf-8",
    )

    return processed_chunks, report
