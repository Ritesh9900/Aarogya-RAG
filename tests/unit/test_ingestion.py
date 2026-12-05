"""Unit tests for document loading, cleaning, chunking, metadata, and FSR quality metrics."""

import csv
import json
from pathlib import Path

import pymupdf
from langchain_core.documents import Document

from app.ingestion.chunker import chunk_documents, count_tokens
from app.ingestion.cleaner import clean_text
from app.ingestion.loaders import load_html, load_pdf
from app.ingestion.metadata import ProcessedChunk, enrich_and_deduplicate
from app.ingestion.pipeline import run_ingestion_pipeline
from app.ingestion.quality import compute_word_error_rate, evaluate_ingestion_quality


def test_clean_text_fixes_hyphens_soft_wraps_and_page_numbers() -> None:
    raw = "Hyper-\ntension is a chronic\ncondition in adults.\nPage 2 of 10\n\n\nFollow guidelines."
    cleaned = clean_text(raw)
    assert "Hypertension is a chronic condition in adults." in cleaned
    assert "Page 2 of 10" not in cleaned
    assert "\n\n\n" not in cleaned


def test_load_html_preserves_sections_and_strips_boilerplate(tmp_path: Path) -> None:
    html_file = tmp_path / "who_diabetes.html"
    html_file.write_text(
        """
        <html>
          <body>
            <nav>Skip navigation</nav>
            <main>
              <h1>Diabetes</h1>
              <h2>Symptoms</h2>
              <p>Common symptoms include increased thirst and frequent urination.</p>
              <h2>Prevention</h2>
              <p>Healthy diet and regular physical activity help prevent type 2 diabetes.</p>
            </main>
            <footer>Copyright WHO</footer>
          </body>
        </html>
        """,
        encoding="utf-8",
    )
    docs = load_html(html_file, {"document_id": "who_fs_diabetes", "title": "Diabetes"})
    assert len(docs) == 2
    assert docs[0].metadata["section"] == "Symptoms"
    assert docs[0].metadata["page_number"] is None
    assert docs[1].metadata["section"] == "Prevention"
    assert "Skip navigation" not in docs[0].page_content
    assert "Copyright WHO" not in docs[1].page_content


def test_load_pdf_extracts_pages_and_sections(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "SYMPTOMS\nFever and headache are common symptoms of dengue.")
    page2 = doc.new_page()
    page2.insert_text((72, 72), "2. Warning Signs\nSevere abdominal pain requires urgent care.")
    doc.save(pdf_path)
    doc.close()

    docs = load_pdf(pdf_path, {"document_id": "dengue_guide"})
    assert len(docs) == 2
    assert docs[0].metadata["page_number"] == 1
    assert docs[0].metadata["section"] == "Symptoms"
    assert docs[1].metadata["page_number"] == 2
    assert docs[1].metadata["section"] == "2. Warning Signs"


def test_chunk_documents_respects_token_limit() -> None:
    long_text = " ".join(["Diabetes management requires regular monitoring and diet control."] * 80)
    docs = [Document(page_content=long_text, metadata={"document_id": "doc1", "section": "Care"})]
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=75)
    assert len(chunks) >= 2
    assert all(count_tokens(c.page_content) <= 500 for c in chunks)


def test_enrich_and_deduplicate_removes_exact_duplicates() -> None:
    docs = [
        Document(
            page_content="Regular blood pressure checks help detect hypertension early.",
            metadata={
                "document_id": "htn",
                "title": "HTN",
                "section": "Screening",
                "source": "WHO",
                "publisher": "WHO",
                "year": "2023",
                "licence": "CC BY-NC-SA 3.0 IGO",
                "language": "en",
                "disease": "hypertension",
                "doc_type": "patient_education",
                "source_url": "https://who.int/htn",
            },
        ),
        Document(
            page_content="Regular blood pressure checks help detect hypertension early.",
            metadata={"document_id": "htn", "section": "Screening"},
        ),
    ]
    processed, dup_count = enrich_and_deduplicate(docs)
    assert dup_count == 1
    assert len(processed) == 1
    assert processed[0].chunk_id == "htn_0001"
    assert processed[0].content_sha256


def test_quality_report_computes_fsr_and_completeness() -> None:
    good_text = " ".join(["Diabetes symptoms include increased thirst and fatigue."] * 8)
    bad_text = "fragmented lowercase start without ending punctuation"
    chunks = [
        ProcessedChunk(
            chunk_id="d_0001",
            document_id="d",
            title="Diabetes",
            section="Symptoms",
            source="WHO",
            publisher="WHO",
            year="2024",
            licence="CC BY-NC-SA 3.0 IGO",
            language="en",
            disease="diabetes",
            doc_type="patient_education",
            page_number=None,
            source_url="https://who.int/diabetes",
            token_count=count_tokens(good_text),
            content_sha256="abc",
            text=good_text,
        ),
        ProcessedChunk(
            chunk_id="d_0002",
            document_id="d",
            title="Diabetes",
            section="Symptoms",
            source="WHO",
            publisher="WHO",
            year="2024",
            licence="CC BY-NC-SA 3.0 IGO",
            language="en",
            disease="diabetes",
            doc_type="patient_education",
            page_number=None,
            source_url="https://who.int/diabetes",
            token_count=count_tokens(bad_text),
            content_sha256="def",
            text=bad_text,
        ),
    ]
    report = evaluate_ingestion_quality(
        chunks,
        files_attempted=2,
        files_succeeded=1,
        total_pdf_pages=10,
        extracted_pdf_pages=9,
        parsing_latency_seconds=0.5,
        duplicate_chunks_removed=1,
    )
    assert report.fsr_fragmentation_rate == 0.5
    assert report.sentence_integrity_rate == 0.5
    assert report.duplicate_rate == round(1 / 3, 4)
    assert report.metadata_completeness_rate == 1.0
    assert report.file_success_rate == 0.5
    assert report.page_coverage_rate == 0.9
    assert report.parsing_latency_seconds == 0.5
    assert report.estimated_word_error_rate == 0.0


def test_compute_word_error_rate() -> None:
    assert (
        compute_word_error_rate(
            "diabetes symptoms include thirst", "diabetes symptoms include thirst"
        )
        == 0.0
    )
    assert (
        compute_word_error_rate("diabetes symptoms include thirst", "diabetes signs include thirst")
        == 0.25
    )


def test_run_ingestion_pipeline_exports_jsonl_and_report(tmp_path: Path) -> None:
    manifest = tmp_path / "sources.csv"
    raw_dir = tmp_path / "raw"
    (raw_dir / "asthma").mkdir(parents=True)
    (raw_dir / "asthma" / "who_fs_asthma.html").write_text(
        "<html><body><main><h2>Overview</h2><p>"
        + ("Asthma is a chronic lung condition affecting airways. " * 15)
        + "</p></main></body></html>",
        encoding="utf-8",
    )
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "doc_id",
                "title",
                "publisher",
                "url",
                "disease",
                "language",
                "doc_type",
                "published_year",
                "downloaded_on",
                "sha256",
                "license",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "doc_id": "who_fs_asthma",
                "title": "WHO Asthma",
                "publisher": "WHO",
                "url": "https://www.who.int/news-room/fact-sheets/detail/asthma",
                "disease": "asthma",
                "language": "en",
                "doc_type": "patient_education",
                "published_year": "2024",
                "downloaded_on": "2026-12-05",
                "sha256": "123",
                "license": "CC BY-NC-SA 3.0 IGO",
            }
        )

    out_jsonl = tmp_path / "processed" / "chunks.jsonl"
    out_report = tmp_path / "processed" / "report.json"
    chunks, _report = run_ingestion_pipeline(
        manifest_path=manifest,
        raw_dir=raw_dir,
        output_jsonl_path=out_jsonl,
        report_path=out_report,
    )
    assert len(chunks) >= 1
    assert out_jsonl.exists()
    assert out_report.exists()
    saved_report = json.loads(out_report.read_text(encoding="utf-8"))
    assert saved_report["total_documents_loaded"] == 1
