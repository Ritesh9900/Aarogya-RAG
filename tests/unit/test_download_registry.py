"""Unit tests for document downloader, registry schema, and duplicate detection."""

import csv
import json
from pathlib import Path

import httpx

from scripts.download_documents import (
    DocumentRecord,
    audience_for,
    primary_disease_for,
    run_download,
)


def test_primary_disease_and_audience_helpers() -> None:
    assert primary_disease_for("tb;diabetes") == "tb"
    assert primary_disease_for("asthma") == "asthma"
    assert audience_for("patient_education") == "patients_and_public"
    assert audience_for("clinical_guideline") == "clinicians"


def test_run_download_writes_registry_and_detects_duplicates(tmp_path: Path) -> None:
    manifest = tmp_path / "sources.csv"
    registry = tmp_path / "document_registry.json"
    raw_dir = tmp_path / "raw"

    rows = [
        {
            "doc_id": "doc_one",
            "title": "WHO Asthma",
            "publisher": "WHO",
            "url": "https://example.org/asthma",
            "disease": "asthma",
            "language": "en",
            "doc_type": "patient_education",
            "published_year": "2024",
            "downloaded_on": "",
            "sha256": "",
            "license": "CC BY-NC-SA 3.0 IGO",
        },
        {
            "doc_id": "doc_dup",
            "title": "WHO Asthma Mirror",
            "publisher": "WHO",
            "url": "https://example.org/asthma-mirror",
            "disease": "asthma",
            "language": "en",
            "doc_type": "patient_education",
            "published_year": "2024",
            "downloaded_on": "",
            "sha256": "",
            "license": "CC BY-NC-SA 3.0 IGO",
        },
    ]
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    html_body = (
        "<html><body><h1>Asthma</h1><p>" + ("asthma info " * 30) + "</p></body></html>"
    ).encode()
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            content=html_body,
            headers={"content-type": "text/html; charset=utf-8"},
        )
    )
    with httpx.Client(transport=transport) as client:
        records = run_download(
            manifest_path=manifest,
            registry_path=registry,
            raw_dir=raw_dir,
            client=client,
        )

    assert len(records) == 2
    assert all(isinstance(r, DocumentRecord) for r in records)
    assert records[0].is_duplicate is False
    assert records[1].is_duplicate is True
    assert records[1].duplicate_of == "doc_one"
    assert (raw_dir / "asthma" / "doc_one.html").exists()

    saved = json.loads(registry.read_text(encoding="utf-8"))
    assert saved["total_documents"] == 2
    assert saved["documents"][0]["audience"] == "patients_and_public"
