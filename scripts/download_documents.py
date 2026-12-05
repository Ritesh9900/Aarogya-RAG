"""Download curated medical documents and maintain sources.csv and document_registry.json."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from datetime import date
from pathlib import Path
from typing import Literal

import httpx
import pymupdf
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT_DIR / "data" / "metadata" / "sources.csv"
REGISTRY_PATH = ROOT_DIR / "data" / "metadata" / "document_registry.json"
RAW_DIR = ROOT_DIR / "data" / "raw"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/pdf,*/*;q=0.8",
}


class DocumentRecord(BaseModel):
    """Schema for an entry in data/metadata/document_registry.json."""

    doc_id: str
    title: str
    publisher: str
    url: str
    diseases: list[str]
    primary_disease: str
    language: str
    doc_type: Literal["clinical_guideline", "patient_education"]
    audience: Literal["clinicians", "patients_and_public"]
    published_year: str
    version: str
    downloaded_on: str
    sha256: str
    license: str
    file_format: Literal["pdf", "html"]
    local_path: str
    size_bytes: int = Field(ge=0)
    readable: bool
    is_duplicate: bool = False
    duplicate_of: str | None = None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def primary_disease_for(disease_field: str) -> str:
    """Return the primary disease folder name from a semicolon-delimited field."""
    first = disease_field.split(";")[0].strip().lower()
    return first or "general"


def audience_for(doc_type: str) -> Literal["clinicians", "patients_and_public"]:
    return "patients_and_public" if doc_type == "patient_education" else "clinicians"


def validate_pdf(pdf_path: Path) -> dict:
    """Inspect page count and sample text extraction with PyMuPDF."""
    try:
        doc = pymupdf.open(pdf_path)
        pages = len(doc)
        sample_text = "".join(doc[i].get_text("text") for i in range(min(3, pages)))
        doc.close()
        non_ws = len(sample_text.strip())
        has_devanagari = any("\u0900" <= ch <= "\u097f" for ch in sample_text)
        return {
            "pages": pages,
            "sample_chars": non_ws,
            "has_devanagari": has_devanagari,
            "readable": non_ws > 50,
        }
    except (RuntimeError, ValueError, OSError) as exc:
        return {"error": str(exc), "readable": False}


def validate_html(html_text: str) -> dict:
    """Inspect readable text length of an HTML document."""
    soup = BeautifulSoup(html_text, "html.parser")
    text_len = len(soup.get_text(" ", strip=True))
    return {"text_chars": text_len, "readable": text_len > 200}


def fetch_with_retries(client: httpx.Client, url: str, retries: int = 3) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = client.get(url)
            resp.raise_for_status()
            return resp
        except httpx.HTTPError as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    assert last_exc is not None
    raise last_exc


def run_download(
    manifest_path: Path = MANIFEST_PATH,
    registry_path: Path = REGISTRY_PATH,
    raw_dir: Path = RAW_DIR,
    client: httpx.Client | None = None,
) -> list[DocumentRecord]:
    """Download all documents in manifest, validate them, and write registry JSON."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    records: list[DocumentRecord] = []
    seen_hashes: dict[str, str] = {}
    owns_client = client is None
    if client is None:
        client = httpx.Client(headers=HEADERS, follow_redirects=True, timeout=60.0, http2=False)

    try:
        for row in rows:
            doc_id = row["doc_id"]
            url = row["url"]
            disease_list = [d.strip().lower() for d in row["disease"].split(";") if d.strip()]
            primary_disease = primary_disease_for(row["disease"])
            disease_dir = raw_dir / primary_disease
            disease_dir.mkdir(parents=True, exist_ok=True)

            print(f"[{doc_id}] Fetching {url} ...")
            try:
                resp = fetch_with_retries(client, url)
            except httpx.HTTPError as exc:
                print(f"  ERROR: {exc}")
                continue

            content = resp.content
            content_type = resp.headers.get("content-type", "").lower()
            is_pdf = (
                "application/pdf" in content_type
                or url.lower().endswith(".pdf")
                or content[:4] == b"%PDF"
            )
            file_format: Literal["pdf", "html"] = "pdf" if is_pdf else "html"
            digest = sha256_bytes(content)
            today = date.today().isoformat()

            duplicate_of = seen_hashes.get(digest)
            is_duplicate = duplicate_of is not None
            if not is_duplicate:
                seen_hashes[digest] = doc_id

            out_path = disease_dir / f"{doc_id}.{file_format}"
            out_path.write_bytes(content)

            if is_pdf:
                info = validate_pdf(out_path)
            else:
                info = validate_html(resp.text)

            row["downloaded_on"] = today
            row["sha256"] = digest

            record = DocumentRecord(
                doc_id=doc_id,
                title=row["title"],
                publisher=row["publisher"],
                url=url,
                diseases=disease_list,
                primary_disease=primary_disease,
                language=row["language"],
                doc_type=row["doc_type"],  # type: ignore[arg-type]
                audience=audience_for(row["doc_type"]),
                published_year=row["published_year"],
                version=row["published_year"] or "unversioned",
                downloaded_on=today,
                sha256=digest,
                license=row["license"],
                file_format=file_format,
                local_path=out_path.relative_to(ROOT_DIR).as_posix()
                if out_path.is_relative_to(ROOT_DIR)
                else out_path.as_posix(),
                size_bytes=len(content),
                readable=bool(info.get("readable", False)),
                is_duplicate=is_duplicate,
                duplicate_of=duplicate_of,
            )
            records.append(record)
            print(f"  Saved -> {record.local_path} | readable={record.readable} | dup={is_duplicate}")
    finally:
        if owns_client:
            client.close()

    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    registry_payload = {
        "schema_version": "1.0",
        "total_documents": len(records),
        "documents": [r.model_dump() for r in records],
    }
    registry_path.write_text(json.dumps(registry_payload, indent=2), encoding="utf-8")
    return records


def main() -> None:
    run_download()


if __name__ == "__main__":
    main()
