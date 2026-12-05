"""Metadata enrichment and SHA-256 deduplication for processed chunks."""

from __future__ import annotations

import hashlib
from collections import defaultdict

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from app.ingestion.chunker import count_tokens


class ProcessedChunk(BaseModel):
    """Schema for each processed chunk exported to JSONL."""

    chunk_id: str
    document_id: str
    title: str
    section: str
    source: str
    publisher: str
    year: str
    licence: str
    language: str
    disease: str
    doc_type: str
    page_number: int | None = None
    source_url: str
    token_count: int = Field(ge=0)
    content_sha256: str
    text: str


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def enrich_and_deduplicate(chunks: list[Document]) -> tuple[list[ProcessedChunk], int]:
    """Attach required provenance metadata, compute SHA-256, and remove duplicates."""
    seen_hashes: set[str] = set()
    doc_counters: dict[str, int] = defaultdict(int)
    processed: list[ProcessedChunk] = []
    duplicate_count = 0

    for doc in chunks:
        text = doc.page_content.strip()
        if not text:
            continue

        digest = sha256_text(text)
        if digest in seen_hashes:
            duplicate_count += 1
            continue
        seen_hashes.add(digest)

        meta = doc.metadata
        doc_id = str(meta.get("document_id", "unknown"))
        doc_counters[doc_id] += 1
        chunk_id = f"{doc_id}_{doc_counters[doc_id]:04d}"

        processed.append(
            ProcessedChunk(
                chunk_id=chunk_id,
                document_id=doc_id,
                title=str(meta.get("title", "")),
                section=str(meta.get("section", "General")),
                source=str(meta.get("source", "")),
                publisher=str(meta.get("publisher", "")),
                year=str(meta.get("year", "")),
                licence=str(meta.get("licence", "")),
                language=str(meta.get("language", "en")),
                disease=str(meta.get("disease", "")),
                doc_type=str(meta.get("doc_type", "")),
                page_number=meta.get("page_number"),
                source_url=str(meta.get("source_url", "")),
                token_count=count_tokens(text),
                content_sha256=digest,
                text=text,
            )
        )

    return processed, duplicate_count
