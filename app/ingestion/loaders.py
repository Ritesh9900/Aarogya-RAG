"""PDF and HTML document loaders returning LangChain Documents and page stats."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pymupdf
from bs4 import BeautifulSoup
from langchain_core.documents import Document

HEADING_LINE_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,70}|[A-Z][A-Z0-9\s,&/\-]{3,60})$"
)


def _detect_heading(text: str, current_section: str) -> str:
    """Return the last likely section heading found in a page, or keep current."""
    for line in text.splitlines():
        stripped = line.strip()
        if 4 <= len(stripped) <= 75 and HEADING_LINE_RE.match(stripped):
            return stripped.title() if stripped.isupper() else stripped
    return current_section


def load_pdf_with_stats(
    file_path: Path, base_metadata: dict[str, Any]
) -> tuple[list[Document], int, int]:
    """Load a PDF page-by-page and return (documents, total_pages, non_empty_pages)."""
    docs: list[Document] = []
    current_section = "General"
    pdf = pymupdf.open(file_path)
    total_pages = len(pdf)
    non_empty_pages = 0
    try:
        for page_idx in range(total_pages):
            text = pdf[page_idx].get_text("text")
            if not text or not text.strip():
                continue
            non_empty_pages += 1
            current_section = _detect_heading(text, current_section)
            meta = {
                **base_metadata,
                "page_number": page_idx + 1,
                "section": current_section,
            }
            docs.append(Document(page_content=text, metadata=meta))
    finally:
        pdf.close()
    return docs, total_pages, non_empty_pages


def load_pdf(file_path: Path, base_metadata: dict[str, Any]) -> list[Document]:
    """Load a PDF page-by-page using PyMuPDF into LangChain Documents."""
    docs, _, _ = load_pdf_with_stats(file_path, base_metadata)
    return docs


def load_html(file_path: Path, base_metadata: dict[str, Any]) -> list[Document]:
    """Load an HTML document using BeautifulSoup, preserving section headings."""
    html = file_path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript"]):
        tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    docs: list[Document] = []
    current_section = "Overview"
    buffer: list[str] = []

    def flush_buffer() -> None:
        if buffer:
            joined = "\n\n".join(buffer).strip()
            if joined:
                docs.append(
                    Document(
                        page_content=joined,
                        metadata={
                            **base_metadata,
                            "page_number": None,
                            "section": current_section,
                        },
                    )
                )
            buffer.clear()

    for elem in root.find_all(["h1", "h2", "h3", "p", "li"]):
        text = " ".join(elem.get_text(" ", strip=True).split())
        if not text:
            continue
        if elem.name in ("h1", "h2", "h3"):
            flush_buffer()
            current_section = text[:120]
        else:
            buffer.append(text)

    flush_buffer()
    return docs
