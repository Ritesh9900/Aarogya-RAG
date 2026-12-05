"""Text cleaning and preprocessing utilities for extracted medical documents."""

from __future__ import annotations

import re
import unicodedata

HYPHEN_LINEBREAK_RE = re.compile(r"(\w)-\n(\w)")
MULTI_SPACE_RE = re.compile(r"[ \t]+")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
PAGE_NUMBER_LINE_RE = re.compile(r"^\s*(?:page\s*)?\d+\s*(?:of\s*\d+)?\s*$", re.IGNORECASE)
BULLET_OR_NUMBER_RE = re.compile(r"^(?:[-*•]|\d+[.)]|\([a-zA-Z0-9]+\))\s+")


def _unwrap_soft_linebreaks(text: str) -> str:
    """Join mid-sentence PDF line wraps while preserving paragraphs and list items."""
    lines = text.split("\n")
    merged: list[str] = []
    for line in lines:
        if not line:
            merged.append("")
            continue
        if (
            merged
            and merged[-1]
            and not merged[-1].endswith((".", "!", "?", ":", ";", "।"))
            and not BULLET_OR_NUMBER_RE.match(line)
            and not line.isupper()
        ):
            merged[-1] = f"{merged[-1]} {line}"
        else:
            merged.append(line)
    return "\n".join(merged)


def clean_text(text: str) -> str:
    """Normalize Unicode, fix hyphenated/soft linebreaks, and strip boilerplate."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ").replace("\uf0b7", "- ").replace("•", "- ")
    normalized = HYPHEN_LINEBREAK_RE.sub(r"\1\2", normalized)

    cleaned_lines: list[str] = []
    for raw_line in normalized.split("\n"):
        line = MULTI_SPACE_RE.sub(" ", raw_line).strip()
        if PAGE_NUMBER_LINE_RE.match(line):
            continue
        cleaned_lines.append(line)

    joined = "\n".join(cleaned_lines)
    joined = _unwrap_soft_linebreaks(joined)
    joined = MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()
