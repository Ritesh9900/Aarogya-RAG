"""Verified source citation validation and Markdown formatting."""

from __future__ import annotations

from urllib.parse import urlparse

from frontend.schemas import CitationItem


def is_safe_url(url: str) -> bool:
    """Allow only http/https URLs to prevent javascript: or data: link injection."""
    try:
        parsed = urlparse(url.strip())
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except ValueError:
        return False


def format_citations_markdown(citations: list[CitationItem]) -> str:
    """Render backend-validated citations into clean Markdown."""
    if not citations:
        return ""

    lines = ["---", "### Supporting Sources"]
    for idx, c in enumerate(citations, start=1):
        page_label = f"p.{c.page_number}" if c.page_number is not None else "Web fact sheet"
        year_part = f", {c.year}" if c.year else ""
        header = f"{idx}. **{c.publisher}** — *{c.title}* ({c.section}, {page_label}{year_part})"
        if is_safe_url(c.source_url):
            lines.append(f"{header} — [View original source]({c.source_url})")
        else:
            lines.append(header)
    return "\n".join(lines)
