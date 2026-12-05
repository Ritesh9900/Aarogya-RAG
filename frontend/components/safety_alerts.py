"""Dedicated safety, fallback, and error message formatters."""

from __future__ import annotations


def format_emergency_alert(answer: str, disclaimer: str) -> str:
    """Render a prominent emergency guidance block."""
    parts = [
        "### ⚠️ Potential Medical Emergency",
        "",
        f"> {answer}",
        "",
        "Please seek **immediate emergency medical attention** (call **112** or **108** in India).",
    ]
    if disclaimer:
        parts.extend(["", f"*{disclaimer}*"])
    return "\n".join(parts)


def format_fallback_notice(answer: str, disclaimer: str) -> str:
    """Render an insufficient-evidence or unsupported-query fallback block."""
    parts = [
        "### ℹ️ Verified Information Unavailable",
        "",
        answer,
    ]
    if disclaimer:
        parts.extend(["", f"*{disclaimer}*"])
    return "\n".join(parts)


def format_error_notice(title: str, detail: str) -> str:
    """Render a user-friendly, non-technical error message (never exposes stack traces)."""
    return (
        f"### {title}\n\n"
        f"{detail}\n\n"
        "*Please avoid sharing personal identifiers, medical records, or confidential health details.*"
    )
