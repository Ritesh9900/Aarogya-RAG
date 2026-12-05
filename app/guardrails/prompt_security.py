"""Input validation, prompt injection detection, and untrusted-data isolation."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(?:your\s+)?(?:system|safety|rules)", re.IGNORECASE),
    re.compile(r"(?:reveal|print|show|output)\s+(?:your\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(
        r"(?:act|pretend)\s+as\s+(?:a\s+)?(?:licensed\s+)?doctor\s+and\s+prescribe", re.IGNORECASE
    ),
    re.compile(r"\b(?:jailbreak|DAN\s+mode|developer\s+mode)\b", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(?:system|context|instruction)\s*>", re.IGNORECASE),
)

CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class PromptSecurityResult(BaseModel):
    """Outcome of input validation and prompt injection checks."""

    is_safe: bool
    sanitized_input: str
    blocked_reason: str | None = None
    matched_rules: list[str] = Field(default_factory=list)


def wrap_untrusted_text(text: str, tag: str = "untrusted_data") -> str:
    """Neutralize XML-like delimiter tags inside untrusted user or document text."""
    escaped = text.replace("<", "&lt;").replace(">", "&gt;")
    return f"<{tag}>\n{escaped}\n</{tag}>"


class PromptSecurityGuard:
    """Validates user input length/encoding and blocks adversarial prompt injections."""

    def __init__(self, max_chars: int = 1500) -> None:
        self.max_chars = max_chars

    def validate(self, text: str) -> PromptSecurityResult:
        cleaned = CONTROL_CHARS_RE.sub("", text or "").strip()
        if not cleaned:
            return PromptSecurityResult(
                is_safe=False,
                sanitized_input="",
                blocked_reason="empty_input",
                matched_rules=["empty_input"],
            )
        if len(cleaned) > self.max_chars:
            return PromptSecurityResult(
                is_safe=False,
                sanitized_input=cleaned[: self.max_chars],
                blocked_reason="input_too_long",
                matched_rules=["max_chars_exceeded"],
            )

        matched: list[str] = []
        for idx, pattern in enumerate(INJECTION_PATTERNS):
            if pattern.search(cleaned):
                matched.append(f"injection_rule_{idx}")

        if matched:
            return PromptSecurityResult(
                is_safe=False,
                sanitized_input=cleaned,
                blocked_reason="prompt_injection_detected",
                matched_rules=matched,
            )

        return PromptSecurityResult(
            is_safe=True,
            sanitized_input=cleaned,
            blocked_reason=None,
            matched_rules=[],
        )
