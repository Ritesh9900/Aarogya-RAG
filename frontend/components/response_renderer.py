"""Response renderer selecting the appropriate display format from backend status."""

from __future__ import annotations

from dataclasses import dataclass

from frontend.components.citations import format_citations_markdown
from frontend.components.safety_alerts import format_emergency_alert, format_fallback_notice
from frontend.schemas import QueryResponsePayload


@dataclass(frozen=True)
class RenderedResponse:
    """Pure rendered output ready for Chainlit cl.Message."""

    markdown: str
    status: str


def render_response(payload: QueryResponsePayload) -> RenderedResponse:
    """Render a validated backend QueryResponsePayload into Markdown."""
    if payload.is_emergency:
        return RenderedResponse(
            markdown=format_emergency_alert(payload.answer, payload.disclaimer),
            status="emergency",
        )

    if payload.is_fallback or not payload.is_verified:
        return RenderedResponse(
            markdown=format_fallback_notice(payload.answer, payload.disclaimer),
            status="fallback",
        )

    sections = [
        payload.answer,
        "",
        f"*Language: `{payload.language}` | Intent: `{payload.intent}`*",
    ]
    citations_md = format_citations_markdown(payload.citations)
    if citations_md:
        sections.extend(["", citations_md])
    if payload.disclaimer:
        sections.extend(["", f"*{payload.disclaimer}*"])

    return RenderedResponse(
        markdown="\n".join(sections),
        status="verified",
    )
