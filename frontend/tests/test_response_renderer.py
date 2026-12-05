"""Unit tests for Chainlit response renderer, citation URL validation, and language mapping."""

from frontend.components.chat_settings import resolve_language_code
from frontend.components.citations import format_citations_markdown, is_safe_url
from frontend.components.response_renderer import render_response
from frontend.schemas import CitationItem, QueryResponsePayload


def test_is_safe_url_blocks_javascript_links() -> None:
    assert is_safe_url("https://www.who.int/news-room/fact-sheets/detail/diabetes") is True
    assert is_safe_url("javascript:alert(1)") is False
    assert is_safe_url("data:text/html,<script>") is False


def test_format_citations_markdown_renders_metadata_and_safe_links() -> None:
    md = format_citations_markdown(
        [
            CitationItem(
                chunk_id="who_1",
                title="WHO Diabetes",
                publisher="WHO",
                year="2024",
                section="Symptoms",
                page_number=None,
                source_url="https://www.who.int/diabetes",
            ),
            CitationItem(
                chunk_id="bad_1",
                title="Bad Link",
                publisher="Test",
                year="2024",
                section="Intro",
                page_number=2,
                source_url="javascript:alert(1)",
            ),
        ]
    )
    assert "Supporting Sources" in md
    assert "[View original source](https://www.who.int/diabetes)" in md
    assert "javascript:alert" not in md


def test_render_response_handles_verified_emergency_and_fallback() -> None:
    verified = QueryResponsePayload(
        request_id="r1",
        answer="Common symptoms include thirst.",
        language="en",
        intent="symptom_inquiry",
        is_emergency=False,
        is_verified=True,
        is_fallback=False,
        citations=[
            CitationItem(
                chunk_id="who_1",
                title="WHO Diabetes",
                publisher="WHO",
                year="2024",
                section="Symptoms",
                page_number=None,
                source_url="https://www.who.int/diabetes",
            )
        ],
        disclaimer="Educational only.",
    )
    out_ok = render_response(verified)
    assert out_ok.status == "verified"
    assert "Supporting Sources" in out_ok.markdown

    emergency = verified.model_copy(
        update={
            "is_emergency": True,
            "is_verified": False,
            "is_fallback": True,
            "answer": "Call 112 immediately.",
            "citations": [],
        }
    )
    out_em = render_response(emergency)
    assert out_em.status == "emergency"
    assert "Potential Medical Emergency" in out_em.markdown
    assert "112" in out_em.markdown

    fallback = verified.model_copy(
        update={
            "is_emergency": False,
            "is_verified": False,
            "is_fallback": True,
            "answer": "Insufficient evidence.",
            "citations": [],
        }
    )
    out_fb = render_response(fallback)
    assert out_fb.status == "fallback"
    assert "Verified Information Unavailable" in out_fb.markdown


def test_resolve_language_code() -> None:
    assert resolve_language_code({"language_label": "Auto (Recommended)"}) == "auto"
    assert resolve_language_code({"language_label": "Hindi (हिंदी)"}) == "hi"
    assert resolve_language_code({"language_label": "Hinglish"}) == "hinglish"
    assert resolve_language_code({}) == "auto"
