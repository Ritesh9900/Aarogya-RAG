"""End-to-end integration test wiring AarogyaAPIClient to FastAPI via ASGITransport."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from app.config import Settings
from app.main import create_app
from frontend.components.response_renderer import render_response
from frontend.services.api_client import AarogyaAPIClient


@pytest.mark.anyio
async def test_frontend_client_to_fastapi_end_to_end() -> None:
    settings = Settings(_env_file=None, OPENAI_API_KEY="sk-test")
    mock_graph = MagicMock()
    mock_graph.invoke.return_value = {
        "final_response": "Diabetes ke common symptoms mein pyaas lagna shamil hai.",
        "language": "hinglish",
        "intent": "symptom_inquiry",
        "is_emergency": False,
        "is_verified": True,
        "citations": [
            {
                "chunk_id": "who_fs_diabetes_0007",
                "title": "WHO Fact Sheet - Diabetes",
                "publisher": "WHO",
                "year": "2024",
                "section": "Symptoms",
                "page_number": None,
                "source_url": "https://www.who.int/news-room/fact-sheets/detail/diabetes",
            }
        ],
        "tokens_used": 180,
    }
    mock_qdrant = SimpleNamespace(client=MagicMock())
    app = create_app(
        settings=settings,
        graph_override=mock_graph,
        vector_store_override=mock_qdrant,  # type: ignore[arg-type]
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as hc:
            client = AarogyaAPIClient(client=hc)
            health = await client.check_health()
            assert health.status == "ready"

            payload = await client.query("Diabetes ke symptoms kya hain?", language="hinglish")
            rendered = render_response(payload)

    assert rendered.status == "verified"
    assert "Supporting Sources" in rendered.markdown
    assert "https://www.who.int/news-room/fact-sheets/detail/diabetes" in rendered.markdown
