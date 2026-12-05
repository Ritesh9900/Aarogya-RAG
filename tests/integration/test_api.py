"""Integration tests for FastAPI backend using TestClient and mocked LangGraph/Qdrant."""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _make_test_app(
    *,
    graph_return: dict | None = None,
    graph_error: Exception | None = None,
    qdrant_healthy: bool = True,
    max_request_bytes: int = 16384,
):
    settings = Settings(
        _env_file=None,
        OPENAI_API_KEY="sk-test",
        MAX_REQUEST_BYTES=max_request_bytes,
        MAX_CONCURRENT_REQUESTS=4,
    )
    mock_graph = MagicMock()
    if graph_error is not None:
        mock_graph.invoke.side_effect = graph_error
    else:
        mock_graph.invoke.return_value = graph_return or {
            "final_response": "Common symptoms include increased thirst [who_fs_diabetes_0007].",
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
                    "source_url": "https://who.int/diabetes",
                }
            ],
            "tokens_used": 210,
        }

    mock_qdrant_client = MagicMock()
    if qdrant_healthy:
        mock_qdrant_client.get_collections.return_value = []
    else:
        mock_qdrant_client.get_collections.side_effect = ConnectionError("Qdrant down")

    mock_store = SimpleNamespace(client=mock_qdrant_client)
    return create_app(
        settings=settings,
        graph_override=mock_graph,
        vector_store_override=mock_store,  # type: ignore[arg-type]
    )


def test_health_live_and_ready_endpoints() -> None:
    app_ok = _make_test_app(qdrant_healthy=True)
    with TestClient(app_ok) as client:
        live = client.get("/health/live")
        assert live.status_code == 200
        assert live.json() == {"status": "alive", "qdrant_connected": None}
        assert "X-Request-ID" in live.headers

        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json() == {"status": "ready", "qdrant_connected": True}

    app_down = _make_test_app(qdrant_healthy=False)
    with TestClient(app_down) as client:
        unready = client.get("/health/ready")
        assert unready.status_code == 503
        assert unready.json()["qdrant_connected"] is False


def test_query_endpoint_routine_and_privacy_safe_logging(caplog) -> None:
    app = _make_test_app()
    secret_query = "Mera phone 9876543210 hai, diabetes ke symptoms kya hain?"
    with caplog.at_level(logging.INFO), TestClient(app) as client:
        resp = client.post(
            "/api/v1/query",
            json={"query": secret_query},
            headers={"X-Request-ID": "req-123"},
        )

    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "req-123"
    body = resp.json()
    assert body["request_id"] == "req-123"
    assert body["is_verified"] is True
    assert body["is_fallback"] is False
    assert body["language"] == "hinglish"
    assert body["citations"][0]["chunk_id"] == "who_fs_diabetes_0007"
    assert "9876543210" not in caplog.text
    assert secret_query not in caplog.text


def test_query_endpoint_emergency_route() -> None:
    app = _make_test_app(
        graph_return={
            "final_response": "Call 112 immediately.",
            "language": "en",
            "intent": "emergency",
            "is_emergency": True,
            "is_verified": False,
            "citations": [],
            "tokens_used": 0,
        }
    )
    with TestClient(app) as client:
        resp = client.post("/api/v1/query", json={"query": "Severe chest pain"})

    assert resp.status_code == 200
    data = resp.json()
    assert data["is_emergency"] is True
    assert data["is_fallback"] is True
    assert "112" in data["answer"]


def test_validation_size_limit_and_unhandled_error() -> None:
    app_small = _make_test_app(max_request_bytes=40)
    with TestClient(app_small) as client:
        too_big = client.post("/api/v1/query", json={"query": "A" * 100})
        assert too_big.status_code == 413
        assert too_big.json()["error"] == "payload_too_large"

        invalid = client.post("/api/v1/query", json={"query": ""})
        assert invalid.status_code == 422
        assert invalid.json()["error"] == "validation_error"

    app_err = _make_test_app(graph_error=RuntimeError("unexpected crash"))
    with TestClient(app_err, raise_server_exceptions=False) as client:
        err_resp = client.post("/api/v1/query", json={"query": "Diabetes?"})
        assert err_resp.status_code == 500
        assert err_resp.json()["error"] == "internal_server_error"
        assert "unexpected crash" not in err_resp.text


def test_swagger_openapi_schema_available() -> None:
    app = _make_test_app()
    with TestClient(app) as client:
        openapi = client.get("/openapi.json")
        assert openapi.status_code == 200
        assert "/api/v1/query" in openapi.json()["paths"]
