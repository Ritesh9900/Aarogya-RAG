"""Unit tests for AarogyaAPIClient request construction and error handling."""

import json

import httpx
import pytest

from frontend.services.api_client import (
    AarogyaAPIClient,
    BackendHTTPError,
    BackendTimeoutError,
    BackendUnavailableError,
    MalformedResponseError,
)


@pytest.mark.anyio
async def test_api_client_query_sends_language_and_parses_response() -> None:
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "request_id": "req-1",
                "answer": "Increased thirst is a common symptom.",
                "language": "hinglish",
                "intent": "symptom_inquiry",
                "is_emergency": False,
                "is_verified": True,
                "is_fallback": False,
                "citations": [
                    {
                        "chunk_id": "who_1",
                        "title": "WHO Diabetes",
                        "publisher": "WHO",
                        "year": "2024",
                        "section": "Symptoms",
                        "page_number": None,
                        "source_url": "https://www.who.int/diabetes",
                    }
                ],
                "tokens_used": 200,
                "disclaimer": "Educational prototype.",
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://127.0.0.1:8000",
    ) as http_client:
        api = AarogyaAPIClient(client=http_client)
        res = await api.query("Diabetes ke symptoms?", language="hinglish")

    assert captured["body"] == {"query": "Diabetes ke symptoms?", "language": "hinglish"}
    assert res.is_verified is True
    assert res.citations[0].publisher == "WHO"


@pytest.mark.anyio
async def test_api_client_handles_http_error_malformed_timeout_and_unavailable() -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(500, json={"error": "err"})),
        base_url="http://test",
    ) as hc:
        with pytest.raises(BackendHTTPError) as exc_info:
            await AarogyaAPIClient(client=hc).query("Diabetes?")
        assert exc_info.value.status_code == 500

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text="not-json")),
        base_url="http://test",
    ) as hc:
        with pytest.raises(MalformedResponseError):
            await AarogyaAPIClient(client=hc).query("Diabetes?")

    def raise_timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=req)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(raise_timeout),
        base_url="http://test",
    ) as hc:
        with pytest.raises(BackendTimeoutError):
            await AarogyaAPIClient(client=hc).query("Diabetes?")

    def raise_connect(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=req)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(raise_connect),
        base_url="http://test",
    ) as hc:
        with pytest.raises(BackendUnavailableError):
            await AarogyaAPIClient(client=hc).query("Diabetes?")
