"""Asynchronous HTTPX client communicating exclusively with the FastAPI backend."""

from __future__ import annotations

import httpx
from pydantic import ValidationError

from frontend.schemas import (
    HealthStatusPayload,
    LanguagePreference,
    QueryRequestPayload,
    QueryResponsePayload,
)


class APIClientError(RuntimeError):
    """Base error raised by AarogyaAPIClient."""


class BackendUnavailableError(APIClientError):
    """Raised when the FastAPI backend cannot be reached."""


class BackendTimeoutError(APIClientError):
    """Raised when the FastAPI backend times out."""


class BackendHTTPError(APIClientError):
    """Raised when FastAPI returns a non-2xx HTTP status."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class MalformedResponseError(APIClientError):
    """Raised when FastAPI returns invalid JSON or unexpected schema."""


class AarogyaAPIClient:
    """Async REST client for Aarogya-RAG FastAPI endpoints (no auto-retries on paid queries)."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000",
        timeout_seconds: float = 90.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout_seconds,
        )

    async def aclose(self) -> None:
        """Close the underlying HTTPX client if owned by this instance."""
        if self._owns_client:
            await self._client.aclose()

    async def check_health(self) -> HealthStatusPayload:
        """Check backend readiness via GET /health/ready."""
        try:
            resp = await self._client.get("/health/ready")
            return HealthStatusPayload.model_validate(resp.json())
        except httpx.TimeoutException as exc:
            raise BackendTimeoutError("Backend health check timed out.") from exc
        except httpx.RequestError as exc:
            raise BackendUnavailableError("Backend service is currently unavailable.") from exc
        except (ValueError, ValidationError) as exc:
            raise MalformedResponseError("Invalid health response from backend.") from exc

    async def query(
        self,
        query: str,
        *,
        language: LanguagePreference = "auto",
    ) -> QueryResponsePayload:
        """Submit a healthcare query to POST /api/v1/query without auto-retrying."""
        payload = QueryRequestPayload(query=query.strip(), language=language)
        try:
            resp = await self._client.post("/api/v1/query", json=payload.model_dump())
        except httpx.TimeoutException as exc:
            raise BackendTimeoutError(
                "The request timed out while waiting for the backend."
            ) from exc
        except httpx.RequestError as exc:
            raise BackendUnavailableError("Unable to connect to the Aarogya-RAG backend.") from exc

        if resp.status_code >= 400:
            raise BackendHTTPError(
                resp.status_code,
                f"Backend returned HTTP {resp.status_code}.",
            )

        try:
            return QueryResponsePayload.model_validate(resp.json())
        except (ValueError, ValidationError) as exc:
            raise MalformedResponseError("Received malformed response from backend.") from exc
