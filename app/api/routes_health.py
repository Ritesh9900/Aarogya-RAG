"""Liveness and readiness health check endpoints."""

from __future__ import annotations

from typing import Annotated

import anyio
from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse

from app.api.dependencies import get_vector_store
from app.retrieval.vector_store import QdrantVectorStore
from app.schemas.api import HealthResponse

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("/live", response_model=HealthResponse, summary="Liveness probe")
async def liveness() -> HealthResponse:
    """Lightweight liveness check confirming the FastAPI process is running."""
    return HealthResponse(status="alive")


@router.get(
    "/ready",
    response_model=HealthResponse,
    summary="Readiness probe",
    responses={503: {"model": HealthResponse}},
)
async def readiness(
    vector_store: Annotated[QdrantVectorStore, Depends(get_vector_store)],
) -> HealthResponse | JSONResponse:
    """Verify Qdrant connectivity off the event loop before marking the service ready."""
    try:
        await anyio.to_thread.run_sync(vector_store.client.get_collections)
        return HealthResponse(status="ready", qdrant_connected=True)
    except Exception:  # noqa: BLE001
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=HealthResponse(status="unavailable", qdrant_connected=False).model_dump(),
        )
