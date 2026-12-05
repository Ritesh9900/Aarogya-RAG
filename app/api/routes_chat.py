"""Clinical advisory query router backed by the compiled LangGraph workflow."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

import anyio
from fastapi import APIRouter, Depends, Request

from app.api.dependencies import get_concurrency_semaphore, get_workflow_graph
from app.schemas.api import CitationOut, ErrorResponse, QueryRequest, QueryResponse

router = APIRouter(prefix="/api/v1", tags=["Clinical Advisory"])


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a clinical advisory question",
    responses={
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def query_advisory(
    payload: QueryRequest,
    request: Request,
    graph: Annotated[Any, Depends(get_workflow_graph)],
    semaphore: Annotated[asyncio.Semaphore, Depends(get_concurrency_semaphore)],
) -> QueryResponse:
    """Run the safety-aware LangGraph workflow off the event loop under concurrency limits."""
    request_id = getattr(request.state, "request_id", "unknown")

    async with semaphore:
        state = await anyio.to_thread.run_sync(
            graph.invoke,
            {"sanitized_query": payload.query},
        )

    citations = [CitationOut(**c) for c in state.get("citations", [])]
    is_verified = bool(state.get("is_verified", False))
    return QueryResponse(
        request_id=request_id,
        answer=str(state.get("final_response", "")),
        language=str(state.get("language", "en")),
        intent=str(state.get("intent", "routine")),
        is_emergency=bool(state.get("is_emergency", False)),
        is_verified=is_verified,
        is_fallback=not is_verified,
        citations=citations,
        tokens_used=int(state.get("tokens_used", 0)),
    )
