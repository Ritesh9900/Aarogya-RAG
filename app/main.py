"""FastAPI application entrypoint with lifespan management and centralized error handling."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.middleware import RequestContextMiddleware
from app.api.routes_chat import router as chat_router
from app.api.routes_health import router as health_router
from app.config import Settings, get_settings
from app.observability.langfuse_client import LangfuseTracer
from app.retrieval.vector_store import QdrantVectorStore
from app.workflows.graph import WorkflowDependencies, build_aarogya_graph

logger = logging.getLogger("aarogya.app")


def create_app(
    *,
    settings: Settings | None = None,
    graph_override: Any | None = None,
    vector_store_override: QdrantVectorStore | None = None,
) -> FastAPI:
    """Application factory creating a configured FastAPI instance."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        logging.basicConfig(level=getattr(logging, cfg.LOG_LEVEL.upper(), logging.INFO))
        vector_store = vector_store_override or QdrantVectorStore(settings=cfg)
        tracer = LangfuseTracer(settings=cfg)
        deps = WorkflowDependencies(settings=cfg, tracer=tracer)
        fastapi_app.state.vector_store = vector_store
        fastapi_app.state.tracer = tracer
        fastapi_app.state.graph = graph_override or build_aarogya_graph(deps)
        fastapi_app.state.semaphore = asyncio.Semaphore(cfg.MAX_CONCURRENT_REQUESTS)
        logger.info("Aarogya-RAG FastAPI lifespan initialized.")
        yield
        logger.info("Aarogya-RAG FastAPI lifespan shutting down.")

    fastapi_app = FastAPI(
        title="Aarogya-RAG Clinical Advisory API",
        description=(
            "Safety-aware cross-lingual clinical information API (English, Hindi, Hinglish) "
            "grounded in WHO, ICMR, and MoHFW sources. Educational prototype only."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    fastapi_app.add_middleware(
        RequestContextMiddleware,
        max_request_bytes=cfg.MAX_REQUEST_BYTES,
    )

    @fastapi_app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        request_id = getattr(request.state, "request_id", "unknown")
        return JSONResponse(
            status_code=422,
            content={
                "request_id": request_id,
                "error": "validation_error",
                "detail": "Invalid request payload.",
            },
            headers={"X-Request-ID": request_id},
        )

    @fastapi_app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        request_id = getattr(request.state, "request_id", "unknown")
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "request_id": request_id,
                "error": "http_error",
                "detail": str(exc.detail),
            },
            headers={"X-Request-ID": request_id},
        )

    @fastapi_app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        request_id = getattr(request.state, "request_id", "unknown")
        logger.error("Unhandled error request_id=%s type=%s", request_id, type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "request_id": request_id,
                "error": "internal_server_error",
                "detail": "An unexpected error occurred. Please retry later.",
            },
            headers={"X-Request-ID": request_id},
        )

    fastapi_app.include_router(health_router)
    fastapi_app.include_router(chat_router)
    return fastapi_app


app = create_app()
