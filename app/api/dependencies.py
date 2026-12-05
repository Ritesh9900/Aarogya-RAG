"""FastAPI dependency injection providers."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import Request

from app.config import Settings, get_settings
from app.observability.langfuse_client import LangfuseTracer
from app.retrieval.vector_store import QdrantVectorStore


def get_app_settings() -> Settings:
    """Return cached application settings."""
    return get_settings()


def get_workflow_graph(request: Request) -> Any:
    """Return compiled LangGraph workflow initialized during app lifespan."""
    return request.app.state.graph


def get_vector_store(request: Request) -> QdrantVectorStore:
    """Return QdrantVectorStore initialized during app lifespan."""
    return request.app.state.vector_store


def get_concurrency_semaphore(request: Request) -> asyncio.Semaphore:
    """Return request concurrency limiter semaphore."""
    return request.app.state.semaphore


def get_tracer(request: Request) -> LangfuseTracer:
    """Return LangfuseTracer initialized during app lifespan."""
    return request.app.state.tracer
