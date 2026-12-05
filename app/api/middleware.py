"""Request ID, payload size limit, and privacy-safe structured logging middleware."""

from __future__ import annotations

import json
import logging
import time
import uuid

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("aarogya.api")


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns X-Request-ID, enforces max payload bytes, and logs sanitized metadata."""

    def __init__(self, app, *, max_request_bytes: int = 16384) -> None:
        super().__init__(app)
        self.max_request_bytes = max_request_bytes

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id

        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > self.max_request_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "request_id": request_id,
                            "error": "payload_too_large",
                            "detail": f"Request body exceeds {self.max_request_bytes} bytes.",
                        },
                        headers={"X-Request-ID": request_id},
                    )
            except ValueError:
                pass

        start = time.perf_counter()
        response = await call_next(request)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        response.headers["X-Request-ID"] = request_id

        logger.info(
            json.dumps(
                {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": latency_ms,
                }
            )
        )
        return response
