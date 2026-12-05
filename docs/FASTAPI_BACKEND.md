# FastAPI Backend — Aarogya-RAG

## 1. Application Factory & Lifespan (`app/main.py`)
`create_app(...)` initializes:
- `QdrantVectorStore` (`app.state.vector_store`)
- `LangfuseTracer` (`app.state.tracer`)
- Compiled LangGraph workflow via `build_aarogya_graph(deps)` (`app.state.graph`)
- `asyncio.Semaphore(cfg.MAX_CONCURRENT_REQUESTS)` (`10` concurrent requests)

Supports `graph_override` and `vector_store_override` for isolated FastAPI integration testing.

## 2. Endpoints
| Method & Path | Purpose | Response Model |
|---|---|---|
| `GET /health` | Liveness probe | `HealthResponse` |
| `GET /ready` | Readiness probe (verifies Qdrant connectivity) | `HealthResponse` |
| `POST /api/v1/query` | Safety-aware clinical advisory query | `QueryResponse` |

## 3. Request & Concurrency Handling (`app/api/routes_chat.py`)
- `RequestContextMiddleware` assigns a unique `X-Request-ID` and enforces `MAX_REQUEST_BYTES=16384` (HTTP `413`).
- `POST /api/v1/query` validates `QueryRequest` (`query` 1–1500 chars, `language` in `auto | en | hi | hinglish`), executes `graph.invoke(...)` inside `anyio.to_thread.run_sync(...)` guarded by `asyncio.Semaphore`, and returns `QueryResponse` with `citations`, `is_emergency`, `is_verified`, `is_fallback`, `tokens_used`, and `EDUCATIONAL_DISCLAIMER`.
- Centralized exception handlers return sanitized `ErrorResponse` JSON (`422`, `4xx`, `500`) without leaking stack traces or PII.
