# Aarogya-RAG Docker Deployment Guide

## 1. 3-Container Architecture
| Service | Container Name | Purpose | Port |
|---|---|---|---|
| **Frontend** | `aarogya-frontend` | Chainlit chat UI + HTTPX client | `127.0.0.1:8500` |
| **Backend** | `aarogya-backend` | FastAPI + LangGraph + Presidio + FastEmbed | `127.0.0.1:8000` (internal in prod) |
| **Vector DB** | `aarogya-qdrant` | Qdrant dense + BM25 storage (`./qdrant_data`) | `127.0.0.1:6333` (internal in prod) |

OpenAI and Langfuse remain external cloud APIs. Only `aarogya-backend` receives `OPENAI_API_KEY` and `LANGFUSE_*` secrets via `env_file: .env`.

## 2. Preserving Existing Qdrant Data
- `./qdrant_data` on the host is bind-mounted to `/qdrant/storage` inside `aarogya-qdrant`.
- **Never run `docker compose down -v`** or delete `./qdrant_data` unless you intend to re-index.
- Before major Qdrant upgrades, copy `./qdrant_data` to a backup folder.

## 3. Build, Startup & Verification Commands
```powershell
# Validate compose configuration
docker compose config --quiet

# Build and start all 3 containers (dev ports bound to 127.0.0.1)
docker compose up -d --build --wait

# Production mode (exposes only Chainlit on 127.0.0.1:8500)
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build --wait

# Check container health & resource usage (8 GB RAM laptop)
docker compose ps
docker stats --no-stream

# Smoke test Qdrant, Backend, Frontend (+ optional synthetic query)
uv run python deployment/smoke_test.py --with-query

# Stop containers (preserves ./qdrant_data)
docker compose down
```

## 4. Security & Resource Decisions
- **Non-root users:** Both `Dockerfile` and `frontend/Dockerfile` run as UID `10001` (`aarogya`).
- **No secrets in images:** `.dockerignore` excludes `.env`, `.venv`, `data/raw/`, and `qdrant_data/`.
- **Pre-cached BM25:** `Qdrant/bm25` is baked into `/app/.fastembed_cache` during `Dockerfile` build so startup requires no HuggingFace download.
- **8 GB RAM Tuning:** Single Uvicorn worker (`--workers 1`), `mem_limit: 1536m` for `backend`, `512m` for `frontend`.

## 5. Interview Questions
1. *Why use two separate Dockerfiles instead of one combined container?* (Decouples Chainlit's OpenTelemetry pins from Langfuse's OpenTelemetry SDK, keeps image layers smaller, and follows single-responsibility container design.)
2. *Why does `backend` use `http://qdrant:6333` instead of `http://localhost:6333` inside Docker Compose?* (Inside a container, `localhost` refers to the container's own loopback interface; Docker Compose's bridge DNS resolves service names like `qdrant` and `backend` on `aarogya-net`.)
