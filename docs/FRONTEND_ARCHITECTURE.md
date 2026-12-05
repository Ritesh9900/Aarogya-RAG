# Aarogya-RAG Chainlit Frontend Architecture

## 1. Overview & Backend Separation
Aarogya-RAG uses **Chainlit** (`frontend/`) as a lightweight Python conversational UI communicating exclusively with the **FastAPI** backend (`app/`) over async **HTTPX** (`POST /api/v1/query`, `GET /health/ready`).
- All AI business logic (Presidio PII masking, emergency screening, OpenAI normalization/reranking/generation, Qdrant hybrid retrieval, LangGraph orchestration, and Langfuse tracing) remains strictly in `app/`.
- No OpenAI or Langfuse API keys exist in `frontend/`.

## 2. Folder Structure
```text
frontend/
├── app.py                        # Chainlit lifecycle hooks
├── config.py                     # BACKEND_API_URL, API_TIMEOUT_SECONDS
├── schemas.py                    # Pydantic API contract models
├── services/api_client.py        # Async HTTPX REST client
├── components/
│   ├── starters.py               # EN/HI/Hinglish suggested questions
│   ├── chat_settings.py          # cl.ChatSettings language selector
│   ├── citations.py              # Safe URL & source citation renderer
│   ├── safety_alerts.py          # Emergency, fallback & error alerts
│   └── response_renderer.py      # Status-based response formatter
├── .chainlit/config.toml         # Teal theme + privacy/security flags
├── public/                       # Custom CSS & SVG healthcare logos
├── chainlit.md                   # Welcome & medical disclaimer
└── tests/                        # Unit & FastAPI E2E tests
```

## 3. Lifecycle Hooks & Session Management
- `@cl.set_starters`: Displays 4 multilingual starter questions on the welcome screen.
- `@cl.on_chat_start`: Initializes `AarogyaAPIClient`, `cl.ChatSettings` (`Auto`, `English`, `Hindi`, `Hinglish`), and temporary `cl.user_session` state (`language="auto"`, `in_flight=False`).
- `@cl.on_settings_update`: Updates `language` in `cl.user_session`.
- `@cl.on_message`: Enforces an `in_flight` guard against duplicate submissions, shows a generic `"Processing healthcare query..."` message (never streaming unverified tokens), calls `AarogyaAPIClient.query()`, and renders the verified answer, emergency alert, or safe fallback.
- `@cl.on_chat_end`: Closes the `httpx.AsyncClient` cleanly.

## 4. Privacy & Security Decisions
- **No persistence:** No Chainlit data layer or PostgreSQL chat history.
- **Disabled attack surfaces:** `spontaneous_file_upload`, `unsafe_allow_html`, `audio`, `mcp`, and `enable_telemetry` are all `false` in `frontend/.chainlit/config.toml`.
- **Safe links:** `citations.py` permits only `http://` and `https://` URLs.
- **No stack traces or raw query logging** in frontend error notices.

## 5. Local Execution & Testing
Terminal 1 — Qdrant:
```powershell
docker compose up -d --wait
```
Terminal 2 — FastAPI Backend (`http://127.0.0.1:8000`):
```powershell
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Terminal 3 — Chainlit Frontend (`http://127.0.0.1:8500`):
```powershell
uv run chainlit run frontend/app.py --host 127.0.0.1 --port 8500 -w
```
Run tests:
```powershell
uv run pytest frontend/tests
```

## 6. Architectural Trade-Offs & Interview Questions
- **Chainlit vs. React/Next.js:** Chainlit ships a clean conversational UI in pure Python without Node.js/Vite/TypeScript overhead, ideal for an AI Engineering portfolio on an 8 GB RAM laptop; the REST boundary (`AarogyaAPIClient`) still allows swapping in a React UI later without touching `app/`.
- **Interview Questions:**
  1. *Why avoid streaming raw LLM tokens directly to the user in a healthcare RAG app?* (Unverified tokens could contain hallucinated citations or leaked PII before `verifier` runs.)
  2. *Why prevent automatic retries on `POST /api/v1/query` in `AarogyaAPIClient`?* (Each query triggers paid OpenAI calls; blind retries risk duplicate billing and duplicate LangGraph execution.)
