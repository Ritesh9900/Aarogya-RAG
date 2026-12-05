# Interview Preparation & Verified Resume Guide — Aarogya-RAG

## 1. End-to-End Component Breakdown (7-Question Framework)

| Component | What It Does | Why Required | How It Works Internally | Alternatives & Trade-offs | Failure Handling & Testing |
|---|---|---|---|---|---|
| **Ingestion (`app/ingestion/`)** | Loads 23 WHO/ICMR/MoHFW PDFs/HTMLs, cleans text, chunks to `500` tokens (`75` overlap) | Raw clinical PDFs have headers/footers and page breaks that break embeddings | PyMuPDF + BeautifulSoup -> `clean_text` -> `RecursiveCharacterTextSplitter.from_tiktoken_encoder` (`cl100k_base`) | Semantic chunking (slower, extra LLM cost) vs fixed token recursive splitting (fast, deterministic) | `quality.py` tracks `file_success_rate` & `page_coverage_rate`; tested in `test_ingestion.py` |
| **Hybrid Retrieval (`app/retrieval/`)** | Combines OpenAI `text-embedding-3-small` + FastEmbed `Qdrant/bm25` via RRF + `OpenAIReranker` | Dense search captures synonyms; BM25 captures exact terms (`HbA1c`, `DKA`, `NCVBDC`) | Top `20` dense + `20` sparse -> RRF top `10` -> `OpenAIReranker` top `5` | Local BGE-M3 (too heavy for 8 GB RAM) vs API dense + CPU ONNX BM25 | Qdrant payload filters + `test_qdrant_indexing.py` |
| **Guardrails (`app/guardrails/`)** | Local PII masking, prompt-injection blocking, emergency red-flag routing, citation check | Prevents PII leaks to OpenAI/Langfuse and catches medical red flags without LLM latency | Presidio `BlankSpacyNlpEngine` + regex rules + `EmergencyScreener` + `OutputValidator` | 500 MB spaCy transformer NER (heavy RAM) vs lightweight `BlankSpacyNlpEngine` | Safe fallback (`EDUCATIONAL_DISCLAIMER`); `test_guardrails.py` |
| **LangGraph (`app/workflows/`)** | Stateful orchestration with bounded corrective retrieval (`MAX_RETRIEVAL_RETRIES=2`) | Single-shot RAG fails on ambiguous/code-mixed queries | `StateGraph(GraphState)` with `WorkflowDependencies` DI and conditional routing | Linear LCEL chain (no corrective loop) vs cyclic `StateGraph` | `MAX_LLM_CALLS_PER_REQUEST=8`, `MAX_TOKENS_PER_REQUEST=12000`; `test_langgraph_workflow.py` |
| **FastAPI + Chainlit** | REST API (`POST /api/v1/query`, `/health`, `/ready`) + Chainlit UI (`:8500`) | Separates UI from backend inference and enforces schemas/concurrency | `anyio.to_thread.run_sync` + `asyncio.Semaphore(10)` + HTTPX client | Monolith Chainlit calling graph directly (harder to test/scale) vs decoupled REST | `RequestContextMiddleware` (`16384` byte cap), `test_api.py`, `test_frontend_to_backend_e2e.py` |
| **LLMOps, Docker & CI/CD** | Langfuse Cloud tracing, 3-container Compose, GitHub Actions + Trivy + rollback | Reproducible deployment and automated AI regression gates | `LangfuseTracer` (`CAPTURE_RAW_IO=False`), GHCR images, `deploy.sh`/`rollback.sh` | Manual deploy (error-prone) vs CI/CD with `quality_gates.py` + `.last_good_images` | Preserves `./qdrant_data` on rollback; smoke test verification |

---

## 2. Categorized Interview Questions & Answers

### Python & OOP
1. **Why use `WorkflowDependencies` dataclass and `create_app(...)` factory in `app/main.py`?**
   It enables **dependency injection**—production uses real `QdrantVectorStore`, `LLMService`, and `LangfuseTracer`, while integration tests inject mock graphs and in-memory stores without monkeypatching globals.
2. **Why wrap `graph.invoke(...)` in `anyio.to_thread.run_sync` with `asyncio.Semaphore(10)`?**
   LangGraph/OpenAI SDK calls are synchronous I/O; running them in a worker thread avoids blocking FastAPI's async event loop, and the semaphore caps concurrent LLM/Qdrant load on an 8 GB RAM host.

### RAG, Embeddings, RRF & Multilingual Processing
3. **Why use Reciprocal Rank Fusion (RRF) instead of normalizing cosine and BM25 scores?**
   Cosine similarity (`[-1, 1]`) and BM25 scores (`[0, inf)`) live on incompatible scales. RRF fuses by rank (`1 / (k + rank)`), making fusion scale-invariant and hyperparameter-light.
4. **How do you handle Hinglish queries without losing clinical precision?**
   `detect_language_local` identifies Devanagari (`hi`) and Romanized Hindi markers (`hinglish`) at zero cost; `QueryProcessor` normalizes the query into clinical English while preserving acronyms (`HbA1c`), units (`140/90 mmHg`), and negations (`nahi` -> `not`), then instructs generation in the user's original language.

### Responsible AI, Evaluation & LLMOps
5. **Why run `EmergencyScreener` before `LLMService`?**
   Deterministic local rules guarantee `0` LLM latency, `$0` API cost, and `100%` reproducibility on known red-flag patterns (`emergency_recall = 1.0` in smoke eval, vs `0.0` for Basic/Hybrid RAG).
6. **How do you prevent PII from reaching OpenAI or Langfuse?**
   `input_guard` runs Presidio (`PIIAnonymizer`) first, `LANGFUSE_CAPTURE_RAW_IO` defaults to `False`, and `OutputValidator` checks the generated answer for PII before returning.

### Docker & CI/CD
7. **Why separate `frontend/.venv` from the root `.venv`?**
   `chainlit==2.12.0` pulls `traceloop-sdk` requiring `opentelemetry-sdk<1.39`, whereas `langfuse==5.3.0` in the backend uses `opentelemetry-sdk==1.46.1`. Separate Dockerfiles and venvs cleanly isolate conflicting OpenTelemetry trees.
8. **How does `deploy.sh` / `rollback.sh` protect Qdrant data?**
   It records `PREV_BACKEND` and `PREV_FRONTEND` image tags in `deployment/.last_good_images`, runs `deployment/smoke_test.py`, and rolls back only application containers without removing `./qdrant_data`.

---

## 3. Verified Resume-Ready Project Bullets
- Built **Aarogya-RAG**, a safety-aware cross-lingual (English, Hindi, Hinglish) healthcare information prototype grounded in **23** curated WHO, ICMR, and MoHFW publications (**833** indexed chunks in Qdrant).
- Implemented **Hybrid + Agentic RAG** combining OpenAI `text-embedding-3-small` dense vectors, FastEmbed `Qdrant/bm25` sparse vectors, Reciprocal Rank Fusion, OpenAI reranking, and a bounded LangGraph corrective retrieval loop (`MAX_RETRIEVAL_RETRIES=2`), improving smoke-eval **Answer Relevance** from **0.6005** (Basic RAG) to **0.8708** and **Faithfulness** from **0.9327** to **1.0**.
- Engineered local **Responsible AI guardrails** using Microsoft Presidio (`BlankSpacyNlpEngine`), deterministic emergency red-flag screening (**1.0** emergency recall in smoke eval), prompt-injection guards, and citation verification.
- Delivered a **3-container Docker Compose** stack (Chainlit `:8500`, FastAPI `:8000`, Qdrant `:6333`) with Langfuse Cloud tracing, **65** automated `pytest` tests (**93%** coverage), Ruff/Bandit/Trivy security gates, and GitHub Actions CI/CD with automated rollback.
