# System Architecture — Aarogya-RAG

## 1. High-Level End-to-End Architecture

```mermaid
flowchart TB
    U[User Browser :8500] --> CL[Chainlit Frontend\naargoya-frontend]
    CL -->|HTTP POST /api/v1/query| FA[FastAPI Backend\naargoya-backend :8000]
    FA --> IG[Input Guard\nPresidio PII + Prompt Security]
    IG --> SR[Safety Router\nLocal Emergency Rules]
    SR -->|Emergency| EF[Emergency Guidance + Fallback]
    SR -->|Routine| QP[Query Processor\nEN/HI/Hinglish -> Clinical EN]
    QP --> HR[Hybrid Retriever\nDense + BM25 + RRF]
    HR <--> QD[(Qdrant :6333\naarogya_medical)]
    HR --> RR[OpenAI LLM Reranker]
    RR --> EG{Evidence Sufficient?}
    EG -->|No & retries < 2| QR[Query Rewriter]
    QR --> HR
    EG -->|No & retries exhausted| SF[Safe Fallback]
    EG -->|Yes| GEN[Grounded Answer Generator]
    GEN --> OV[Output Verifier\nCitations + PII Check]
    OV -->|Pass| RESP[Structured QueryResponse]
    OV -->|Fail| SF
    FA -.->|Sanitized Metadata| LF[Langfuse Cloud]
    QP & RR & EG & GEN <--> OAI[OpenAI API]
```

## 2. Three-Container Deployment Topology
| Container | Service | Port | Responsibility |
|---|---|---|---|
| `aarogya-frontend` | Chainlit + HTTPX | `8500` | Conversational UI, language settings, citation rendering |
| `aarogya-backend` | FastAPI + LangGraph + Presidio | `8000` (internal/host) | Guardrails, hybrid retrieval, agentic orchestration, `/api/v1/query`, `/health`, `/ready` |
| `aarogya-qdrant` | Qdrant | `6333` | Named dense (`1536`-dim) & sparse (`Qdrant/bm25`) vector storage (`./qdrant_data`) |

## 3. Repository Audit Summary (Phase 16)
| Area | Implemented State | Strengths | Known Limitations / Trade-offs |
|---|---|---|---|
| **Backend & DI** | `app/main.py` (`create_app`), `WorkflowDependencies` | Clean FastAPI lifespan + DI overrides for tests | Synchronous `graph.invoke` wrapped in `anyio.to_thread.run_sync` with `asyncio.Semaphore(10)` |
| **Guardrails** | Presidio `BlankSpacyNlpEngine`, regex prompt guard, deterministic emergency rules | Zero LLM cost for PII/emergency screening; `100%` emergency recall in smoke eval | Rule-based emergency patterns may miss novel phrasings outside configured rules |
| **Retrieval** | `HybridRetriever` (OpenAI dense + FastEmbed BM25 + RRF) + `OpenAIReranker` | Exact lexical + semantic matching with Qdrant payload filters | `OpenAIReranker` adds an LLM call per retrieval pass |
| **Observability** | `LangfuseTracer` (`LANGFUSE_CAPTURE_RAW_IO=False`) | Node-level spans, token/cost metadata without leaking raw PII | Requires `LANGFUSE_ENABLED=True` and keys in `.env` for cloud traces |
| **Security & Deps** | Ruff, Bandit (`0` medium/high issues), Trivy, `pip-audit` | Non-root Docker containers; no secrets in images | `pip-audit` flags `diskcache 5.6.3` (`PYSEC-2026-2447`, no upstream fix yet) |
| **Evaluation** | `evaluation/rag_evaluation.py` + `quality_gates.py` | Automated CI quality gates; smoke benchmark executed | Full golden-dataset evaluation must be triggered manually via `full_evaluation.yml` |
