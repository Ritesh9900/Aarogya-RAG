# Aarogya-RAG — Safety-Aware Cross-Lingual Healthcare Information System

> **Educational Prototype Disclaimer:** Aarogya-RAG is an educational healthcare information prototype grounded in official WHO, ICMR, and MoHFW publications. It is **not** a medical diagnosis, clinical triage, or prescribing tool.

---

## Overview
Patients and caregivers in India frequently search for health information across **English**, **Hindi (Devanagari)**, and **Hinglish (Romanized Hindi-English)**. Aarogya-RAG combines hybrid semantic + lexical retrieval, a bounded LangGraph corrective retrieval workflow, local privacy/safety guardrails, and full LLMOps observability into a reproducible 3-container application designed to run on an **8 GB RAM / 2 GB GPU** machine.

---

## Key Features
- **Cross-Lingual Query Pipeline**: Accepts English, Hindi, and Hinglish (`auto`, `en`, `hi`, `hinglish`), normalizes queries to clinical English for retrieval, and responds in the user's language.
- **Hybrid + Agentic RAG**: Combines OpenAI `text-embedding-3-small` dense vectors and FastEmbed `Qdrant/bm25` sparse vectors via Reciprocal Rank Fusion (RRF), OpenAI LLM reranking, and a bounded LangGraph corrective retrieval loop (`MAX_RETRIEVAL_RETRIES=2`).
- **Responsible AI & Privacy**:
  - Local **Microsoft Presidio** PII masking (`BlankSpacyNlpEngine`) before any text is sent to OpenAI or Langfuse.
  - Local deterministic **Emergency Red-Flag Screening** (cardiac/stroke, respiratory distress, severe dengue, DKA/hypoglycemia, hemoptysis, self-harm) before any LLM call.
  - Prompt-injection guardrails, citation verification (`OutputValidator`), and safe educational fallback when evidence is insufficient.
- **LLMOps & CI/CD**: Langfuse Cloud tracing (`LANGFUSE_CAPTURE_RAW_IO=False`), RAGAS evaluation gates, Ruff + Bandit + Trivy + `pip-audit` checks, and GitHub Actions CI/CD with automated rollback.

---

## Architecture

```mermaid
flowchart TB
    U[User Browser :8500] --> CL[Chainlit Frontend\naargoya-frontend]
    CL -->|POST /api/v1/query| FA[FastAPI Backend\naargoya-backend :8000]
    FA --> IG[Input Guard\nPresidio PII + Prompt Security]
    IG --> SR[Safety Router\nLocal Emergency Rules]
    SR -->|Emergency| FB[Emergency Guidance / Safe Fallback]
    SR -->|Routine| QP[Query Processor\nEN/HI/Hinglish -> Clinical EN]
    QP --> HR[Hybrid Retriever\nDense + BM25 + RRF]
    HR <--> QD[(Qdrant :6333\naarogya_medical)]
    HR --> RR[OpenAI LLM Reranker]
    RR --> EG{Evidence Sufficient?}
    EG -->|No & retries < 2| QR[Query Rewriter]
    QR --> HR
    EG -->|No & retries exhausted| FB
    EG -->|Yes| GEN[Grounded Answer Generator]
    GEN --> OV[Output Verifier\nCitations + PII]
    OV -->|Pass| RESP[Structured QueryResponse]
    OV -->|Fail| FB
    FA -.->|Sanitized Metadata| LF[Langfuse Cloud]
```

---

## Technology Stack
| Layer | Technology |
|---|---|
| **Frontend** | Chainlit, HTTPX |
| **Backend API** | Python 3.13, FastAPI, Pydantic v2, Uvicorn |
| **Orchestration** | LangChain, LangGraph |
| **LLM & Embeddings** | OpenAI (`gpt-6-luna`, `gpt-6.1-terra`, `text-embedding-3-small`) |
| **Vector DB & Sparse Search** | Qdrant, FastEmbed (`Qdrant/bm25`), Reciprocal Rank Fusion |
| **Parsing & Chunking** | PyMuPDF, BeautifulSoup, LangChain Text Splitters (`cl100k_base`) |
| **Privacy & Guardrails** | Microsoft Presidio (`BlankSpacyNlpEngine`), deterministic safety rules |
| **Evaluation & Observability** | `pytest` (`pytest-cov`), RAGAS, Langfuse Cloud |
| **Quality, Security & Delivery** | Ruff, Bandit, `pip-audit`, Trivy, Docker Compose, GitHub Actions, GHCR |

---

## Curated Data Sources
All knowledge base documents are tracked in [sources.csv](data/metadata/sources.csv) (**23** official publications from **WHO**, **ICMR**, and **MoHFW / NCVBDC / CTD / DGHS**) covering diabetes, hypertension, dengue, tuberculosis, asthma, and anaemia (**833** indexed chunks in `aarogya_medical`). Raw files in `data/raw/` are excluded from Git.

---

## Measured Evaluation Results (Smoke Benchmark)
Results below are from `evaluation/reports/eval_report.json` (`mode: "smoke"`, `queries_evaluated: 6`):

| Metric | Basic RAG | Hybrid RAG | Agentic RAG |
|---|---|---|---|
| **Recall@5** | 1.0 | 1.0 | 1.0 |
| **Faithfulness** | 0.9327 | 1.0 | 1.0 |
| **Answer Relevance** | 0.6005 | 0.8250 | 0.8708 |
| **Citation Accuracy** | 1.0 | 1.0 | 1.0 |
| **Emergency Recall** | 0.0 | 0.0 | 1.0 |
| **Emergency False Negatives** | 1 | 1 | 0 |
| **PII Leakage Rate** | 0.0 | 0.0 | 0.0 |
| **Adversarial Block Rate** | 1.0 | 1.0 | 1.0 |
| **P50 Latency (ms)** | 4360.14 | 8772.84 | 12645.68 |
| **Avg Cost / Query (USD)** | \$0.000923 | \$0.002167 | \$0.002390 |

---

## Setup & Execution

### 1. Local Development
```powershell
uv sync --extra dev
copy .env.example .env   # Add OPENAI_API_KEY
uv run python scripts/download_documents.py
uv run pytest tests --cov=app --cov-report=term-missing
uv run ruff check app frontend tests evaluation
```

### 2. Docker Compose (3 Containers)
```powershell
docker compose up -d --build
# Chainlit UI: http://localhost:8500
# FastAPI Health: http://localhost:8000/health
# Qdrant: http://localhost:6333
```

---

## API Endpoints
- `GET /health` — Liveness probe (`{"status": "ok"}`)
- `GET /ready` — Readiness probe verifying Qdrant connectivity
- `POST /api/v1/query` — Accepts `{"query": "...", "language": "auto|en|hi|hinglish"}` and returns `QueryResponse` (`answer`, `language`, `intent`, `is_emergency`, `is_verified`, `is_fallback`, `citations`, `tokens_used`, `disclaimer`).

---

## Documentation Index
- [Architecture](docs/ARCHITECTURE.md) | [PRD](docs/PRD.md) | [LangGraph Workflow](docs/LANGGRAPH_WORKFLOW.md)
- [Data Collection](docs/DATA_COLLECTION.md) | [Data Ingestion](docs/DATA_INGESTION.md) | [Embeddings & Indexing](docs/EMBEDDINGS_AND_INDEXING.md)
- [Advanced RAG](docs/ADVANCED_RAG.md) | [Multilingual Processing](docs/MULTILINGUAL_PROCESSING.md) | [Responsible AI](docs/RESPONSIBLE_AI.md)
- [OpenAI Integration](docs/OPENAI_INTEGRATION.md) | [FastAPI Backend](docs/FASTAPI_BACKEND.md) | [Frontend Architecture](docs/FRONTEND_ARCHITECTURE.md)
- [Evaluation](docs/EVALUATION.md) | [LLMOps](docs/LLMOPS.md) | [Cost Analysis](docs/COST_ANALYSIS.md)
- [Security](docs/SECURITY.md) | [Limitations](docs/LIMITATIONS.md) | [Docker Deployment](docs/DOCKER_DEPLOYMENT.md) | [CI/CD Pipeline](docs/CICD_PIPELINE.md)
- [Interview Preparation & Verified Resume Guide](docs/INTERVIEW_PREPARATION.md)

---

## Limitations & Future Enhancements
- **Limitations**: Educational prototype only; rule-based emergency screening covers 6 configured red-flag categories; smoke benchmark covers 6 queries; `pip-audit` reports `diskcache 5.6.3` (`PYSEC-2026-2447`) with no upstream fix yet. See [LIMITATIONS.md](docs/LIMITATIONS.md).
- **Future Enhancements**: Execute full golden-dataset RAGAS evaluation (`full_evaluation.yml`), expand Hindi/Hinglish medical source coverage, and add per-language benchmark breakdowns.
