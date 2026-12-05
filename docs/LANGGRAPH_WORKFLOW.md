# LangGraph Agentic Workflow — Aarogya-RAG

## 1. StateGraph Architecture (`app/workflows/graph.py`)
The compiled `StateGraph(GraphState)` orchestrates safety, retrieval, grading, bounded corrective retrieval, generation, and output verification with dependency injection via `WorkflowDependencies`.

```mermaid
flowchart LR
    START([START]) --> IG[input_guard]
    IG --> SR[safety_router]
    SR -->|blocked or emergency| FB[fallback]
    SR -->|routine| QP[query_processor]
    QP --> RET[retriever]
    RET --> RR[reranker]
    RR --> EG[evidence_grader]
    EG -->|insufficient & retry < 2| QR[query_rewriter]
    QR --> RET
    EG -->|insufficient & retries >= 2| FB
    EG -->|sufficient| GEN[generator]
    GEN --> VER[verifier]
    VER -->|pass| END([END])
    VER -->|fail| FB
    FB --> END
```

## 2. Bounded Loops & Budget Controls (`app/config.py`)
- `MAX_RETRIEVAL_RETRIES = 2` (prevents infinite corrective retrieval loops)
- `MAX_LLM_CALLS_PER_REQUEST = 8`
- `MAX_TOKENS_PER_REQUEST = 12000`
- Every node is wrapped with `LangfuseTracer.instrument_node(...)` to capture sanitized latency and state-transition metadata.
