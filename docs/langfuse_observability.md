# Langfuse Cloud Observability Guide

Aarogya-RAG uses **Langfuse Cloud** (free Hobby tier) for lightweight LLM observability without self-hosting ClickHouse, PostgreSQL, or Redis on an 8 GB RAM laptop.

## Configuration Switches (`.env`)
```env
LANGFUSE_ENABLED=false
LANGFUSE_CAPTURE_RAW_IO=false
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
PROMPT_VERSION=v1.0.0
```
- **Privacy by Default (`LANGFUSE_CAPTURE_RAW_IO=false`):** Raw user queries, normalized queries, and generated answers are stripped before sending spans to Langfuse. Only sanitized metadata (`request_id`, `node`, `latency_ms`, `model`, `prompt_version`, `language`, `intent`, `retry_count`, `tokens_used`, `estimated_cost_usd`, `is_emergency`, `is_blocked`, `is_verified`, `error`) is recorded.
- **Fail-Safe Degradation:** If `LANGFUSE_ENABLED=false`, keys are missing, or Langfuse Cloud is unreachable, `LangfuseTracer` degrades to a no-op so API requests continue uninterrupted.

## Inspecting & Debugging Traces in Langfuse UI
1. Open your project at [cloud.langfuse.com](https://cloud.langfuse.com) → **Traces**.
2. Filter by **Trace ID / `request_id`** (returned in the `X-Request-ID` HTTP response header) to inspect a specific request.
3. Expand spans to view per-node timings (`input_guard`, `safety_router`, `query_processor`, `retriever`, `reranker`, `evidence_grader`, `query_rewriter`, `generator`, `verifier`, `fallback`):
   - **Bottlenecks:** Compare `latency_ms` across `retriever` vs. `reranker` vs. `generator`.
   - **Retrieval Issues:** Filter traces where `retry_count > 0`.
   - **Safety Events:** Filter by `is_emergency=true` or `is_blocked=true`.
   - **Cost & Quality:** Track `tokens_used`, `estimated_cost_usd`, `prompt_version`, and logged RAGAS evaluation scores (`log_eval_score`).
