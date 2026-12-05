# LLMOps & Observability — Aarogya-RAG

## 1. Langfuse Cloud Integration (`app/observability/langfuse_client.py`)
`LangfuseTracer` wraps the entire workflow (`trace_workflow`) and each LangGraph node (`instrument_node`) to record:
- `request_id` correlation
- Node-level execution latency (`total_latency_ms`)
- Token usage (`tokens_used`), `retry_count`, `is_emergency`, `is_blocked`, and `PROMPT_VERSION` (`v1.0.0`)

## 2. Trace Privacy Controls
- `LANGFUSE_ENABLED` defaults to `False` in local/CI test environments.
- `LANGFUSE_CAPTURE_RAW_IO` defaults to `False` so raw user queries or unmasked text are **not** exported to Langfuse Cloud.
- All PII masking via Presidio executes **prior** to any trace or LLM call.

## 3. Operational Monitoring & CI/CD Integration
See [langfuse_observability.md](langfuse_observability.md) and [CICD_PIPELINE.md](CICD_PIPELINE.md) for trace setup and release quality gates.
