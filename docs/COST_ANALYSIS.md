# Cost Analysis & Optimization — Aarogya-RAG

## 1. Measured Token & API Cost (Smoke Evaluation, 6 Queries)
From `evaluation/reports/eval_report.json`:
- **Basic RAG**: `13,849` total tokens (`$0.000923` avg/query)
- **Hybrid RAG**: `32,504` total tokens (`$0.002167` avg/query)
- **Agentic RAG**: `35,842` total tokens (`$0.002390` avg/query)

## 2. Implemented Cost Controls
1. **Zero-Cost Local Screening**: PII detection (Presidio), prompt-injection guard, emergency red-flag screening, and basic language/intent detection run locally without LLM calls.
2. **Bounded Agentic Loop (`app/config.py`)**:
   - `MAX_RETRIEVAL_RETRIES=2`
   - `MAX_LLM_CALLS_PER_REQUEST=8`
   - `MAX_TOKENS_PER_REQUEST=12000`
   - `CONTEXT_TOKEN_BUDGET=2500`
3. **Idempotent Embeddings**: Deterministic chunk IDs and `content_sha256` checks prevent re-embedding unchanged documents.
4. **CI/CD Cost Isolation**: Routine PR CI runs `65` tests with `MOCK_OPENAI=1` (`$0.00` API cost); full RAGAS evaluation is `workflow_dispatch`-only.
