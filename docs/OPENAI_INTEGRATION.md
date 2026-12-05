# OpenAI Integration — Aarogya-RAG

## 1. Centralized Service Layer
All OpenAI API calls are routed through two dedicated modules (never scattered across routes or nodes):
- **LLM Inference**: `LLMService` in `app/services/llm_service.py`
- **Dense Embeddings**: `OpenAIEmbeddingService` in `app/embeddings/openai_embeddings.py`

## 2. Models & Configuration (`app/config.py`)
| Purpose | Env Variable | Configured Default |
|---|---|---|
| Primary Chat / Structured Outputs | `OPENAI_MODEL` | `gpt-6-luna` |
| RAGAS / LLM-as-a-Judge | `OPENAI_EVAL_MODEL` | `gpt-6.1-terra` |
| Dense Embeddings | `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` |

## 3. Reliability, Cost & Testing Design
- **Timeouts & Retries**: OpenAI client configured with `timeout=30.0` and `max_retries=2`.
- **Structured Outputs**: Uses LangChain `ChatOpenAI(..., use_responses_api=True)` with Pydantic schemas (`QueryNormalizationOutput`, reranking, and evidence grading) plus token usage extraction (`_extract_total_tokens`).
- **Mockability**: `LLMService` accepts injected `client` or `chat_model` instances so all 65 unit/integration/safety tests run with zero paid API calls.
