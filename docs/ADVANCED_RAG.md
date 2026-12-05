# Advanced RAG Pipeline — Aarogya-RAG

## 1. Retrieval & Ranking Stages
1. **Hybrid Retrieval (`app/retrieval/hybrid_retriever.py`)**:
   - Queries both `dense` (`text-embedding-3-small`) and `sparse` (`Qdrant/bm25`) Qdrant indexes up to `RETRIEVAL_TOP_K=20` candidates each.
   - Supports optional Qdrant payload filtering on `disease`, `doc_type`, `language`, and `publisher` via `build_metadata_filter`.
2. **Reciprocal Rank Fusion (RRF)**:
   - Merges dense and sparse ranked lists into top `FUSION_TOP_K=10` candidates using deterministic RRF scoring (`1 / (k + rank)`), avoiding scale-calibration issues between cosine similarity and BM25 scores.
3. **LLM Reranking (`app/retrieval/reranker.py`)**:
   - `OpenAIReranker` scores the top `10` fused chunks and selects the top `RERANK_TOP_K=5` passages most relevant to the clinical query.
4. **Context Token Budget & Citations**:
   - Enforces `CONTEXT_TOKEN_BUDGET=2500` tokens before generation.
   - `OutputValidator` (`app/guardrails/output_validator.py`) ensures every cited `chunk_id` maps back to an actually retrieved chunk.
