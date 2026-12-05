# Experiment Report: Retrieval & Generation Benchmark

**Source:** `evaluation/reports/eval_report.json` (`mode: "smoke"`, `queries_evaluated: 6`)  
**Models:** `gpt-6-luna` (generation/rerank), `gpt-6.1-terra` (RAGAS judge), `text-embedding-3-small` (dense), `Qdrant/bm25` (sparse)  
**Retrieval Config:** `RETRIEVAL_TOP_K=20`, `FUSION_TOP_K=10`, `RERANK_TOP_K=5`, `MAX_RETRIEVAL_RETRIES=2`

| Architecture | Recall@5 | Faithfulness | Answer Relevance | Citation Accuracy |
|---|---|---|---|---|
| **Basic RAG** | 1.0 | 0.9327 | 0.6005 | 1.0 |
| **Hybrid RAG** | 1.0 | 1.0 | 0.8250 | 1.0 |
| **Agentic RAG (LangGraph)** | 1.0 | 1.0 | 0.8708 | 1.0 |

**Key Observation:** Moving from Basic RAG to Hybrid RAG improved faithfulness (`0.9327 -> 1.0`) and answer relevance (`0.6005 -> 0.8250`). Adding LangGraph query normalization, reranking, and evidence grading further raised answer relevance to `0.8708`.
