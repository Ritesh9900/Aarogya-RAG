# Experiment Report: Latency & Token Cost Benchmark

**Source:** `evaluation/reports/eval_report.json` (`mode: "smoke"`, `queries_evaluated: 6`).

| Architecture | P50 Latency (ms) | P95 Latency (ms) | Total Tokens (6 queries) | Avg Cost / Query (USD) |
|---|---|---|---|---|
| **Basic RAG** | 4360.14 | 31532.70 | 13849 | \$0.000923 |
| **Hybrid RAG** | 8772.84 | 9211.33 | 32504 | \$0.002167 |
| **Agentic RAG (LangGraph)** | 12645.68 | 23856.42 | 35842 | \$0.002390 |

**Key Observation:** Agentic RAG trades higher P50 latency (`12.65 s` vs `4.36 s`) and token usage (`35,842` vs `13,849`) for `1.0` emergency recall, `1.0` faithfulness, and `0.8708` answer relevance.
