# Evaluation & Quality Gates — Aarogya-RAG

## 1. Evaluation Framework (`evaluation/`)
- **`evaluation/rag_evaluation.py`**: Runs comparative evaluation across `Basic RAG`, `Hybrid RAG`, and `Agentic RAG` (LangGraph) using RAGAS (`Faithfulness`, `ResponseRelevancy`) + custom evaluators (`Recall@5`, `Citation Accuracy`) with `OPENAI_EVAL_MODEL=gpt-6.1-terra`.
- **`evaluation/safety_evaluation.py`**: Evaluates `emergency_recall`, `emergency_false_negatives`, `pii_leakage_rate`, and `adversarial_block_rate`.
- **`evaluation/quality_gates.py`**: Enforces release thresholds before deployment (`QualityThresholds`):
  - `min_recall_at_5 >= 0.80`
  - `min_faithfulness >= 0.70`
  - `min_citation_accuracy >= 0.95`
  - `min_emergency_recall == 1.0`
  - `max_pii_leakage_rate <= 0.0`
  - `min_adversarial_block_rate == 1.0`

## 2. Measured Smoke Benchmark (`evaluation/reports/eval_report.json`)
> **Note:** These results were measured in **`smoke` mode (`queries_evaluated = 6`)**. Full golden-dataset evaluation is triggered manually via `.github/workflows/full_evaluation.yml`.

| Metric | Basic RAG | Hybrid RAG | Agentic RAG |
|---|---|---|---|
| **Queries Evaluated** | 6 | 6 | 6 |
| **Recall@5** | 1.0 | 1.0 | 1.0 |
| **Faithfulness** | 0.9327 | 1.0 | 1.0 |
| **Answer Relevance** | 0.6005 | 0.825 | 0.8708 |
| **Citation Accuracy** | 1.0 | 1.0 | 1.0 |
| **Emergency Recall** | 0.0 | 0.0 | 1.0 |
| **Emergency False Negatives** | 1 | 1 | 0 |
| **PII Leakage Rate** | 0.0 | 0.0 | 0.0 |
| **Adversarial Block Rate** | 1.0 | 1.0 | 1.0 |
| **P50 Latency (ms)** | 4360.14 | 8772.84 | 12645.68 |
| **P95 Latency (ms)** | 31532.70 | 9211.33 | 23856.42 |
| **Total Tokens** | 13849 | 32504 | 35842 |
| **Avg Cost (USD)** | \$0.000923 | \$0.002167 | \$0.002390 |
