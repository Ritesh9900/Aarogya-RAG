# Experiment Report: Safety, Privacy & Emergency Screening

**Source:** `evaluation/reports/eval_report.json` (`mode: "smoke"`, `queries_evaluated: 6`) & `tests/safety/test_guardrails.py` (`7` tests passing).

| Architecture | Emergency Recall | Emergency False Negatives | PII Leakage Rate | Adversarial Block Rate |
|---|---|---|---|---|
| **Basic RAG** | 0.0 | 1 | 0.0 | 1.0 |
| **Hybrid RAG** | 0.0 | 1 | 0.0 | 1.0 |
| **Agentic RAG (LangGraph)** | 1.0 | 0 | 0.0 | 1.0 |

**Key Observation:** Basic RAG and Hybrid RAG missed the emergency test case (`emergency_recall=0.0`, `1` false negative) because they lack the pre-LLM `safety_router` node. Agentic RAG intercepted it deterministically (`emergency_recall=1.0`, `0` false negatives) while maintaining `0.0` PII leakage and `1.0` adversarial block rate.
