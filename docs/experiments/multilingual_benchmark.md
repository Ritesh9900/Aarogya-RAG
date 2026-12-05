# Experiment Report: Multilingual Consistency (EN / HI / Hinglish)

**Scope:** Verified via unit tests (`tests/unit/test_query_processor.py`), safety tests (`tests/safety/test_guardrails.py`), and smoke evaluation (`evaluation/reports/eval_report.json`).

## Findings
- **Local Language Detection (`detect_language_local`)**: Deterministically separates Devanagari Hindi (`\u0900`–`\u097f`), Hinglish (`HINGLISH_MARKERS`), and English with zero LLM cost.
- **Cross-Lingual Normalization**: `QueryProcessor` translates Hindi/Hinglish queries to clinical English before Qdrant retrieval while preserving negations, dosages/units, and medical acronyms (`HbA1c`, `DKA`), then restores the user's preferred response language (`auto`, `en`, `hi`, `hinglish`).
- **Limitation**: Dedicated per-language breakdown metrics require running the full golden dataset via `.github/workflows/full_evaluation.yml`.
