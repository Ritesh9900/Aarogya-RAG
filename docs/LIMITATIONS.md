# Project Limitations — Aarogya-RAG

## 1. Clinical & Safety Limitations
- **Educational Prototype Only**: Not a medical device, diagnostic system, clinical triage engine, or prescribing tool.
- **Rule-Based Emergency Screening**: `EmergencyScreener` covers 6 high-risk categories in English, Hindi, and Hinglish; unusual phrasing or symptoms outside configured rules may not trigger the emergency shortcut.
- **Corpus Scope**: Grounded strictly in the 23 curated WHO, ICMR, and MoHFW documents in `data/metadata/sources.csv` covering diabetes, hypertension, dengue, tuberculosis, asthma, and anaemia.

## 2. Technical & Hardware Limitations
- **8 GB RAM / 2 GB GPU Target**: Uses `BlankSpacyNlpEngine` instead of 500 MB spaCy NER/transformer models, trading named-entity recall on rare person/location names for low memory footprint (~735 MiB total across 3 Docker containers).
- **Smoke-Only Benchmark**: Measured comparison in `eval_report.json` covers `6` smoke queries; full golden-dataset evaluation (`full_evaluation.yml`) requires manual trigger with live OpenAI quota.
- **Latency Overhead**: Agentic RAG P50 latency (`12.65 s` in smoke eval) is higher than Basic RAG (`4.36 s`) due to query normalization, LLM reranking, and evidence grading passes.
