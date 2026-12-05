# Multilingual Processing — Aarogya-RAG

## 1. Supported Languages
- **English (`en`)**
- **Hindi (`hi`)**: Devanagari script (`\u0900`–`\u097f`)
- **Hinglish (`hinglish`)**: Romanized Hindi or code-mixed Hindi-English (e.g., `"Asthma ke triggers kya hain?"`)

## 2. Two-Tier Query Processing (`app/retrieval/query_processor.py`)
1. **Local Deterministic Detection (Zero LLM Cost)**:
   - `detect_language_local(text)` checks Unicode Devanagari range for `hi`, then matches tokens against `HINGLISH_MARKERS` (e.g., `kya`, `hai`, `kaise`, `lakshan`, `dawai`, `bukhar`, `dard`, `ilaj`) for `hinglish`, defaulting to `en`.
   - `detect_intent_local(text)` classifies simple English queries without an LLM call.
2. **LLM Clinical English Normalization**:
   - When translation/normalization or casual spelling correction is needed (e.g., Hindi/Hinglish -> clinical English), `QueryProcessor` invokes `LLMService` with `QUERY_NORMALIZATION_SYSTEM_PROMPT` to produce a structured `QueryNormalizationOutput`.
   - Preserves clinical terms (`HbA1c`, `BP`, `DKA`), numbers/units (`140/90 mmHg`), and negations (`nahi` -> `not` / `without`), while setting `response_language` back to the user's original or requested language (`auto`, `en`, `hi`, `hinglish`).
