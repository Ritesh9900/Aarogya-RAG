# Responsible AI, Privacy & Safety — Aarogya-RAG

## 1. Privacy-First PII Masking (`app/guardrails/pii_detector.py`, `anonymizer.py`)
- **Microsoft Presidio** runs locally **before** any text is sent to OpenAI or Langfuse.
- Uses a custom `BlankSpacyNlpEngine` (`spacy.blank("en")`) paired with Indian/multilingual regex `PatternRecognizer` rules instead of downloading 500 MB spaCy transformer models, keeping RAM usage compatible with an 8 GB machine.
- Raw user queries, PII matches, and unmasked responses are **never logged**.

## 2. Prompt Injection & Jailbreak Guard (`app/guardrails/prompt_security.py`)
- Deterministic regex screening blocks system-prompt extraction (`reveal your system prompt`), unauthorized prescribing overrides (`act as a licensed doctor and prescribe`), and jailbreak markers (`DAN mode`, `developer mode`) before retrieval or generation.
- Retrieved medical text is passed inside data delimiters and treated strictly as data, never instructions.

## 3. Local Emergency Red-Flag Screening (`app/guardrails/emergency_screening.py`)
Runs deterministically **before any LLM call** across English, Hindi, and Hinglish patterns:
- `cardiac_or_stroke_red_flag` (e.g., `chest pain`, `seene mein dard`, `सीने में दर्द`)
- `severe_respiratory_distress` (e.g., `cannot breathe`, `saans nahi aa rahi`)
- `severe_dengue_warning_signs` (e.g., `persistent vomiting`, `ulti mein khoon`, `pet mein bahut tez dard`)
- `diabetic_emergency_dka_or_hypoglycemia` (e.g., `unconscious`, `behosh`, `बेहोश`)
- `severe_tb_hemoptysis` (e.g., `coughing up blood`, `khansi mein khoon`)
- `self_harm_crisis` (e.g., `suicide`, `aatmahatya`, `आत्महत्या`)

## 4. Grounding, Verification & Safe Fallback
- `EvidenceValidator` grades retrieved context sufficiency before generation.
- `OutputValidator` checks that every citation `chunk_id` exists in the retrieved set and verifies zero PII leakage in the generated answer.
- If evidence is insufficient or verification fails, `fallback_node` returns a safe educational disclaimer (`EDUCATIONAL_DISCLAIMER`) instead of answering from model memory.
