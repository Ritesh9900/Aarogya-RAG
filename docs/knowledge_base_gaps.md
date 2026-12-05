# Knowledge Base Coverage & Known Gaps

## Disease Coverage (v1.0)
- **Type 2 Diabetes Mellitus**
- **Hypertension**
- **Dengue**
- **Tuberculosis (TB)**

## Known Language Gaps
- **Hindi (`hi`) Dengue & TB Documents:** No suitable official, Unicode-clean Hindi PDFs were found for Dengue or TB during initial source curation.
  - **Mitigation:** The online RAG pipeline normalizes incoming Hindi and Hinglish queries into English prior to dense (`text-embedding-3-small`) + sparse (`BM25`) retrieval, allowing the English WHO/ICMR/MoHFW corpus to serve Hindi and Hinglish queries while generating grounded responses in the user's preferred language.
- **Hindi (`hi`) Diabetes & Hypertension FAQs:** Sourced from DGHS (`dghs.mohfw.gov.in/faq-hindi.php`).
  - **Font-encoding caveat:** PyMuPDF extraction on `dghs_faq_diabetes_hi.pdf` and `dghs_faq_hypertension_hi.pdf` outputs Devanagari characters, but legacy PDF font mapping causes `ि` matra/glyph substitutions (e.g., `दकसी` instead of `किसी`, `लस्थलतयों` instead of `स्थितियों`). Keep the English DGHS FAQs (`dghs_faq_diabetes_en`, `dghs_faq_hypertension_en`) as primary retrieval sources for now, and treat Hindi PDF text as requiring cleanup/OCR before indexing.

## Licensing & Redistribution Notes
- **WHO Fact Sheets:** `CC BY-NC-SA 3.0 IGO` (non-commercial reuse with attribution).
- **ICMR Standard Treatment Workflows (STWs):** All rights reserved; raw PDFs are excluded from Git via `.gitignore` (`data/raw/`), and only `data/metadata/sources.csv` + `scripts/download_documents.py` are committed. Permission from ICMR is required before any public redistribution.
