# Data Collection — Aarogya-RAG

## 1. Curated Source Registry
All source documents are governed exclusively by `data/metadata/sources.csv` (23 curated official documents). Raw downloaded files under `data/raw/` are **never committed** to Git.

| Publisher | Diseases Covered | Languages | Document Types |
|---|---|---|---|
| **WHO** | Diabetes, Hypertension, Dengue, Tuberculosis, Asthma, Anaemia | `en` | `patient_education` (Fact Sheets) |
| **ICMR (STW)** | Endocrinology, Type 2 Diabetes, DKA, Hypertension, Paediatric Dengue, TB, Asthma, Haemolytic Anaemia | `en` | `clinical_guideline` |
| **MoHFW / NCVBDC / CTD / DGHS** | Dengue (`2023`), TB-Diabetes (`2017`), Differentiated TB (`2025`), DR-TB (`2025`), NP-NCD (`2023–2030`), Diabetes & Hypertension FAQs (`en`, `hi`) | `en`, `hi` | `clinical_guideline`, `patient_education` |

## 2. Provenance & Integrity Tracking
Every row in `data/metadata/sources.csv` records:
- `doc_id`, `title`, `publisher`, `url`
- `disease`, `language`, `doc_type`, `published_year`
- `downloaded_on`, `sha256`, `license`

## 3. Download Script
Run `uv run python scripts/download_documents.py` to fetch curated PDFs and HTML fact sheets into `data/raw/` and verify SHA-256 checksums against `sources.csv`.
