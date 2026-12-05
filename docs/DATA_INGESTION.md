# Data Ingestion & Chunking — Aarogya-RAG

## 1. Ingestion Pipeline (`app/ingestion/`)
The ingestion pipeline transforms raw WHO/ICMR/MoHFW PDFs and HTML pages into normalized, metadata-enriched chunks:
1. **Loaders (`app/ingestion/loaders.py`)**:
   - PDFs parsed via **PyMuPDF** (`fitz`) preserving page numbers.
   - HTML pages parsed via **BeautifulSoup** stripping boilerplate navigation/scripts.
2. **Cleaner (`app/ingestion/cleaner.py`)**:
   - Repairs hyphenated line wraps, normalizes whitespace, and strips repetitive headers/footers and page numbers.
3. **Chunker (`app/ingestion/chunker.py`)**:
   - Token-bounded splitting via `RecursiveCharacterTextSplitter.from_tiktoken_encoder` (`cl100k_base`, `chunk_size=500`, `chunk_overlap=75`).
   - Separators prioritize semantic boundaries: `["\n\n", ". ", "? ", "! ", "; ", "\n", ", ", " ", ""]`.
4. **Metadata Enrichment (`app/ingestion/metadata.py`)**:
   - Every chunk retains `source`, `publisher`, `year`, `licence`, `language`, `disease`, `doc_type`, `page_number`, `source_url`, and `content_sha256`.
5. **Quality Telemetry (`app/ingestion/quality.py`)**:
   - Tracks `file_success_rate`, `page_coverage_rate`, and `avg_latency` per ingestion run.
