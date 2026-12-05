# Embeddings & Indexing — Aarogya-RAG

## 1. Dual Vector Representation
To combine semantic understanding with exact clinical/acronym matching (e.g., `HbA1c`, `DKA`, `140/90 mmHg`, `NCVBDC`), each chunk is indexed in Qdrant (`aarogya_medical`) with **two named vectors**:
- **Dense Vector (`dense`)**: OpenAI `text-embedding-3-small` (`1536` dimensions) via `OpenAIEmbeddingService` (`app/embeddings/openai_embeddings.py`).
- **Sparse Vector (`sparse`)**: CPU-based BM25 via FastEmbed `Qdrant/bm25` (`SparseEmbeddingService` in `app/embeddings/sparse_embeddings.py`).

## 2. Cost & Hardware Optimization
- **8 GB RAM Compatibility**: Embeddings are generated via OpenAI API + lightweight FastEmbed ONNX BM25 rather than hosting heavy local dense models (e.g., BGE-M3).
- **Idempotent Indexing**: `QdrantVectorStore` (`app/retrieval/vector_store.py`) uses deterministic chunk IDs and `content_sha256` payloads so unchanged documents are never re-embedded unnecessarily.
- **Verified Index State**: Dockerized Qdrant (`./qdrant_data`) holds `833` indexed medical chunks in `aarogya_medical`.
