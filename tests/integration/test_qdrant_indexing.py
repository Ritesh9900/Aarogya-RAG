"""Integration tests for idempotent Qdrant indexing, metadata, and hybrid search."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from qdrant_client import QdrantClient, models

from app.config import Settings
from app.embeddings.openai_embeddings import OpenAIEmbeddingService
from app.embeddings.sparse_embeddings import SparseEmbeddingService, SparseVectorData
from app.ingestion.metadata import ProcessedChunk
from app.retrieval.vector_store import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME, QdrantVectorStore
from scripts.index_documents import index_chunks


def _sample_chunks() -> list[ProcessedChunk]:
    return [
        ProcessedChunk(
            chunk_id="who_fs_diabetes_0001",
            document_id="who_fs_diabetes",
            title="WHO Fact Sheet - Diabetes",
            section="Symptoms",
            source="WHO",
            publisher="WHO",
            year="2024",
            licence="CC BY-NC-SA 3.0 IGO",
            language="en",
            disease="diabetes",
            doc_type="patient_education",
            page_number=None,
            source_url="https://www.who.int/news-room/fact-sheets/detail/diabetes",
            token_count=45,
            content_sha256="sha_diabetes_1",
            text="Symptoms of diabetes include feeling very thirsty and needing to urinate often.",
        ),
        ProcessedChunk(
            chunk_id="icmr_stw_hypertension_0001",
            document_id="icmr_stw_hypertension",
            title="ICMR STW Hypertension",
            section="Diagnosis",
            source="ICMR",
            publisher="ICMR",
            year="2024",
            licence="All rights reserved",
            language="en",
            disease="hypertension",
            doc_type="clinical_guideline",
            page_number=1,
            source_url="https://www.icmr.gov.in/hypertension.pdf",
            token_count=40,
            content_sha256="sha_htn_1",
            text="Hypertension is diagnosed when systolic BP is 140 mmHg or higher.",
        ),
    ]


def test_qdrant_idempotent_indexing_metadata_and_retrieval() -> None:
    settings = Settings(_env_file=None, OPENAI_API_KEY="sk-test", QDRANT_COLLECTION="test_med")
    qdrant = QdrantClient(":memory:")
    store = QdrantVectorStore(settings=settings, client=qdrant)

    vec_diabetes = [1.0] + [0.0] * 1535
    vec_htn = [0.0, 1.0] + [0.0] * 1534

    mock_openai = MagicMock()
    mock_openai.embeddings.create.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(embedding=vec_diabetes),
            SimpleNamespace(embedding=vec_htn),
        ],
        usage=SimpleNamespace(total_tokens=85),
    )
    dense_service = OpenAIEmbeddingService(settings=settings, client=mock_openai)

    mock_sparse = MagicMock(spec=SparseEmbeddingService)
    mock_sparse.embed_documents.return_value = [
        SparseVectorData(indices=[1, 2], values=[2.0, 1.0]),
        SparseVectorData(indices=[3, 4], values=[2.0, 1.0]),
    ]

    chunks = _sample_chunks()

    # First run indexes both chunks
    first_run = index_chunks(
        chunks,
        store=store,
        dense_service=dense_service,
        sparse_service=mock_sparse,
        auto_confirm=True,
    )
    assert first_run == {"total": 2, "skipped": 0, "indexed": 2, "tokens_used": 85}
    assert store.count_points() == 2

    # Verify collection config (named dense 1536 Cosine + bm25 IDF)
    info = qdrant.get_collection("test_med")
    assert info.config.params.vectors[DENSE_VECTOR_NAME].size == 1536
    assert info.config.params.vectors[DENSE_VECTOR_NAME].distance == models.Distance.COSINE
    assert info.config.params.sparse_vectors[SPARSE_VECTOR_NAME].modifier == models.Modifier.IDF

    # Second run skips all unchanged chunks and makes zero OpenAI calls
    second_run = index_chunks(
        chunks,
        store=store,
        dense_service=dense_service,
        sparse_service=mock_sparse,
        auto_confirm=True,
    )
    assert second_run == {"total": 2, "skipped": 2, "indexed": 0, "tokens_used": 0}
    assert mock_openai.embeddings.create.call_count == 1
    assert store.count_points() == 2

    # Dense retrieval preserves metadata
    dense_hits = store.search_dense(vec_diabetes, limit=1)
    assert len(dense_hits) == 1
    assert dense_hits[0].payload["document_id"] == "who_fs_diabetes"
    assert dense_hits[0].payload["publisher"] == "WHO"
    assert dense_hits[0].payload["doc_type"] == "patient_education"

    # Sparse retrieval returns matching keyword document
    sparse_hits = store.search_sparse(SparseVectorData(indices=[3], values=[1.5]), limit=1)
    assert len(sparse_hits) == 1
    assert sparse_hits[0].payload["document_id"] == "icmr_stw_hypertension"
