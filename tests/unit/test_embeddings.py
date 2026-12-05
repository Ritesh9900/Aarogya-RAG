"""Unit tests for dense/sparse embedding services and cost estimation."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from app.config import Settings
from app.embeddings.openai_embeddings import OpenAIEmbeddingService
from app.embeddings.sparse_embeddings import SparseEmbeddingService
from app.ingestion.metadata import ProcessedChunk
from app.retrieval.vector_store import chunk_point_id
from scripts.index_documents import estimate_embedding_cost_usd


def test_dense_embedding_tracks_tokens_and_dimensions() -> None:
    settings = Settings(_env_file=None, OPENAI_API_KEY="sk-test")
    mock_client = MagicMock()
    mock_client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=[0.01] * 1536)],
        usage=SimpleNamespace(total_tokens=42),
    )

    service = OpenAIEmbeddingService(settings=settings, client=mock_client)
    result = service.embed_texts_with_usage(["Diabetes symptoms include thirst."])

    assert len(result.vectors) == 1
    assert len(result.vectors[0]) == 1536
    assert result.total_tokens == 42


def test_sparse_embedding_service_formats_indices_and_values() -> None:
    mock_model = MagicMock()
    mock_model.embed.return_value = [
        SimpleNamespace(indices=[10, 42], values=[1.5, 0.8]),
    ]
    mock_model.query_embed.return_value = iter(
        [SimpleNamespace(indices=[10], values=[1.2])]
    )

    sparse = SparseEmbeddingService(model=mock_model)
    docs = sparse.embed_documents(["diabetes symptoms"])
    query = sparse.embed_query("diabetes")

    assert docs[0].indices == [10, 42]
    assert docs[0].values == [1.5, 0.8]
    assert query.indices == [10]
    assert query.values == [1.2]


def test_deterministic_chunk_point_id_and_cost_estimate() -> None:
    assert chunk_point_id("abc123") == chunk_point_id("abc123")
    assert chunk_point_id("abc123") != chunk_point_id("xyz789")

    chunk = ProcessedChunk(
        chunk_id="c1",
        document_id="doc1",
        title="Diabetes",
        section="Symptoms",
        source="WHO",
        publisher="WHO",
        year="2024",
        licence="CC BY-NC-SA 3.0 IGO",
        language="en",
        disease="diabetes",
        doc_type="patient_education",
        page_number=None,
        source_url="https://who.int/diabetes",
        token_count=500,
        content_sha256="hash1",
        text="Symptoms include thirst.",
    )
    tokens, cost = estimate_embedding_cost_usd([chunk, chunk])
    assert tokens == 1000
    assert cost == 0.00002
