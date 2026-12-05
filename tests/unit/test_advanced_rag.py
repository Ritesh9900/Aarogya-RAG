"""Unit tests for hybrid retrieval, RRF, metadata filtering, reranking, and token budget."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from app.embeddings.sparse_embeddings import SparseVectorData
from app.generation.advanced_rag import AdvancedRAGPipeline
from app.generation.prompts import build_context_within_budget
from app.retrieval.hybrid_retriever import (
    HybridRetriever,
    build_metadata_filter,
    deduplicate_chunks,
    reciprocal_rank_fusion,
)
from app.retrieval.reranker import OpenAIReranker
from app.schemas.rag import GroundedAnswerOutput, RerankOutput, RetrievedChunk


def _chunk(cid: str, sha: str = "", text: str = "Medical evidence text.") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        document_id="doc",
        title="WHO Guide",
        section="Symptoms",
        source="WHO",
        publisher="WHO",
        year="2024",
        licence="CC BY-NC-SA 3.0 IGO",
        language="en",
        disease="diabetes",
        doc_type="patient_education",
        page_number=1,
        source_url="https://who.int",
        content_sha256=sha or f"sha_{cid}",
        text=text,
        score=0.5,
    )


def test_build_metadata_filter() -> None:
    assert build_metadata_filter() is None
    flt = build_metadata_filter(disease="diabetes", doc_type="patient_education")
    assert flt is not None
    assert len(flt.must) == 2


def test_deduplicate_and_reciprocal_rank_fusion() -> None:
    c1, c2, c3 = _chunk("c1", "s1"), _chunk("c2", "s2"), _chunk("c3", "s3")
    deduped = deduplicate_chunks([c1, _chunk("c1_dup", "s1"), c2])
    assert [c.chunk_id for c in deduped] == ["c1", "c2"]

    fused = reciprocal_rank_fusion([[c1, c2], [c2, c3]], k=60, top_n=2)
    # c2 appears in both lists so it should rank first
    assert fused[0].chunk_id == "c2"
    assert len(fused) == 2


def test_reranker_rejects_hallucinated_ids_and_fills_top_k() -> None:
    c1, c2, c3 = _chunk("c1"), _chunk("c2"), _chunk("c3")
    mock_llm = MagicMock()
    mock_llm.generate_structured.return_value = SimpleNamespace(
        parsed=RerankOutput(ranked_chunk_ids=["c3", "invented_id", "c3"]),
        total_tokens=95,
    )

    reranker = OpenAIReranker(llm_service=mock_llm)
    ranked, tokens = reranker.rerank("diabetes symptoms", [c1, c2, c3], top_k=2)

    assert tokens == 95
    assert [c.chunk_id for c in ranked] == ["c3", "c1"]


def test_build_context_within_budget_enforces_token_cap() -> None:
    long_text = " ".join(["Blood glucose monitoring is essential."] * 30)
    chunks = [_chunk(f"c{i}", text=long_text) for i in range(5)]
    _ctx, kept = build_context_within_budget(chunks, max_tokens=200)
    assert len(kept) == 1


def test_hybrid_retriever_calls_qdrant_prefetch_and_dedups() -> None:
    mock_emb = MagicMock()
    mock_emb.embed_query.return_value = [0.1] * 1536
    mock_sparse = MagicMock()
    mock_sparse.embed_query.return_value = SparseVectorData(indices=[1], values=[1.0])

    hit_payload = {
        "chunk_id": "who_1",
        "document_id": "who",
        "title": "WHO",
        "section": "Symptoms",
        "source": "WHO",
        "publisher": "WHO",
        "year": "2024",
        "licence": "CC BY-NC-SA 3.0 IGO",
        "language": "en",
        "disease": "diabetes",
        "doc_type": "patient_education",
        "page_number": None,
        "source_url": "https://who.int",
        "content_sha256": "same_hash",
        "text": "Thirst and frequent urination.",
    }
    mock_client = MagicMock()
    mock_client.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(id="1", score=0.9, payload=hit_payload),
            SimpleNamespace(id="2", score=0.8, payload=hit_payload),
        ]
    )
    mock_store = SimpleNamespace(collection_name="aarogya_medical", client=mock_client)

    retriever = HybridRetriever(
        embedding_service=mock_emb,
        sparse_service=mock_sparse,
        vector_store=mock_store,
    )
    results = retriever.retrieve("diabetes symptoms")
    assert len(results) == 1
    assert results[0].chunk_id == "who_1"


def test_advanced_rag_pipeline_combines_rerank_and_generation_tokens() -> None:
    c1, c2 = _chunk("c1"), _chunk("c2")
    mock_hybrid = MagicMock()
    mock_hybrid.retrieve.return_value = [c1, c2]

    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = ([c2], 60)

    mock_llm = MagicMock()
    mock_llm.generate_structured.return_value = SimpleNamespace(
        parsed=GroundedAnswerOutput(
            answer="Thirst is a symptom [c2].",
            cited_chunk_ids=["c2"],
            evidence_sufficient=True,
        ),
        total_tokens=140,
    )

    rag = AdvancedRAGPipeline(
        hybrid_retriever=mock_hybrid,
        reranker=mock_reranker,
        llm_service=mock_llm,
    )
    resp = rag.answer("Diabetes symptoms?", disease="diabetes", enable_rerank=True)
    assert resp.is_fallback is False
    assert resp.tokens_used == 200
    assert resp.citations[0].chunk_id == "c2"
