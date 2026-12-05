"""Unit tests for baseline dense RAG, structured LLM output, citations, and fallback."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from app.config import Settings
from app.generation.baseline_rag import BaselineRAGPipeline, map_citations
from app.generation.prompts import SAFE_FALLBACK_MESSAGE, build_context
from app.retrieval.dense_retriever import DenseRetriever
from app.schemas.rag import GroundedAnswerOutput, RetrievedChunk
from app.services.llm_service import LLMService


def _sample_chunk(chunk_id: str = "who_fs_diabetes_0001") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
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
        text="Symptoms of diabetes include feeling very thirsty and frequent urination.",
        score=0.89,
    )


def test_build_context_and_map_citations_filters_hallucinated_ids() -> None:
    chunks = [_sample_chunk("c_1"), _sample_chunk("c_2")]
    ctx = build_context(chunks)
    assert 'chunk_id="c_1"' in ctx
    assert 'publisher="WHO"' in ctx

    citations = map_citations(["c_1", "hallucinated_id", "c_1"], chunks)
    assert len(citations) == 1
    assert citations[0].chunk_id == "c_1"


def test_llm_service_generate_structured_extracts_tokens() -> None:
    settings = Settings(_env_file=None, OPENAI_API_KEY="sk-test")
    parsed_out = GroundedAnswerOutput(
        answer="Increased thirst is a common symptom.",
        cited_chunk_ids=["c_1"],
        evidence_sufficient=True,
    )
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = {
        "parsed": parsed_out,
        "raw": SimpleNamespace(usage_metadata={"total_tokens": 120}),
        "parsing_error": None,
    }
    mock_chat = MagicMock()
    mock_chat.with_structured_output.return_value = mock_structured

    llm = LLMService(settings=settings, chat_model=mock_chat)
    res = llm.generate_structured(
        system_prompt="sys",
        user_prompt="user",
        response_model=GroundedAnswerOutput,
    )
    assert res.parsed.answer == "Increased thirst is a common symptom."
    assert res.total_tokens == 120


def test_dense_retriever_maps_qdrant_hits() -> None:
    settings = Settings(_env_file=None, OPENAI_API_KEY="sk-test", RERANK_TOP_K=3)
    mock_emb = MagicMock()
    mock_emb.embed_query.return_value = [0.1] * 1536

    mock_store = MagicMock()
    mock_store.search_dense.return_value = [
        SimpleNamespace(
            id="uuid-1",
            score=0.91,
            payload={
                "chunk_id": "who_fs_diabetes_0001",
                "document_id": "who_fs_diabetes",
                "title": "WHO Diabetes",
                "section": "Symptoms",
                "source": "WHO",
                "publisher": "WHO",
                "year": "2024",
                "licence": "CC BY-NC-SA 3.0 IGO",
                "language": "en",
                "disease": "diabetes",
                "doc_type": "patient_education",
                "page_number": None,
                "source_url": "https://who.int/diabetes",
                "text": "Common symptoms include thirst.",
            },
        )
    ]

    retriever = DenseRetriever(
        settings=settings,
        embedding_service=mock_emb,
        vector_store=mock_store,
    )
    chunks = retriever.retrieve("diabetes symptoms")
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "who_fs_diabetes_0001"
    assert chunks[0].score == 0.91


def test_baseline_rag_returns_grounded_answer_with_citations() -> None:
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [_sample_chunk("who_fs_diabetes_0001")]

    mock_llm = MagicMock()
    mock_llm.generate_structured.return_value = SimpleNamespace(
        parsed=GroundedAnswerOutput(
            answer="Common symptoms include feeling very thirsty and frequent urination.",
            cited_chunk_ids=["who_fs_diabetes_0001"],
            evidence_sufficient=True,
        ),
        total_tokens=150,
    )

    rag = BaselineRAGPipeline(retriever=mock_retriever, llm_service=mock_llm)
    resp = rag.answer("What are the symptoms of diabetes?")

    assert resp.is_fallback is False
    assert resp.evidence_sufficient is True
    assert resp.tokens_used == 150
    assert len(resp.citations) == 1
    assert resp.citations[0].chunk_id == "who_fs_diabetes_0001"


def test_baseline_rag_returns_safe_fallback_when_insufficient_or_empty() -> None:
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = []
    mock_llm = MagicMock()

    rag = BaselineRAGPipeline(retriever=mock_retriever, llm_service=mock_llm)
    empty_resp = rag.answer("Unrelated query")
    assert empty_resp.is_fallback is True
    assert empty_resp.answer == SAFE_FALLBACK_MESSAGE
    mock_llm.generate_structured.assert_not_called()

    mock_retriever.retrieve.return_value = [_sample_chunk("c_1")]
    mock_llm.generate_structured.return_value = SimpleNamespace(
        parsed=GroundedAnswerOutput(
            answer="Not enough info.",
            cited_chunk_ids=[],
            evidence_sufficient=False,
        ),
        total_tokens=80,
    )
    insufficient_resp = rag.answer("Pancreatic cancer chemo dosing?")
    assert insufficient_resp.is_fallback is True
    assert insufficient_resp.citations == []
    assert insufficient_resp.answer == SAFE_FALLBACK_MESSAGE
