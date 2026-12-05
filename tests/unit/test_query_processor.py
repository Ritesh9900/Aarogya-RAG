"""Unit tests for multilingual query detection, normalization, and language-matched RAG."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from app.generation.advanced_rag import AdvancedRAGPipeline
from app.retrieval.query_processor import QueryProcessor, detect_language_local
from app.schemas.rag import (
    GroundedAnswerOutput,
    QueryNormalizationOutput,
    RetrievedChunk,
)
from scripts.benchmark_multilingual import overlap_at_k


def test_detect_language_local_for_en_hi_hinglish_and_mixed() -> None:
    assert detect_language_local("What are the symptoms of diabetes?") == "en"
    assert detect_language_local("मधुमेह के लक्षण क्या हैं?") == "hi"
    assert detect_language_local("Diabetes ke common symptoms kya hain?") == "hinglish"
    assert detect_language_local("BP 180/110 mmHg hai aur bukhar nahi hai") == "hinglish"


def test_query_processor_skips_llm_for_english() -> None:
    mock_llm = MagicMock()
    processor = QueryProcessor(llm_service=mock_llm)

    res = processor.process("What are the symptoms of type 2 diabetes?")
    assert res.original_language == "en"
    assert res.response_language == "en"
    assert res.normalized_query == "What are the symptoms of type 2 diabetes?"
    assert res.intent == "symptom_inquiry"
    assert res.used_llm is False
    assert res.tokens_used == 0
    mock_llm.generate_structured.assert_not_called()


def test_query_processor_normalizes_hindi_and_hinglish_preserving_negation_and_units() -> None:
    mock_llm = MagicMock()
    mock_llm.generate_structured.side_effect = [
        SimpleNamespace(
            parsed=QueryNormalizationOutput(
                original_language="hi",
                normalized_query="What are the symptoms of diabetes?",
                response_language="hi",
                intent="symptom_inquiry",
            ),
            total_tokens=55,
        ),
        SimpleNamespace(
            parsed=QueryNormalizationOutput(
                original_language="hinglish",
                normalized_query="Blood pressure 180/110 mmHg without fever management",
                response_language="hinglish",
                intent="management_guidance",
            ),
            total_tokens=62,
        ),
    ]
    processor = QueryProcessor(llm_service=mock_llm)

    hi_res = processor.process("मधुमेह के लक्षण क्या हैं?")
    assert hi_res.original_language == "hi"
    assert hi_res.response_language == "hi"
    assert hi_res.normalized_query == "What are the symptoms of diabetes?"
    assert hi_res.used_llm is True
    assert hi_res.tokens_used == 55

    hinglish_res = processor.process("BP 180/110 mmHg hai aur bukhar nahi hai, kya kare?")
    assert hinglish_res.original_language == "hinglish"
    assert "180/110 mmHg" in hinglish_res.normalized_query
    assert "without fever" in hinglish_res.normalized_query


def test_advanced_rag_uses_normalized_query_and_responds_in_hinglish() -> None:
    chunk = RetrievedChunk(
        chunk_id="who_fs_diabetes_0007",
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
        source_url="https://who.int/diabetes",
        text="Symptoms include feeling very thirsty and blurred vision.",
        score=0.9,
    )
    mock_qp = MagicMock()
    mock_qp.process.return_value = SimpleNamespace(
        original_query="Diabetes ke symptoms kya hain?",
        original_language="hinglish",
        normalized_query="What are the symptoms of diabetes?",
        response_language="hinglish",
        intent="symptom_inquiry",
        used_llm=True,
        tokens_used=40,
    )
    mock_hybrid = MagicMock()
    mock_hybrid.retrieve.return_value = [chunk]

    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = ([chunk], 50)

    mock_llm = MagicMock()
    mock_llm.generate_structured.return_value = SimpleNamespace(
        parsed=GroundedAnswerOutput(
            answer="Diabetes ke common symptoms mein zyada pyaas lagna aur blurred vision shamil hain.",
            cited_chunk_ids=["who_fs_diabetes_0007"],
            evidence_sufficient=True,
        ),
        total_tokens=110,
    )

    rag = AdvancedRAGPipeline(
        query_processor=mock_qp,
        hybrid_retriever=mock_hybrid,
        reranker=mock_reranker,
        llm_service=mock_llm,
    )
    resp = rag.answer("Diabetes ke symptoms kya hain?")

    mock_hybrid.retrieve.assert_called_once()
    assert mock_hybrid.retrieve.call_args.args[0] == "What are the symptoms of diabetes?"
    assert resp.response_language == "hinglish"
    assert resp.normalized_query == "What are the symptoms of diabetes?"
    assert resp.tokens_used == 200
    assert resp.citations[0].chunk_id == "who_fs_diabetes_0007"


def test_overlap_at_k_helper() -> None:
    assert overlap_at_k(["a", "b", "c"], ["b", "c", "d"]) == round(2 / 3, 4)
    assert overlap_at_k([], ["a"]) == 0.0
