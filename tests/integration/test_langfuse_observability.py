"""Integration tests for privacy-safe, fail-safe Langfuse Cloud observability."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from app.config import Settings
from app.guardrails.evidence_validator import EvidenceValidationResult
from app.observability.langfuse_client import LangfuseTracer, sanitize_trace_metadata
from app.schemas.rag import GroundedAnswerOutput, RetrievedChunk
from app.workflows.graph import WorkflowDependencies, build_aarogya_graph


def test_sanitize_trace_metadata_strips_raw_io_by_default() -> None:
    raw = {
        "node": "generator",
        "latency_ms": 120.5,
        "sanitized_query": "sensitive user text",
        "final_response": "sensitive answer",
        "tokens_used": 300,
    }
    cleaned = sanitize_trace_metadata(raw, capture_raw_io=False)
    assert "sanitized_query" not in cleaned
    assert "final_response" not in cleaned
    assert cleaned["node"] == "generator"
    assert cleaned["tokens_used"] == 300


def test_tracer_disabled_and_sdk_failure_are_fail_safe() -> None:
    disabled = LangfuseTracer(settings=Settings(_env_file=None, LANGFUSE_ENABLED=False))
    with disabled.trace_workflow(request_id="req-1") as trace:
        assert trace is None

    broken_client = MagicMock()
    broken_client.start_as_current_observation.side_effect = RuntimeError("Langfuse unreachable")
    tracer = LangfuseTracer(
        settings=Settings(
            _env_file=None,
            LANGFUSE_ENABLED=True,
            LANGFUSE_PUBLIC_KEY="pk-test",
            LANGFUSE_SECRET_KEY="sk-test",
        ),
        client=broken_client,
    )
    with tracer.trace_workflow(request_id="req-2") as trace:
        assert trace is None


def test_langgraph_workflow_records_node_spans_and_scores_without_raw_io() -> None:
    mock_root_obs = MagicMock()
    mock_root_cm = MagicMock()
    mock_root_cm.__enter__.return_value = mock_root_obs
    mock_child_span = MagicMock()

    mock_client = MagicMock()
    mock_client.start_as_current_observation.return_value = mock_root_cm
    mock_client.start_observation.return_value = mock_child_span

    settings = Settings(
        _env_file=None,
        OPENAI_API_KEY="sk-test",
        LANGFUSE_ENABLED=True,
        LANGFUSE_CAPTURE_RAW_IO=False,
        LANGFUSE_PUBLIC_KEY="pk-test",
        LANGFUSE_SECRET_KEY="sk-test",
        PROMPT_VERSION="v1.0.0",
    )
    tracer = LangfuseTracer(settings=settings, client=mock_client)

    mock_llm = MagicMock()
    mock_llm.generate_structured.return_value = SimpleNamespace(
        parsed=GroundedAnswerOutput(
            answer="Common symptoms include thirst.",
            cited_chunk_ids=["who_1"],
            evidence_sufficient=True,
        ),
        total_tokens=150,
    )
    mock_qp = MagicMock()
    mock_qp.process.return_value = SimpleNamespace(
        original_query="q",
        original_language="en",
        normalized_query="diabetes symptoms",
        response_language="en",
        intent="symptom_inquiry",
        used_llm=False,
        tokens_used=0,
    )
    chunk = RetrievedChunk(
        chunk_id="who_1",
        document_id="who",
        title="WHO Diabetes",
        section="Symptoms",
        source="WHO",
        publisher="WHO",
        year="2024",
        licence="CC BY-NC-SA 3.0 IGO",
        language="en",
        disease="diabetes",
        doc_type="patient_education",
        page_number=None,
        source_url="https://who.int",
        text="Symptoms include thirst.",
        score=0.9,
    )
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [chunk]
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = ([chunk], 25)
    mock_ev = MagicMock()
    mock_ev.validate.return_value = EvidenceValidationResult(
        evidence_sufficient=True,
        reason="Supported",
        tokens_used=30,
    )

    graph = build_aarogya_graph(
        WorkflowDependencies(
            settings=settings,
            llm_service=mock_llm,
            query_processor=mock_qp,
            hybrid_retriever=mock_retriever,
            reranker=mock_reranker,
            evidence_validator=mock_ev,
            tracer=tracer,
        )
    )

    with tracer.trace_workflow(request_id="req-trace-1"):
        result = graph.invoke(
            {"request_id": "req-trace-1", "sanitized_query": "What are diabetes symptoms?"}
        )

    assert result["is_verified"] is True
    assert mock_client.start_observation.call_count >= 8
    span_names = [call.kwargs["name"] for call in mock_client.start_observation.call_args_list]
    assert "input_guard" in span_names
    assert "retriever" in span_names
    assert "verifier" in span_names
    for call in mock_client.start_observation.call_args_list:
        meta = call.kwargs["metadata"]
        assert "sanitized_query" not in meta
        assert "final_response" not in meta
        assert meta["prompt_version"] == "v1.0.0"

    tracer.log_eval_score(trace_id="req-trace-1", name="faithfulness", value=0.95)
    mock_client.create_score.assert_called_once_with(
        trace_id="req-trace-1",
        name="faithfulness",
        value=0.95,
        comment="",
    )
