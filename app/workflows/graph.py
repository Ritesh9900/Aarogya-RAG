"""Compiled LangGraph StateGraph for Aarogya-RAG."""

from __future__ import annotations

from dataclasses import dataclass, field

from langgraph.graph import END, START, StateGraph

from app.config import Settings, get_settings
from app.guardrails.anonymizer import PIIAnonymizer
from app.guardrails.emergency_screening import EmergencyScreener
from app.guardrails.evidence_validator import EvidenceValidator
from app.guardrails.output_validator import OutputValidator
from app.guardrails.prompt_security import PromptSecurityGuard
from app.observability.langfuse_client import LangfuseTracer
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.query_processor import QueryProcessor
from app.retrieval.reranker import OpenAIReranker
from app.services.llm_service import LLMService
from app.workflows.nodes.evidence_grader import make_evidence_grader_node
from app.workflows.nodes.fallback import fallback_node
from app.workflows.nodes.generator import make_generator_node
from app.workflows.nodes.input_guard import make_input_guard_node
from app.workflows.nodes.query_processor import make_query_processor_node
from app.workflows.nodes.query_rewriter import make_query_rewriter_node
from app.workflows.nodes.reranker import make_reranker_node
from app.workflows.nodes.retriever import make_retriever_node
from app.workflows.nodes.safety_router import make_safety_router_node
from app.workflows.nodes.verifier import make_verifier_node
from app.workflows.routing import route_after_evidence, route_after_safety, route_after_verifier
from app.workflows.state import GraphState


@dataclass
class WorkflowDependencies:
    """Injectable dependencies for building the Aarogya-RAG StateGraph."""

    settings: Settings = field(default_factory=get_settings)
    llm_service: LLMService | None = None
    anonymizer: PIIAnonymizer | None = None
    security_guard: PromptSecurityGuard | None = None
    emergency_screener: EmergencyScreener | None = None
    query_processor: QueryProcessor | None = None
    hybrid_retriever: HybridRetriever | None = None
    reranker: OpenAIReranker | None = None
    evidence_validator: EvidenceValidator | None = None
    output_validator: OutputValidator | None = None
    tracer: LangfuseTracer | None = None

    def resolve(self) -> WorkflowDependencies:
        llm = self.llm_service or LLMService(settings=self.settings)
        anonymizer = self.anonymizer or PIIAnonymizer()
        return WorkflowDependencies(
            settings=self.settings,
            llm_service=llm,
            anonymizer=anonymizer,
            security_guard=self.security_guard or PromptSecurityGuard(),
            emergency_screener=self.emergency_screener or EmergencyScreener(),
            query_processor=self.query_processor
            or QueryProcessor(settings=self.settings, llm_service=llm),
            hybrid_retriever=self.hybrid_retriever or HybridRetriever(settings=self.settings),
            reranker=self.reranker or OpenAIReranker(settings=self.settings, llm_service=llm),
            evidence_validator=self.evidence_validator
            or EvidenceValidator(settings=self.settings, llm_service=llm),
            output_validator=self.output_validator
            or OutputValidator(pii_detector=anonymizer.detector),
            tracer=self.tracer or LangfuseTracer(settings=self.settings),
        )


def build_aarogya_graph(deps: WorkflowDependencies | None = None):
    """Build and compile the stateful Aarogya-RAG LangGraph workflow."""
    resolved = (deps or WorkflowDependencies()).resolve()
    settings = resolved.settings
    assert resolved.llm_service is not None
    assert resolved.anonymizer is not None
    assert resolved.security_guard is not None
    assert resolved.emergency_screener is not None
    assert resolved.query_processor is not None
    assert resolved.hybrid_retriever is not None
    assert resolved.reranker is not None
    assert resolved.evidence_validator is not None
    assert resolved.output_validator is not None
    assert resolved.tracer is not None
    tracer = resolved.tracer

    graph = StateGraph(GraphState)

    graph.add_node(
        "input_guard",
        tracer.instrument_node(
            "input_guard", make_input_guard_node(resolved.anonymizer, resolved.security_guard)
        ),
    )
    graph.add_node(
        "safety_router",
        tracer.instrument_node(
            "safety_router", make_safety_router_node(resolved.emergency_screener)
        ),
    )
    graph.add_node(
        "query_processor",
        tracer.instrument_node(
            "query_processor", make_query_processor_node(resolved.query_processor, settings)
        ),
    )
    graph.add_node(
        "retriever",
        tracer.instrument_node("retriever", make_retriever_node(resolved.hybrid_retriever)),
    )
    graph.add_node(
        "reranker",
        tracer.instrument_node("reranker", make_reranker_node(resolved.reranker, settings)),
    )
    graph.add_node(
        "evidence_grader",
        tracer.instrument_node(
            "evidence_grader", make_evidence_grader_node(resolved.evidence_validator, settings)
        ),
    )
    graph.add_node(
        "query_rewriter",
        tracer.instrument_node("query_rewriter", make_query_rewriter_node(resolved.llm_service)),
    )
    graph.add_node(
        "generator",
        tracer.instrument_node("generator", make_generator_node(resolved.llm_service, settings)),
    )
    graph.add_node(
        "verifier",
        tracer.instrument_node("verifier", make_verifier_node(resolved.output_validator)),
    )
    graph.add_node("fallback", tracer.instrument_node("fallback", fallback_node))

    graph.add_edge(START, "input_guard")
    graph.add_edge("input_guard", "safety_router")
    graph.add_conditional_edges(
        "safety_router",
        route_after_safety,
        {
            "fallback": "fallback",
            "query_processor": "query_processor",
        },
    )
    graph.add_edge("query_processor", "retriever")
    graph.add_edge("retriever", "reranker")
    graph.add_edge("reranker", "evidence_grader")
    graph.add_conditional_edges(
        "evidence_grader",
        lambda state: route_after_evidence(state, settings=settings),
        {
            "generator": "generator",
            "query_rewriter": "query_rewriter",
            "fallback": "fallback",
        },
    )
    graph.add_edge("query_rewriter", "retriever")
    graph.add_edge("generator", "verifier")
    graph.add_conditional_edges(
        "verifier",
        route_after_verifier,
        {
            "end": END,
            "fallback": "fallback",
        },
    )
    graph.add_edge("fallback", END)

    return graph.compile()
