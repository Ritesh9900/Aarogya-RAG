"""Retriever node: Qdrant hybrid search (OpenAI dense + BM25 + RRF)."""

from __future__ import annotations

from app.embeddings.openai_embeddings import EmbeddingServiceError
from app.retrieval.hybrid_retriever import HybridRetriever
from app.workflows.state import GraphState


def make_retriever_node(retriever: HybridRetriever):
    """Create the retriever node."""

    def retriever_node(state: GraphState) -> dict:
        query = state.get("normalized_query") or state.get("sanitized_query", "")
        try:
            docs = retriever.retrieve(query)
            return {"retrieved_documents": docs}
        except (EmbeddingServiceError, Exception) as exc:  # noqa: BLE001
            return {"retrieved_documents": [], "error": f"Retrieval failed: {exc}"}

    return retriever_node
