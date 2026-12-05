"""Unit tests for centralized OpenAI LLM and embedding services (mocked)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from openai import OpenAIError

from app.config import Settings
from app.embeddings.openai_embeddings import EmbeddingServiceError, OpenAIEmbeddingService
from app.services.llm_service import LLMService, LLMServiceError


def test_llm_service_requires_api_key() -> None:
    settings = Settings(_env_file=None, OPENAI_API_KEY="")
    with pytest.raises(LLMServiceError, match="OPENAI_API_KEY"):
        LLMService(settings=settings)


def test_llm_service_generate_text_uses_configured_model() -> None:
    settings = Settings(_env_file=None, OPENAI_API_KEY="sk-test", OPENAI_MODEL="gpt-6-luna")
    mock_client = MagicMock()
    mock_client.responses.create.return_value = SimpleNamespace(output_text="Mocked RAG answer.")

    service = LLMService(settings=settings, client=mock_client)
    result = service.generate_text("Explain RAG.")

    assert result == "Mocked RAG answer."
    mock_client.responses.create.assert_called_once_with(
        model="gpt-6-luna",
        input="Explain RAG.",
        max_output_tokens=500,
        store=False,
    )


def test_llm_service_wraps_openai_error() -> None:
    settings = Settings(_env_file=None, OPENAI_API_KEY="sk-test")
    mock_client = MagicMock()
    mock_client.responses.create.side_effect = OpenAIError("rate limit")

    service = LLMService(settings=settings, client=mock_client)
    with pytest.raises(LLMServiceError, match="OpenAI LLM request failed"):
        service.generate_text("Hello")


def test_embedding_service_batches_and_embeds_query() -> None:
    settings = Settings(
        _env_file=None,
        OPENAI_API_KEY="sk-test",
        OPENAI_EMBEDDING_MODEL="text-embedding-3-small",
    )
    mock_client = MagicMock()
    mock_client.embeddings.create.side_effect = [
        SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1, 0.2]), SimpleNamespace(embedding=[0.3, 0.4])]
        ),
        SimpleNamespace(data=[SimpleNamespace(embedding=[0.5, 0.6])]),
    ]

    service = OpenAIEmbeddingService(settings=settings, client=mock_client)
    vectors = service.embed_texts(["a", "b", "c"], batch_size=2)

    assert vectors == [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
    assert mock_client.embeddings.create.call_count == 2


def test_embedding_service_wraps_openai_error() -> None:
    settings = Settings(_env_file=None, OPENAI_API_KEY="sk-test")
    mock_client = MagicMock()
    mock_client.embeddings.create.side_effect = OpenAIError("timeout")

    service = OpenAIEmbeddingService(settings=settings, client=mock_client)
    with pytest.raises(EmbeddingServiceError, match="OpenAI embedding request failed"):
        service.embed_query("diabetes symptoms")
