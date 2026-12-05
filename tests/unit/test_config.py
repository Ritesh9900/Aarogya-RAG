"""Smoke tests for application configuration."""

from app.config import Settings, get_settings


def test_default_settings_values() -> None:
    settings = Settings(_env_file=None)
    assert settings.OPENAI_MODEL == "gpt-6-luna"
    assert settings.OPENAI_EVAL_MODEL == "gpt-6.1-terra"
    assert settings.OPENAI_EMBEDDING_MODEL == "text-embedding-3-small"
    assert settings.QDRANT_COLLECTION == "aarogya_medical"
    assert settings.RETRIEVAL_TOP_K == 20
    assert settings.RERANK_TOP_K == 5
    assert settings.MAX_RETRIEVAL_RETRIES == 2


def test_settings_env_override(monkeypatch) -> None:
    monkeypatch.setenv("QDRANT_COLLECTION", "test_collection")
    monkeypatch.setenv("MAX_RETRIEVAL_RETRIES", "1")
    settings = Settings(_env_file=None)
    assert settings.QDRANT_COLLECTION == "test_collection"
    assert settings.MAX_RETRIEVAL_RETRIES == 1


def test_get_settings_is_cached() -> None:
    get_settings.cache_clear()
    first = get_settings()
    second = get_settings()
    assert first is second
