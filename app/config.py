"""Application configuration managed via Pydantic Settings."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # OpenAI
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-6-luna"
    OPENAI_EVAL_MODEL: str = "gpt-6.1-terra"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"

    # Qdrant
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_COLLECTION: str = "aarogya_medical"

    # Retrieval & Agentic Loop
    RETRIEVAL_TOP_K: int = 20
    FUSION_TOP_K: int = 10
    RERANK_TOP_K: int = 5
    CONTEXT_TOKEN_BUDGET: int = 2500
    MAX_RETRIEVAL_RETRIES: int = 2
    MAX_LLM_CALLS_PER_REQUEST: int = 8
    MAX_TOKENS_PER_REQUEST: int = 12000

    # Langfuse Cloud
    LANGFUSE_ENABLED: bool = False
    LANGFUSE_CAPTURE_RAW_IO: bool = False
    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"
    PROMPT_VERSION: str = "v1.0.0"

    # App
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"
    MAX_REQUEST_BYTES: int = 16384
    MAX_CONCURRENT_REQUESTS: int = 10


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
