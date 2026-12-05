"""Frontend configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class FrontendSettings(BaseSettings):
    """Settings for the Chainlit frontend service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    BACKEND_API_URL: str = "http://127.0.0.1:8000"
    API_TIMEOUT_SECONDS: float = 90.0


@lru_cache
def get_frontend_settings() -> FrontendSettings:
    """Return cached frontend settings."""
    return FrontendSettings()
