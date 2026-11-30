"""Runtime configuration.

Every knob is env-driven so the same image can run locally, in CI and in a
container orchestrator without code changes. See ``.env.example``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["fake", "anthropic", "openai"]
StoreBackend = Literal["auto", "memory", "redis"]


class Settings(BaseSettings):
    """Service settings, read from the environment and an optional ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- service -----------------------------------------------------------
    service_name: str = "ops-guardrails-llm"
    environment: str = "local"
    log_level: str = "INFO"
    log_json: bool = True

    # --- LLM provider ------------------------------------------------------
    llm_provider: ProviderName = "fake"
    llm_model: str | None = None
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_max_output_tokens: int = Field(default=512, ge=16, le=8192)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    # --- retry policy ------------------------------------------------------
    max_attempts: int = Field(default=4, ge=1, le=10)
    backoff_base_seconds: float = Field(default=0.5, ge=0.0)
    backoff_max_seconds: float = Field(default=8.0, ge=0.0)
    backoff_jitter: bool = True

    # --- state -------------------------------------------------------------
    store_backend: StoreBackend = "memory"
    redis_url: str = "redis://localhost:6379/0"
    idempotency_ttl_seconds: int = Field(default=86_400, ge=60)
    job_ttl_seconds: int = Field(default=604_800, ge=60)
    dlq_max_items: int = Field(default=10_000, ge=1)

    # --- request limits ----------------------------------------------------
    max_input_chars: int = Field(default=20_000, ge=100)

    # --- demo / fault injection -------------------------------------------
    fake_llm_latency_ms: int = Field(default=0, ge=0)
    enable_fault_injection: bool = True

    @field_validator("log_level")
    @classmethod
    def _uppercase_level(cls, value: str) -> str:
        level = value.upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"unsupported log level: {value}")
        return level

    @property
    def default_model(self) -> str:
        """Model name used when ``LLM_MODEL`` is not set explicitly."""
        if self.llm_model:
            return self.llm_model
        return {
            "fake": "fake-extractive-v1",
            "anthropic": "claude-sonnet-4-5",
            "openai": "gpt-4o-mini",
        }[self.llm_provider]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton (cleared between tests when needed)."""
    return Settings()
