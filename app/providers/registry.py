"""Provider selection from settings."""

from __future__ import annotations

from ..config import Settings
from .anthropic import AnthropicProvider
from .base import LLMProvider
from .fake import FakeProvider
from .openai import OpenAIProvider


def build_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured provider.

    A missing API key does not prevent startup: the service comes up and reports
    ``not ready`` on ``/readyz`` instead of crash-looping a container.
    """
    if settings.llm_provider == "anthropic":
        return AnthropicProvider(
            model=settings.default_model,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
        )
    if settings.llm_provider == "openai":
        return OpenAIProvider(
            model=settings.default_model,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
        )
    return FakeProvider(
        model=settings.default_model,
        latency_ms=settings.fake_llm_latency_ms,
    )
