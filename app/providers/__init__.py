"""Provider layer: a narrow interface plus one adapter per vendor."""

from __future__ import annotations

from .base import (
    LLMProvider,
    LLMRequest,
    LLMResponse,
    MalformedResponseError,
    PermanentProviderError,
    ProviderError,
    ProviderTimeout,
    RateLimitError,
    TransientError,
    UnexpectedProviderError,
)
from .registry import build_provider

__all__ = [
    "LLMProvider",
    "LLMRequest",
    "LLMResponse",
    "MalformedResponseError",
    "PermanentProviderError",
    "ProviderError",
    "ProviderTimeout",
    "RateLimitError",
    "TransientError",
    "UnexpectedProviderError",
    "build_provider",
]
