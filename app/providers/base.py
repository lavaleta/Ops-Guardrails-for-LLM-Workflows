"""Provider-agnostic error taxonomy, request/response types and the interface.

The retry layer, the DLQ and the metrics all key off these error types rather
than off HTTP status codes, so adding a provider never means touching the retry
policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..models import FailureKind, TaskName


class ProviderError(Exception):
    """Base class for anything the provider layer raises."""

    kind: FailureKind = "transient"
    retryable: bool = True

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.retry_after = retry_after
        self.status_code = status_code


class RateLimitError(ProviderError):
    """429 / quota exhausted. Always retryable, honours Retry-After."""

    kind: FailureKind = "rate_limit"
    retryable = True


class TransientError(ProviderError):
    """5xx, connection reset, overloaded provider. Retryable."""

    kind: FailureKind = "transient"
    retryable = True


class ProviderTimeout(ProviderError):
    """The request may or may not have been processed upstream. Retryable."""

    kind: FailureKind = "timeout"
    retryable = True


class MalformedResponseError(ProviderError):
    """The model answered, but not with a valid document.

    Retryable on purpose: one garbage completion is usually a bad sample, not a
    permanently broken request. After the attempts are spent it lands in the DLQ
    with a reason that says exactly that.
    """

    kind: FailureKind = "malformed_response"
    retryable = True


class PermanentProviderError(ProviderError):
    """400/401/404/context-length: retrying will not help."""

    kind: FailureKind = "permanent"
    retryable = False


class UnexpectedProviderError(ProviderError):
    """An unclassified failure (a bug, usually). Fails fast but keeps context."""

    kind: FailureKind = "transient"
    retryable = False


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """Normalised call: one job in, one completion out."""

    task: TaskName
    text: str
    instructions: str | None = None
    max_output_tokens: int = 512
    temperature: float = 0.0


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Raw provider answer plus usage telemetry."""

    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


@runtime_checkable
class LLMProvider(Protocol):
    """What the service needs from an LLM vendor."""

    name: str
    model: str

    async def complete(self, request: LLMRequest, *, job_id: str) -> LLMResponse:
        """Return a completion or raise a :class:`ProviderError` subclass."""

    async def aclose(self) -> None:
        """Release network resources."""

    def ready(self) -> tuple[bool, str]:
        """Return ``(is_ready, detail)`` for the readiness probe."""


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
]
