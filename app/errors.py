"""HTTP-facing error types and a single error envelope.

Two shapes exist in this API and the split is deliberate:

* **request-level problems** (bad payload, duplicate in-flight idempotency key,
  unknown job) raise :class:`AppError` and render as
  ``{"error": {"code", "message", "details", "correlation_id"}}``;
* **job outcomes** (the LLM failed) return the job resource with
  ``status: "failed"``, a ``failure`` block and an ``error`` block, so a client
  that retries with the same ``Idempotency-Key`` gets byte-identical answers.
"""

from __future__ import annotations

from typing import Any

from .context import get_correlation_id


class AppError(Exception):
    """Base class for errors that map onto a documented HTTP response."""

    code: str = "internal_error"
    status_code: int = 500

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}
        self.headers = headers or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "details": self.details,
                "correlation_id": get_correlation_id(),
            }
        }


class ValidationFailed(AppError):
    code = "validation_error"
    status_code = 422


class PayloadTooLarge(AppError):
    code = "payload_too_large"
    status_code = 413


class NotFound(AppError):
    code = "not_found"
    status_code = 404


class RequestInProgress(AppError):
    """The same idempotency key is still being processed."""

    code = "idempotency_in_progress"
    status_code = 409

    def __init__(self, message: str, *, retry_after_seconds: int = 1) -> None:
        super().__init__(
            message,
            details={"retry_after_seconds": retry_after_seconds},
            headers={"Retry-After": str(retry_after_seconds)},
        )


class IdempotencyKeyReuse(AppError):
    """The key was already used, but with a different request body."""

    code = "idempotency_key_reuse"
    status_code = 422


class StoreUnavailable(AppError):
    code = "store_unavailable"
    status_code = 503


class ServiceStarting(AppError):
    code = "service_starting"
    status_code = 503
