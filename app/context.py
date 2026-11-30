"""Request-scoped context values.

Correlation and job IDs live in :mod:`contextvars` so that every log line
emitted while handling a request can be tied back to a single trace, without
threading identifiers through every function signature.
"""

from __future__ import annotations

from contextvars import ContextVar, Token

_CORRELATION_ID: ContextVar[str] = ContextVar("correlation_id", default="-")
_JOB_ID: ContextVar[str] = ContextVar("job_id", default="-")


def get_correlation_id() -> str:
    """Return the correlation ID of the current request, or ``-`` outside one."""
    return _CORRELATION_ID.get()


def set_correlation_id(value: str) -> Token[str]:
    return _CORRELATION_ID.set(value)


def reset_correlation_id(token: Token[str]) -> None:
    _CORRELATION_ID.reset(token)


def get_job_id() -> str:
    """Return the job currently being executed, or ``-`` outside a job."""
    return _JOB_ID.get()


def set_job_id(value: str) -> Token[str]:
    return _JOB_ID.set(value)


def reset_job_id(token: Token[str]) -> None:
    _JOB_ID.reset(token)
