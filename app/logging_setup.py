"""Structured logging.

One JSON object per line, with the request correlation ID and job ID injected
from :mod:`app.context`. That is the difference between "the LLM failed
somewhere" and "job_8f3a failed on attempt 3 with rate_limit at 02:14:07".
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from .context import get_correlation_id, get_job_id

# Keys that logging.LogRecord always carries; anything else is a structured
# field passed via ``logger.info(..., extra={...})``.
_RESERVED: frozenset[str] = frozenset(
    logging.LogRecord("", logging.INFO, "", 0, "", (), None).__dict__
) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """Render log records as single-line JSON objects."""

    def __init__(self, *, service: str, environment: str) -> None:
        super().__init__()
        self.service = service
        self.environment = environment

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, tz=UTC).isoformat(
            timespec="milliseconds"
        )
        payload: dict[str, Any] = {
            "ts": timestamp,
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
            "service": self.service,
            "env": self.environment,
            "correlation_id": get_correlation_id(),
            "job_id": get_job_id(),
        }

        for key, value in record.__dict__.items():
            if key in _RESERVED or key in payload or key.startswith("_"):
                continue
            payload[key] = value

        if record.exc_info:
            payload["error"] = {
                "type": record.exc_info[0].__name__ if record.exc_info[0] else None,
                "message": str(record.exc_info[1]),
                "stack": self.formatException(record.exc_info),
            }

        return json.dumps(payload, default=str, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    """Human-readable formatter for local development (``LOG_JSON=false``)."""

    def format(self, record: logging.LogRecord) -> str:
        record.correlation_id = get_correlation_id()  # type: ignore[attr-defined]
        record.job_id = get_job_id()  # type: ignore[attr-defined]
        return super().format(record)


_CONFIGURED: set[tuple[str, bool, str]] = set()


def configure_logging(
    *,
    level: str,
    json_output: bool,
    service: str,
    environment: str,
) -> None:
    """Install the service log handler on the root logger (idempotent)."""
    signature = (level.upper(), json_output, service)
    if signature in _CONFIGURED:
        return
    _CONFIGURED.add(signature)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        JsonFormatter(service=service, environment=environment)
        if json_output
        else TextFormatter(
            "%(asctime)s %(levelname)-7s %(name)s "
            "[cid=%(correlation_id)s job=%(job_id)s] %(message)s"
        )
    )
    handler._ops_guardrails = True  # type: ignore[attr-defined]

    root = logging.getLogger()
    for existing in list(root.handlers):
        if getattr(existing, "_ops_guardrails", False):
            root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(level.upper())

    # Third-party request loggers duplicate our own access log line, verbosely.
    for noisy in ("httpx", "httpcore", "urllib3", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
