"""Pure ASGI middleware: correlation IDs, access logs and HTTP metrics.

Kept as raw ASGI rather than ``BaseHTTPMiddleware`` so the response headers are
set on the way out without buffering the body (byte-identical idempotent replays
depend on that) and so exceptions are still visible to the access log.
"""

from __future__ import annotations

import logging
import time
from uuid import uuid4

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import metrics
from .context import reset_correlation_id, set_correlation_id

logger = logging.getLogger("app.http")

CORRELATION_HEADER = "X-Request-ID"
MAX_CORRELATION_ID_LENGTH = 128

# Liveness/readiness/metrics probes would otherwise dominate the access log.
_QUIET_PATHS = frozenset(
    {
        "/metrics",
        "/healthz",
        "/readyz",
        "/openapi.json",
        "/docs",
        "/docs/oauth2-redirect",
        "/redoc",
    }
)


def _inbound_correlation_id(scope: Scope) -> str | None:
    for name, value in scope.get("headers") or []:
        if name == b"x-request-id":
            candidate = value.decode("latin-1").strip()
            if candidate and len(candidate) <= MAX_CORRELATION_ID_LENGTH:
                return candidate
    return None


class CorrelationMiddleware:
    """Accept an inbound ``X-Request-ID`` (or mint one) and echo it back."""

    def __init__(self, app: ASGIApp, *, header: str = CORRELATION_HEADER) -> None:
        self.app = app
        self.header = header

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        correlation_id = _inbound_correlation_id(scope) or uuid4().hex
        # ``scope["state"]`` is the dict behind ``request.state``; keeping the
        # value there means handlers and the error envelope can see it too.
        scope["state"] = {
            **(scope.get("state") or {}),
            "correlation_id": correlation_id,
        }

        async def send_with_header(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)[self.header] = correlation_id
            await send(message)

        token = set_correlation_id(correlation_id)
        try:
            await self.app(scope, receive, send_with_header)
        finally:
            reset_correlation_id(token)


class AccessLogMiddleware:
    """One structured log line and one metric sample per HTTP request."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = time.perf_counter()
        status_code = 500  # assume failure until the app says otherwise

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            self._record(scope, status_code, time.perf_counter() - started, log=False)
            raise
        else:
            self._record(scope, status_code, time.perf_counter() - started)

    def _record(
        self, scope: Scope, status_code: int, duration: float, *, log: bool = True
    ) -> None:
        method = scope.get("method", "GET")
        path = scope.get("path", "")
        route = scope.get("route")
        # Route templates (``/v1/jobs/{job_id}``) keep metric cardinality bounded.
        template = getattr(route, "path", None) or path

        metrics.HTTP_REQUESTS.labels(method, template, str(status_code)).inc()
        metrics.HTTP_DURATION.labels(method, template).observe(duration)

        if not log or path in _QUIET_PATHS:
            return

        extra = {
            "method": method,
            "path": path,
            "route": template,
            "status": status_code,
            "duration_ms": round(duration * 1000, 2),
        }
        if status_code >= 500:
            logger.error("http.request", extra=extra)
        elif status_code >= 400:
            logger.warning("http.request", extra=extra)
        else:
            logger.info("http.request", extra=extra)
