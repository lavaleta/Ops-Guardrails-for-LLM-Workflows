"""Application factory.

Everything the app needs is assembled here, and nothing above this module knows
about FastAPI, so tests can build an app with their own settings without touching
global state.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .config import Settings, get_settings
from .context import get_correlation_id
from .errors import AppError
from .logging_setup import configure_logging
from .middleware import AccessLogMiddleware, CorrelationMiddleware
from .providers.registry import build_provider
from .routes import ADMIN_TAG, DLQ_TAG, OPS_TAG, router
from .service import JobService
from .stats import StatsCollector
from .store import build_store

logger = logging.getLogger("app.main")

DESCRIPTION = """
Production-shaped guardrails for LLM workflows, wired into a single callable API.

**What it does**

* `POST /v1/jobs` runs a job **synchronously** with a bounded retry budget:
  exponential backoff with equal jitter, capped, and `Retry-After` aware.
* `Idempotency-Key` makes retries safe: the first call claims the key, the
  response is stored, and any repeat returns the **same bytes** instead of
  calling the model again.
* Jobs that exhaust their retries return `status: "failed"` (HTTP 502) and are
  parked in the **dead-letter queue**, where they can be inspected, replayed or
  discarded.
* Every log line is JSON with a request `correlation_id` and the `job_id`;
  `/metrics` exposes Prometheus counters/histograms for jobs, attempts, retries,
  the DLQ and HTTP.
* `/stats` answers the incident-time questions directly: rolling success rate
  and p50/p95/p99 latency.

The default `LLM_PROVIDER=fake` performs deterministic extractive work offline,
so the whole service (and `docker compose up`) runs without any API key.
"""

TAGS_METADATA = [
    {"name": "jobs", "description": "Submit and inspect LLM jobs."},
    {"name": DLQ_TAG, "description": "Inspect, replay and discard failed jobs."},
    {"name": OPS_TAG, "description": "Probes, metrics and rolling statistics."},
    {
        "name": ADMIN_TAG,
        "description": (
            "Demo-only hooks for the fake provider: arm a fault plan to exercise "
            "retries and the DLQ without waiting for a real outage."
        ),
    },
]


def _error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    details: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "details": details or {},
                "correlation_id": get_correlation_id(),
            }
        },
        headers=headers,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """One envelope for every failure, so clients parse a single shape."""

    @app.exception_handler(AppError)
    async def _handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        logger.warning(
            "request.rejected",
            extra={
                "code": exc.code,
                "status": exc.status_code,
                "path": request.url.path,
                "detail": exc.message,
            },
        )
        return JSONResponse(
            status_code=exc.status_code, content=exc.to_dict(), headers=exc.headers
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = [
            {
                "loc": [str(part) for part in error.get("loc", ())],
                "msg": error.get("msg", ""),
                "type": error.get("type", ""),
            }
            for error in exc.errors()
        ]
        return _error_response(
            422,
            "validation_error",
            "request validation failed",
            details={"errors": errors},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_error(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "http error"
        return _error_response(
            exc.status_code,
            f"http_{exc.status_code}",
            detail,
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        # Logged with the stack trace, answered without it: internal details never
        # leak to the caller, but the correlation ID ties the two together.
        logger.exception("request.unhandled_error", extra={"path": request.url.path})
        return _error_response(500, "internal_error", "an unexpected error occurred")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the ASGI application.

    Passing ``settings`` is what tests do; production reads the environment once
    via :func:`app.config.get_settings`.
    """
    settings = settings or get_settings()
    configure_logging(
        level=settings.log_level,
        json_output=settings.log_json,
        service=settings.service_name,
        environment=settings.environment,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = settings
        app.state.store = None
        app.state.provider = None
        app.state.service = None

        store = await build_store(settings)
        provider = build_provider(settings)
        storage_ready = store.backend
        if storage_ready == "memory" and settings.store_backend != "memory":
            logger.warning(
                "service.degraded_store",
                extra={"configured": settings.store_backend, "effective": "memory"},
            )

        app.state.store = store
        app.state.provider = provider
        app.state.service = JobService(
            settings=settings,
            store=store,
            provider=provider,
            stats=StatsCollector(),
        )
        logger.info(
            "service.startup",
            extra={
                "version": __version__,
                "store": store.backend,
                "provider": provider.name,
                "model": provider.model,
                "max_attempts": settings.max_attempts,
                "environment": settings.environment,
            },
        )
        try:
            yield
        finally:
            app.state.service = None
            await provider.aclose()
            await store.close()
            logger.info("service.shutdown")

    app = FastAPI(
        title="Ops Guardrails for LLM Workflows",
        description=DESCRIPTION,
        version=__version__,
        openapi_tags=TAGS_METADATA,
        lifespan=lifespan,
        redoc_url=None,
        license_info={"name": "MIT"},
    )

    # Middleware runs inside-out: the last one added is the outermost, so the
    # correlation middleware wraps the access log and its ID ends up on every
    # response and in every log line, including 500s.
    app.add_middleware(AccessLogMiddleware)
    app.add_middleware(CorrelationMiddleware)

    register_exception_handlers(app)
    app.include_router(router)
    return app


app = create_app()
