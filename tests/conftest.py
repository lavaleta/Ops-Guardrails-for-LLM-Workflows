"""Shared fixtures: settings, fake provider, stores, service and an ASGI client.

Tests deliberately build the real application (``create_app``) rather than
poking at route functions, so middleware, exception handlers and the lifespan are
exercised the same way they are in production.
"""

from __future__ import annotations

import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import pytest
from app.config import Settings
from app.main import create_app
from app.providers.fake import FakeProvider
from app.service import JobService
from app.stats import StatsCollector
from app.store import MemoryStore, RedisStore, Store, create_redis_client
from fastapi import FastAPI

SAMPLE_TEXT = (
    "Acme Corp reported revenue of $4.2 million in Q1, up 18% year over year. "
    "Contact jane.doe@acme.com or visit https://acme.example/report for details. "
    "The filing was published on 2024-03-14 and covers three business units. "
    "Management expects the trend to continue through the summer."
)


def make_settings(**overrides: Any) -> Settings:
    """Deterministic, fast settings: no backoff sleeps, no JSON log noise."""
    defaults: dict[str, Any] = {
        "environment": "test",
        "log_level": "WARNING",
        "log_json": False,
        "llm_provider": "fake",
        "store_backend": "memory",
        "max_attempts": 3,
        "backoff_base_seconds": 0.0,
        "backoff_max_seconds": 0.0,
        "backoff_jitter": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def make_service(
    *,
    store: Store | None = None,
    provider: FakeProvider | None = None,
    stats: StatsCollector | None = None,
    **overrides: Any,
) -> JobService:
    return JobService(
        settings=make_settings(**overrides),
        store=store or MemoryStore(),
        provider=provider or FakeProvider(),
        stats=stats or StatsCollector(),
    )


@asynccontextmanager
async def make_client(
    **overrides: Any,
) -> AsyncIterator[tuple[httpx.AsyncClient, FastAPI]]:
    """Run the real app (including lifespan) behind an in-process transport."""
    app = create_app(make_settings(**overrides))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            yield client, app


@pytest.fixture
async def app() -> AsyncIterator[FastAPI]:
    """The real application with its lifespan running."""
    application = create_app(make_settings())
    async with application.router.lifespan_context(application):
        yield application


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as http_client:
        yield http_client


@pytest.fixture
def provider() -> FakeProvider:
    return FakeProvider()


# ---------------------------------------------------------------------------
# Redis (optional): the contract suite runs against both backends when a server
# is reachable, and skips the Redis half otherwise.
# ---------------------------------------------------------------------------
REDIS_URL = "redis://localhost:6379/0"


def _port_is_open(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


async def make_redis_store() -> RedisStore | None:
    """A Redis store under a throwaway key prefix, or ``None`` if unreachable."""
    parts = urlsplit(REDIS_URL)
    if not _port_is_open(parts.hostname or "localhost", parts.port or 6379):
        return None

    store = RedisStore(
        create_redis_client(REDIS_URL),
        prefix=f"og:test:{uuid4().hex}",
        job_ttl_seconds=3_600,
        dlq_max_items=50,
    )
    if not await store.ping():
        await store.close()
        return None
    return store


@pytest.fixture(params=["memory", "redis"])
async def store(request: pytest.FixtureRequest) -> AsyncIterator[Store]:
    if request.param == "memory":
        yield MemoryStore()
        return

    redis_store = await make_redis_store()
    if redis_store is None:
        pytest.skip("Redis is not reachable on localhost:6379")
    try:
        yield redis_store
    finally:
        await redis_store.close()
