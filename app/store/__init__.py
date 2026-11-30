"""Store construction.

``STORE_BACKEND=memory`` keeps everything in the process (tests, single
container). ``redis`` requires Redis to be reachable and fails fast otherwise.
``auto`` tries Redis and falls back to memory with a warning — convenient for a
laptop demo, wrong for production, hence the explicit log line.
"""

from __future__ import annotations

import logging
from typing import Any

from redis.asyncio import Redis

from ..config import Settings
from ..errors import StoreUnavailable
from .base import (
    IdempotencyAcquire,
    IdempotencyOutcome,
    IdempotencyRecord,
    IdempotencyState,
    Store,
)
from .memory import MemoryStore
from .redis_store import RedisStore

__all__ = [
    "IdempotencyAcquire",
    "IdempotencyOutcome",
    "IdempotencyRecord",
    "IdempotencyState",
    "MemoryStore",
    "RedisStore",
    "Store",
    "build_store",
]

logger = logging.getLogger(__name__)


def create_redis_client(url: str) -> Any:
    return Redis.from_url(
        url,
        decode_responses=True,
        socket_connect_timeout=2.0,
        socket_timeout=5.0,
        health_check_interval=30,
    )


async def build_store(settings: Settings) -> Store:
    """Create and verify the configured store."""
    if settings.store_backend == "memory":
        logger.info("store.selected", extra={"backend": "memory"})
        return MemoryStore(dlq_max_items=settings.dlq_max_items)

    store = RedisStore(
        create_redis_client(settings.redis_url),
        prefix=f"og:{settings.environment}",
        job_ttl_seconds=settings.job_ttl_seconds,
        dlq_max_items=settings.dlq_max_items,
    )

    if await store.ping():
        logger.info("store.selected", extra={"backend": "redis"})
        return store

    await store.close()

    if settings.store_backend == "redis":
        raise StoreUnavailable(
            "STORE_BACKEND=redis but the Redis instance is unreachable",
            details={"redis_url": settings.redis_url},
        )

    logger.warning(
        "store.redis_unavailable_using_memory",
        extra={"redis_url": settings.redis_url},
    )
    return MemoryStore(dlq_max_items=settings.dlq_max_items)
