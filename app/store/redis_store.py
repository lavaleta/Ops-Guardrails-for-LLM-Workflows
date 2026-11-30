"""Redis-backed store: the multi-replica default.

Layout (``prefix`` is ``og:<environment>``)::

    og:local:idem:<key>   string  JSON IdempotencyRecord, TTL = IDEMPOTENCY_TTL_SECONDS
    og:local:job:<id>     string  JSON JobRecord, TTL = JOB_TTL_SECONDS
    og:local:dlq:<id>     string  JSON JobRecord of a failed job (no TTL)
    og:local:dlq:index    zset    job_id -> first_failed_at (replay ordering)

``SET NX`` makes the idempotency claim atomic across replicas, which is the
whole point of putting this state in Redis.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC
from typing import Any

from redis.exceptions import RedisError

from .. import metrics
from ..errors import StoreUnavailable
from ..models import JobRecord, utcnow
from .base import (
    IdempotencyAcquire,
    IdempotencyOutcome,
    IdempotencyRecord,
    IdempotencyState,
    Store,
)


class RedisStore(Store):
    backend = "redis"

    def __init__(
        self,
        client: Any,
        *,
        prefix: str = "og:local",
        job_ttl_seconds: int = 604_800,
        dlq_max_items: int = 10_000,
    ) -> None:
        self._client = client
        self._prefix = prefix
        self._job_ttl = job_ttl_seconds
        self._dlq_max_items = max(dlq_max_items, 1)
        self._index = self._key("dlq:index")

    # -- helpers -----------------------------------------------------------
    def _key(self, *parts: str) -> str:
        return ":".join((self._prefix, *parts))

    @asynccontextmanager
    async def _guard(self) -> AsyncIterator[None]:
        try:
            yield
        except RedisError as exc:
            raise StoreUnavailable(f"redis operation failed: {exc}") from exc

    async def ping(self) -> bool:
        try:
            return bool(await self._client.ping())
        except RedisError:
            return False

    async def close(self) -> None:
        # Shutting down: a failed ACLOSE must not mask the original error.
        with contextlib.suppress(RedisError):
            await self._client.aclose()

    # -- idempotency -------------------------------------------------------
    async def acquire_idempotency(
        self, key: str, fingerprint: str, *, ttl_seconds: int
    ) -> IdempotencyAcquire:
        redis_key = self._key("idem", key)
        for _ in range(2):
            candidate = IdempotencyRecord(key=key, fingerprint=fingerprint)
            async with self._guard():
                created = await self._client.set(
                    redis_key,
                    json.dumps(candidate.to_dict()),
                    nx=True,
                    ex=ttl_seconds,
                )
                if created:
                    return IdempotencyAcquire(IdempotencyOutcome.STARTED, candidate)

                raw = await self._client.get(redis_key)

            if raw is None:
                # The record expired between SET NX and GET: retry the claim.
                continue

            existing = IdempotencyRecord.from_dict(json.loads(raw))
            if existing.fingerprint != fingerprint:
                return IdempotencyAcquire(IdempotencyOutcome.MISMATCH, existing)
            if existing.state is IdempotencyState.IN_PROGRESS:
                return IdempotencyAcquire(IdempotencyOutcome.IN_PROGRESS, existing)
            return IdempotencyAcquire(IdempotencyOutcome.REPLAY, existing)

        raise StoreUnavailable("idempotency claim kept racing with record expiry")

    async def complete_idempotency(
        self,
        key: str,
        *,
        status_code: int,
        body: dict[str, Any],
        job_id: str,
        ttl_seconds: int,
    ) -> None:
        redis_key = self._key("idem", key)
        async with self._guard():
            raw = await self._client.get(redis_key)
            fingerprint = ""
            if raw is not None:
                fingerprint = json.loads(raw).get("fingerprint", "")
            record = IdempotencyRecord(
                key=key,
                fingerprint=fingerprint,
                state=(
                    IdempotencyState.COMPLETED
                    if 200 <= status_code < 300
                    else IdempotencyState.FAILED
                ),
                status_code=status_code,
                body=body,
                job_id=job_id,
            )
            await self._client.set(
                redis_key, json.dumps(record.to_dict()), ex=ttl_seconds
            )

    async def release_idempotency(self, key: str) -> None:
        redis_key = self._key("idem", key)
        async with self._guard():
            raw = await self._client.get(redis_key)
            if raw is None:
                return
            if json.loads(raw).get("state") == IdempotencyState.IN_PROGRESS:
                await self._client.delete(redis_key)

    async def get_idempotency(self, key: str) -> IdempotencyRecord | None:
        async with self._guard():
            raw = await self._client.get(self._key("idem", key))
        return IdempotencyRecord.from_dict(json.loads(raw)) if raw else None

    # -- jobs --------------------------------------------------------------
    async def put_job(self, job: JobRecord) -> None:
        async with self._guard():
            await self._client.set(
                self._key("job", job.job_id),
                job.model_dump_json(),
                ex=self._job_ttl,
            )

    async def get_job(self, job_id: str) -> JobRecord | None:
        async with self._guard():
            raw = await self._client.get(self._key("job", job_id))
        return JobRecord.model_validate_json(raw) if raw else None

    # -- dead-letter queue -------------------------------------------------
    async def add_to_dlq(self, job: JobRecord) -> None:
        failed_at = job.first_failed_at or utcnow()
        if failed_at.tzinfo is None:
            failed_at = failed_at.replace(tzinfo=UTC)
        async with self._guard():
            await self._client.set(self._key("dlq", job.job_id), job.model_dump_json())
            await self._client.zadd(self._index, {job.job_id: failed_at.timestamp()})

            overflow = await self._client.zcard(self._index) - self._dlq_max_items
            if overflow > 0:
                evicted = await self._client.zpopmin(self._index, count=overflow)
                evicted_ids = [member for member, _score in evicted]
                if evicted_ids:
                    await self._client.delete(
                        *[self._key("dlq", job_id) for job_id in evicted_ids]
                    )
                    metrics.DLQ_DROPPED.inc(len(evicted_ids))

    async def get_dlq_entry(self, job_id: str) -> JobRecord | None:
        async with self._guard():
            if await self._client.zscore(self._index, job_id) is None:
                return None
            raw = await self._client.get(self._key("dlq", job_id))
        return JobRecord.model_validate_json(raw) if raw else None

    async def claim_dlq_entry(self, job_id: str) -> JobRecord | None:
        async with self._guard():
            if not await self._client.zrem(self._index, job_id):
                return None
            raw = await self._client.get(self._key("dlq", job_id))
        return JobRecord.model_validate_json(raw) if raw else None

    async def remove_from_dlq(self, job_id: str) -> bool:
        async with self._guard():
            removed = await self._client.zrem(self._index, job_id)
            await self._client.delete(self._key("dlq", job_id))
        return bool(removed)

    async def list_dlq(self, *, limit: int, offset: int) -> list[JobRecord]:
        async with self._guard():
            job_ids = await self._client.zrevrange(
                self._index, offset, offset + limit - 1
            )
            if not job_ids:
                return []
            raws = await self._client.mget(
                [self._key("dlq", job_id) for job_id in job_ids]
            )
            stale = [
                job_id for job_id, raw in zip(job_ids, raws, strict=True) if raw is None
            ]
            if stale:
                await self._client.zrem(self._index, *stale)

        return [JobRecord.model_validate_json(raw) for raw in raws if raw]

    async def dlq_depth(self) -> int:
        async with self._guard():
            return int(await self._client.zcard(self._index))
