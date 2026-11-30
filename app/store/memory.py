"""Process-local store: used by tests and by single-container demos.

Semantics match :class:`app.store.redis_store.RedisStore`; only durability
differs. Job records are kept for the lifetime of the process.
"""

from __future__ import annotations

import asyncio
import time
from copy import deepcopy
from datetime import UTC
from typing import Any

from .. import metrics
from ..models import JobRecord, utcnow
from .base import (
    IdempotencyAcquire,
    IdempotencyOutcome,
    IdempotencyRecord,
    IdempotencyState,
    Store,
)


class MemoryStore(Store):
    backend = "memory"

    def __init__(self, *, dlq_max_items: int = 10_000) -> None:
        self._dlq_max_items = max(dlq_max_items, 1)
        self._lock = asyncio.Lock()
        self._idempotency: dict[str, tuple[IdempotencyRecord, float]] = {}
        self._jobs: dict[str, JobRecord] = {}
        # job_id -> first_failed_at epoch seconds
        self._dlq: dict[str, float] = {}
        self.dropped = 0

    # -- lifecycle ---------------------------------------------------------
    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        return None

    # -- idempotency -------------------------------------------------------
    async def acquire_idempotency(
        self, key: str, fingerprint: str, *, ttl_seconds: int
    ) -> IdempotencyAcquire:
        async with self._lock:
            now = time.monotonic()
            stored = self._idempotency.get(key)
            if stored is not None and stored[1] <= now:
                del self._idempotency[key]
                stored = None

            if stored is None:
                record = IdempotencyRecord(key=key, fingerprint=fingerprint)
                self._idempotency[key] = (record, now + ttl_seconds)
                return IdempotencyAcquire(IdempotencyOutcome.STARTED, record)

            record = stored[0]
            if record.fingerprint != fingerprint:
                return IdempotencyAcquire(IdempotencyOutcome.MISMATCH, record)
            if record.state is IdempotencyState.IN_PROGRESS:
                return IdempotencyAcquire(IdempotencyOutcome.IN_PROGRESS, record)
            return IdempotencyAcquire(IdempotencyOutcome.REPLAY, record)

    async def complete_idempotency(
        self,
        key: str,
        *,
        status_code: int,
        body: dict[str, Any],
        job_id: str,
        ttl_seconds: int,
    ) -> None:
        async with self._lock:
            existing = self._idempotency.get(key)
            fingerprint = existing[0].fingerprint if existing else ""
            record = IdempotencyRecord(
                key=key,
                fingerprint=fingerprint,
                state=(
                    IdempotencyState.COMPLETED
                    if 200 <= status_code < 300
                    else IdempotencyState.FAILED
                ),
                status_code=status_code,
                body=deepcopy(body),
                job_id=job_id,
            )
            self._idempotency[key] = (record, time.monotonic() + ttl_seconds)

    async def release_idempotency(self, key: str) -> None:
        async with self._lock:
            stored = self._idempotency.get(key)
            if stored is not None and stored[0].state is IdempotencyState.IN_PROGRESS:
                del self._idempotency[key]

    async def get_idempotency(self, key: str) -> IdempotencyRecord | None:
        async with self._lock:
            stored = self._idempotency.get(key)
            if stored is None:
                return None
            if stored[1] <= time.monotonic():
                del self._idempotency[key]
                return None
            return stored[0]

    # -- jobs --------------------------------------------------------------
    async def put_job(self, job: JobRecord) -> None:
        async with self._lock:
            self._jobs[job.job_id] = deepcopy(job)

    async def get_job(self, job_id: str) -> JobRecord | None:
        async with self._lock:
            job = self._jobs.get(job_id)
            return deepcopy(job) if job is not None else None

    # -- dead-letter queue -------------------------------------------------
    async def add_to_dlq(self, job: JobRecord) -> None:
        async with self._lock:
            failed_at = job.first_failed_at or utcnow()
            if failed_at.tzinfo is None:
                failed_at = failed_at.replace(tzinfo=UTC)
            self._dlq[job.job_id] = failed_at.timestamp()
            self._jobs[job.job_id] = deepcopy(job)

            while len(self._dlq) > self._dlq_max_items:
                oldest = min(self._dlq.items(), key=lambda item: item[1])[0]
                del self._dlq[oldest]
                self._jobs.pop(oldest, None)
                self.dropped += 1
                metrics.DLQ_DROPPED.inc()

    async def get_dlq_entry(self, job_id: str) -> JobRecord | None:
        async with self._lock:
            if job_id not in self._dlq:
                return None
            job = self._jobs.get(job_id)
            return deepcopy(job) if job is not None else None

    async def claim_dlq_entry(self, job_id: str) -> JobRecord | None:
        async with self._lock:
            if self._dlq.pop(job_id, None) is None:
                return None
            job = self._jobs.get(job_id)
            return deepcopy(job) if job is not None else None

    async def remove_from_dlq(self, job_id: str) -> bool:
        async with self._lock:
            if self._dlq.pop(job_id, None) is None:
                return False
            self._jobs.pop(job_id, None)
            return True

    async def list_dlq(self, *, limit: int, offset: int) -> list[JobRecord]:
        async with self._lock:
            ordered = sorted(self._dlq.items(), key=lambda item: item[1], reverse=True)
            window = ordered[offset : offset + limit]
            jobs: list[JobRecord] = []
            for job_id, _ in window:
                job = self._jobs.get(job_id)
                if job is not None:
                    jobs.append(deepcopy(job))
            return jobs

    async def dlq_depth(self) -> int:
        async with self._lock:
            return len(self._dlq)
