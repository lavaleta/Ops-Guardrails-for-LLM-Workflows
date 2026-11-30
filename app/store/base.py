"""Storage abstraction: idempotency records, job records and the DLQ.

Both backends implement the same contract so the service layer never knows
whether state lives in a process-local dict (tests, single-container demo) or in
Redis (the compose stack).
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

from ..models import JobRecord, utcnow


class IdempotencyState(StrEnum):
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class IdempotencyOutcome(StrEnum):
    STARTED = "started"
    IN_PROGRESS = "in_progress"
    REPLAY = "replay"
    MISMATCH = "mismatch"


@dataclass(slots=True)
class IdempotencyRecord:
    """The state machine stored under an idempotency key."""

    key: str
    fingerprint: str
    state: IdempotencyState = IdempotencyState.IN_PROGRESS
    status_code: int | None = None
    body: dict[str, Any] | None = None
    job_id: str | None = None
    created_at: datetime = field(default_factory=utcnow)
    updated_at: datetime = field(default_factory=utcnow)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "fingerprint": self.fingerprint,
            "state": self.state.value,
            "status_code": self.status_code,
            "body": self.body,
            "job_id": self.job_id,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IdempotencyRecord:
        return cls(
            key=data["key"],
            fingerprint=data.get("fingerprint", ""),
            state=IdempotencyState(data.get("state", IdempotencyState.IN_PROGRESS)),
            status_code=data.get("status_code"),
            body=data.get("body"),
            job_id=data.get("job_id"),
            created_at=_parse_dt(data.get("created_at")),
            updated_at=_parse_dt(data.get("updated_at")),
        )


def _parse_dt(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    return utcnow()


@dataclass(slots=True)
class IdempotencyAcquire:
    outcome: IdempotencyOutcome
    record: IdempotencyRecord


class Store(abc.ABC):
    """Contract for all persistent state."""

    backend: str = "unknown"

    # -- lifecycle ---------------------------------------------------------
    @abc.abstractmethod
    async def ping(self) -> bool: ...

    @abc.abstractmethod
    async def close(self) -> None: ...

    # -- idempotency -------------------------------------------------------
    @abc.abstractmethod
    async def acquire_idempotency(
        self, key: str, fingerprint: str, *, ttl_seconds: int
    ) -> IdempotencyAcquire:
        """Atomically claim (or resume) an idempotency key."""

    @abc.abstractmethod
    async def complete_idempotency(
        self,
        key: str,
        *,
        status_code: int,
        body: dict[str, Any],
        job_id: str,
        ttl_seconds: int,
    ) -> None:
        """Persist the response so a retry returns the same bytes."""

    @abc.abstractmethod
    async def release_idempotency(self, key: str) -> None:
        """Drop an in-flight claim (used when processing aborts unexpectedly)."""

    @abc.abstractmethod
    async def get_idempotency(self, key: str) -> IdempotencyRecord | None: ...

    # -- jobs --------------------------------------------------------------
    @abc.abstractmethod
    async def put_job(self, job: JobRecord) -> None: ...

    @abc.abstractmethod
    async def get_job(self, job_id: str) -> JobRecord | None: ...

    # -- dead-letter queue -------------------------------------------------
    @abc.abstractmethod
    async def add_to_dlq(self, job: JobRecord) -> None: ...

    @abc.abstractmethod
    async def get_dlq_entry(self, job_id: str) -> JobRecord | None: ...

    @abc.abstractmethod
    async def claim_dlq_entry(self, job_id: str) -> JobRecord | None:
        """Atomically remove an entry so two replays cannot race."""

    @abc.abstractmethod
    async def remove_from_dlq(self, job_id: str) -> bool: ...

    @abc.abstractmethod
    async def list_dlq(self, *, limit: int, offset: int) -> list[JobRecord]:
        """Newest failures first."""

    @abc.abstractmethod
    async def dlq_depth(self) -> int: ...
