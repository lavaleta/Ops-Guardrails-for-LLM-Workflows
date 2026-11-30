"""The storage contract: every backend must behave identically.

Both ``MemoryStore`` and ``RedisStore`` are exercised through the ``store``
fixture (forced to a throwaway Redis key prefix when a server is reachable), so
a divergence in idempotency or DLQ semantics fails here rather than in
production.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from app.models import JobFailure, JobRecord, JobRequest, utcnow
from app.store import IdempotencyOutcome, IdempotencyState, Store

from conftest import SAMPLE_TEXT

FINGERPRINT = "a" * 64


def make_record(job_id: str, *, failed_at: datetime | None = None) -> JobRecord:
    record = JobRecord(
        job_id=job_id, task="summarize", payload=JobRequest(text=SAMPLE_TEXT)
    )
    if failed_at is not None:
        record.status = "failed"
        record.attempts = 2
        record.failure = JobFailure(
            reason="transient", message="upstream 503", retryable=True, attempts=2
        )
        record.first_failed_at = failed_at
        record.updated_at = failed_at
    return record


async def test_missing_records_are_none(store: Store) -> None:
    assert await store.get_job("job_missing") is None
    assert await store.get_dlq_entry("job_missing") is None
    assert await store.get_idempotency("missing-key") is None
    assert await store.dlq_depth() == 0


async def test_job_records_round_trip(store: Store) -> None:
    record = make_record("job_round_trip")

    await store.put_job(record)
    restored = await store.get_job("job_round_trip")

    assert restored is not None
    assert restored == record

    # Callers must not be able to mutate stored state through a handed-out copy.
    restored.status = "failed"
    again = await store.get_job("job_round_trip")
    assert again is not None
    assert again.status == "running"


async def test_idempotency_claim_lifecycle(store: Store) -> None:
    first = await store.acquire_idempotency("key-a", FINGERPRINT, ttl_seconds=60)
    assert first.outcome is IdempotencyOutcome.STARTED
    assert first.record.state is IdempotencyState.IN_PROGRESS

    concurrent = await store.acquire_idempotency("key-a", FINGERPRINT, ttl_seconds=60)
    assert concurrent.outcome is IdempotencyOutcome.IN_PROGRESS

    await store.complete_idempotency(
        "key-a",
        status_code=200,
        body={"job_id": "job_x", "status": "succeeded"},
        job_id="job_x",
        ttl_seconds=60,
    )
    stored = await store.get_idempotency("key-a")
    assert stored is not None
    assert stored.state is IdempotencyState.COMPLETED
    assert stored.body == {"job_id": "job_x", "status": "succeeded"}

    replay = await store.acquire_idempotency("key-a", FINGERPRINT, ttl_seconds=60)
    assert replay.outcome is IdempotencyOutcome.REPLAY
    assert replay.record.status_code == 200
    assert replay.record.job_id == "job_x"

    mismatch = await store.acquire_idempotency("key-a", "b" * 64, ttl_seconds=60)
    assert mismatch.outcome is IdempotencyOutcome.MISMATCH


async def test_release_only_drops_in_flight_claims(store: Store) -> None:
    await store.acquire_idempotency("key-b", FINGERPRINT, ttl_seconds=60)
    await store.release_idempotency("key-b")
    assert await store.get_idempotency("key-b") is None

    await store.complete_idempotency(
        "key-b",
        status_code=502,
        body={"status": "failed"},
        job_id="job_y",
        ttl_seconds=60,
    )
    await store.release_idempotency("key-b")
    stored = await store.get_idempotency("key-b")
    assert stored is not None
    assert stored.state is IdempotencyState.FAILED


async def test_dlq_orders_newest_first_and_paginates(store: Store) -> None:
    base = utcnow() - timedelta(minutes=10)
    ids = ["job_one", "job_two", "job_three"]
    for index, job_id in enumerate(ids):
        await store.add_to_dlq(
            make_record(job_id, failed_at=base + timedelta(seconds=index))
        )

    assert await store.dlq_depth() == 3

    newest_first = await store.list_dlq(limit=10, offset=0)
    assert [job.job_id for job in newest_first] == list(reversed(ids))

    page = await store.list_dlq(limit=1, offset=1)
    assert [job.job_id for job in page] == ["job_two"]

    assert await store.list_dlq(limit=10, offset=3) == []


async def test_dlq_entry_can_only_be_claimed_once(store: Store) -> None:
    await store.add_to_dlq(make_record("job_claim", failed_at=utcnow()))

    claimed = await store.claim_dlq_entry("job_claim")

    assert claimed is not None
    assert claimed.job_id == "job_claim"
    assert await store.dlq_depth() == 0
    assert await store.get_dlq_entry("job_claim") is None
    assert await store.claim_dlq_entry("job_claim") is None


async def test_dlq_entry_can_be_removed_once(store: Store) -> None:
    await store.add_to_dlq(make_record("job_drop", failed_at=utcnow()))

    assert await store.remove_from_dlq("job_drop") is True
    assert await store.remove_from_dlq("job_drop") is False
    assert await store.get_dlq_entry("job_drop") is None


async def test_dlq_entries_carry_the_payload_for_replay(store: Store) -> None:
    record = make_record("job_payload", failed_at=utcnow())
    await store.add_to_dlq(record)

    entry = await store.get_dlq_entry("job_payload")

    assert entry is not None
    assert entry.payload.text == SAMPLE_TEXT
    assert entry.failure is not None
    assert entry.failure.reason == "transient"
    assert entry.text_preview.startswith("Acme Corp reported revenue")
