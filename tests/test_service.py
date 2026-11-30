"""Job service behaviour: retries, outcomes, the DLQ and the rolling stats."""

from __future__ import annotations

import asyncio

import pytest
from app.context import reset_correlation_id, set_correlation_id
from app.errors import NotFound, PayloadTooLarge
from app.models import JobRecord, JobRequest
from app.providers.base import LLMRequest, LLMResponse
from app.providers.fake import FakeProvider
from app.service import JOB_FAILED_STATUS
from app.store import MemoryStore

from conftest import SAMPLE_TEXT, make_service


def build_request(**overrides: object) -> JobRequest:
    payload: dict[str, object] = {"text": SAMPLE_TEXT}
    payload.update(overrides)
    return JobRequest(**payload)


async def test_successful_job_is_persisted_and_rendered() -> None:
    store = MemoryStore()
    service = make_service(store=store)

    submission = await service.submit(build_request())
    record = await service.get_job(submission.body["job_id"])

    assert submission.status_code == 200
    assert submission.replayed is False
    assert submission.body["status"] == "succeeded"
    assert submission.body["attempts"] == 1
    assert submission.body["result"]["summary"]
    assert submission.body["error"] is None
    assert record.status == "succeeded"
    assert record.result is not None
    assert record.result.provider == "fake"


async def test_transient_failures_are_retried_then_succeed() -> None:
    service = make_service(provider=FakeProvider(faults=["transient", "transient"]))

    submission = await service.submit(build_request())

    assert submission.status_code == 200
    assert submission.body["status"] == "succeeded"
    assert submission.body["attempts"] == 3

    stats = await service.snapshot()
    assert stats.jobs.retries == 2
    assert stats.jobs.retries_by_reason == {"transient": 2}


async def test_exhausted_retries_fail_the_job_and_park_it() -> None:
    store = MemoryStore()
    service = make_service(
        store=store, provider=FakeProvider(faults=["transient"] * 5), max_attempts=3
    )

    submission = await service.submit(build_request())

    assert submission.status_code == JOB_FAILED_STATUS == 502
    assert submission.body["status"] == "failed"
    assert submission.body["attempts"] == 3
    failure = submission.body["failure"]
    assert failure["reason"] == "transient"
    assert failure["retryable"] is True
    assert submission.body["error"]["code"] == "llm_job_failed"
    assert submission.body["error"]["details"]["dead_letter"] is True

    assert await store.dlq_depth() == 1
    entry = await store.get_dlq_entry(submission.body["job_id"])
    assert entry is not None
    assert entry.failure is not None


async def test_unparseable_output_is_a_malformed_response() -> None:
    service = make_service(
        provider=FakeProvider(faults=["malformed", "malformed"]), max_attempts=2
    )

    submission = await service.submit(build_request())

    assert submission.status_code == 502
    assert submission.body["failure"]["reason"] == "malformed_response"
    assert submission.body["attempts"] == 2


async def test_permanent_failure_is_not_retried() -> None:
    provider = FakeProvider(faults=["permanent", "transient"])
    service = make_service(provider=provider, max_attempts=4)

    submission = await service.submit(build_request())

    assert submission.body["failure"]["reason"] == "permanent"
    assert submission.body["failure"]["retryable"] is False
    assert submission.body["attempts"] == 1
    assert provider.calls == 1


async def test_input_limit_is_enforced_before_calling_the_provider() -> None:
    provider = FakeProvider()
    service = make_service(provider=provider, max_input_chars=100)

    with pytest.raises(PayloadTooLarge) as caught:
        await service.submit(build_request(text="x" * 150))

    assert caught.value.status_code == 413
    assert caught.value.details == {"limit": 100, "actual": 150}
    assert provider.calls == 0


async def test_unknown_job_is_not_found() -> None:
    service = make_service()

    with pytest.raises(NotFound):
        await service.get_job("job_missing")


async def test_replay_runs_the_job_again_and_clears_the_entry() -> None:
    store = MemoryStore()
    provider = FakeProvider(faults=["permanent"])
    service = make_service(store=store, provider=provider)

    failed = await service.submit(build_request())
    original_id = failed.body["job_id"]

    replay = await service.replay(original_id)

    assert replay.status_code == 200
    assert replay.body["status"] == "succeeded"
    assert replay.body["job_id"] != original_id
    assert replay.body["replay_of"] == original_id
    assert replay.body["replay_count"] == 1

    assert await store.dlq_depth() == 0
    original = await store.get_job(original_id)
    assert original is not None
    assert original.status == "failed"


async def test_failed_replay_is_parked_again_pointing_at_the_origin() -> None:
    store = MemoryStore()
    service = make_service(store=store, provider=FakeProvider(faults=["permanent"] * 2))

    first = await service.submit(build_request())
    second = await service.replay(first.body["job_id"])

    assert second.status_code == 502
    assert second.body["replay_of"] == first.body["job_id"]
    assert second.body["replay_count"] == 1
    assert await store.dlq_depth() == 1

    entry = await store.get_dlq_entry(second.body["job_id"])
    assert entry is not None
    assert entry.replay_count == 1


async def test_replay_of_unknown_job_is_not_found() -> None:
    service = make_service()

    with pytest.raises(NotFound):
        await service.replay("job_missing")


async def test_purge_removes_the_entry_once() -> None:
    store = MemoryStore()
    service = make_service(store=store, provider=FakeProvider(faults=["permanent"]))

    failed = await service.submit(build_request())
    job_id = failed.body["job_id"]

    await service.purge(job_id)

    assert await store.dlq_depth() == 0
    with pytest.raises(NotFound):
        await service.purge(job_id)


async def test_dlq_listing_is_newest_first_and_paginated() -> None:
    service = make_service(provider=FakeProvider(faults=["permanent"] * 3))

    ids = []
    for _ in range(3):
        submission = await service.submit(build_request())
        ids.append(submission.body["job_id"])
        # first_failed_at has microsecond resolution; make the order unambiguous.
        await asyncio.sleep(0.002)

    listing = await service.list_dlq(limit=10, offset=0)
    assert listing.depth == 3
    assert listing.returned == 3
    assert [item.job_id for item in listing.items] == list(reversed(ids))

    page = await service.list_dlq(limit=1, offset=1)
    assert page.returned == 1
    assert page.items[0].job_id == ids[1]
    assert page.limit == 1
    assert page.offset == 1


async def test_record_is_persisted_while_the_job_runs() -> None:
    store = MemoryStore()

    class Inspecting(FakeProvider):
        seen: JobRecord | None = None

        async def complete(self, request: LLMRequest, *, job_id: str) -> LLMResponse:
            self.seen = await store.get_job(job_id)
            return await super().complete(request, job_id=job_id)

    provider = Inspecting()
    service = make_service(store=store, provider=provider)

    await service.submit(build_request())

    assert provider.seen is not None
    assert provider.seen.status == "running"


async def test_correlation_id_is_captured_on_the_job() -> None:
    service = make_service()
    token = set_correlation_id("cid-from-test")
    try:
        submission = await service.submit(build_request())
    finally:
        reset_correlation_id(token)

    assert submission.body["correlation_id"] == "cid-from-test"


async def test_snapshot_reports_success_rate_and_latency() -> None:
    service = make_service(provider=FakeProvider(faults=["permanent"]))

    await service.submit(build_request())
    await service.submit(build_request())

    snapshot = await service.snapshot()
    assert snapshot.jobs.total == 2
    assert snapshot.jobs.succeeded == 1
    assert snapshot.jobs.failed == 1
    assert snapshot.jobs.success_rate == pytest.approx(0.5)
    assert snapshot.latency.count == 2
    assert snapshot.latency.p50_ms is not None
    assert snapshot.latency.p95_ms is not None
    assert snapshot.dlq.depth == 1
