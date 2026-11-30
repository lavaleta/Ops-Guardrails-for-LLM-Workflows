"""Idempotency: the state machine, the conflict rules and the released claim."""

from __future__ import annotations

import pytest
from app.errors import (
    IdempotencyKeyReuse,
    RequestInProgress,
    ValidationFailed,
)
from app.models import JobRequest
from app.providers.base import LLMRequest
from app.providers.fake import FakeProvider
from app.service import JOB_FAILED_STATUS, JobService, request_fingerprint
from app.store import IdempotencyState, MemoryStore

from conftest import SAMPLE_TEXT, make_service


def build_request(**overrides: object) -> JobRequest:
    payload: dict[str, object] = {"text": SAMPLE_TEXT}
    payload.update(overrides)
    return JobRequest(**payload)


async def test_repeated_key_replays_the_stored_bytes() -> None:
    service = make_service()
    payload = build_request()

    first = await service.submit(payload, idempotency_key="key-1")
    second = await service.submit(payload, idempotency_key="key-1")

    assert first.status_code == second.status_code == 200
    assert second.replayed is True
    assert second.body == first.body
    assert service.provider.calls == 1  # type: ignore[attr-defined]


async def test_body_key_and_header_key_are_equivalent() -> None:
    service = make_service()

    first = await service.submit(build_request(), idempotency_key="key-2")
    second = await service.submit(build_request(idempotency_key="key-2"))

    assert second.replayed is True
    assert second.body["job_id"] == first.body["job_id"]


async def test_key_reuse_with_different_payload_is_rejected() -> None:
    store = MemoryStore()
    service = make_service(store=store)

    await service.submit(build_request(), idempotency_key="key-3")

    with pytest.raises(IdempotencyKeyReuse) as caught:
        await service.submit(
            build_request(text="A completely different prompt."),
            idempotency_key="key-3",
        )

    assert caught.value.status_code == 422
    assert caught.value.details["idempotency_key"] == "key-3"


async def test_claim_in_flight_returns_conflict_not_a_second_job() -> None:
    store = MemoryStore()
    service = make_service(store=store)
    payload = build_request()

    # Simulate a concurrent request that claimed the key and is still running.
    await store.acquire_idempotency(
        "key-4", request_fingerprint(payload), ttl_seconds=60
    )

    with pytest.raises(RequestInProgress) as caught:
        await service.submit(payload, idempotency_key="key-4")

    assert caught.value.status_code == 409
    assert caught.value.headers["Retry-After"] == "1"


async def test_disagreeing_header_and_body_key_is_a_client_error() -> None:
    service = make_service()

    with pytest.raises(ValidationFailed):
        await service.submit(
            build_request(idempotency_key="body-key"), idempotency_key="header-key"
        )


async def test_completed_key_is_marked_completed() -> None:
    store = MemoryStore()
    service = make_service(store=store)

    submission = await service.submit(build_request(), idempotency_key="key-5")

    stored = await store.get_idempotency("key-5")
    assert stored is not None
    assert stored.state is IdempotencyState.COMPLETED
    assert stored.job_id == submission.body["job_id"]
    assert stored.status_code == 200


async def test_failed_job_is_replayed_with_its_502_body() -> None:
    provider = FakeProvider(faults=["permanent"])
    service = make_service(provider=provider)
    payload = build_request()

    first = await service.submit(payload, idempotency_key="key-6")
    second = await service.submit(payload, idempotency_key="key-6")

    assert first.status_code == JOB_FAILED_STATUS == 502
    assert second.replayed is True
    assert second.body == first.body
    assert second.body["status"] == "failed"
    assert second.body["error"]["code"] == "llm_job_failed"
    assert provider.calls == 1


async def test_failed_key_is_stored_as_failed() -> None:
    store = MemoryStore()
    service = make_service(store=store, provider=FakeProvider(faults=["permanent"]))

    await service.submit(build_request(), idempotency_key="key-7")

    stored = await store.get_idempotency("key-7")
    assert stored is not None
    assert stored.state is IdempotencyState.FAILED
    assert stored.status_code == 502


async def test_aborted_processing_releases_the_claim() -> None:
    class Exploding(FakeProvider):
        async def complete(self, request: LLMRequest, *, job_id: str):
            raise KeyboardInterrupt

    store = MemoryStore()
    service = make_service(store=store, provider=Exploding())

    with pytest.raises(KeyboardInterrupt):
        await service.submit(build_request(), idempotency_key="key-8")

    # The client must be able to retry: no dangling in-progress claim.
    assert await store.get_idempotency("key-8") is None


async def test_fingerprint_ignores_the_idempotency_key() -> None:
    with_key = build_request(idempotency_key="a")
    without_key = build_request()

    assert request_fingerprint(with_key) == request_fingerprint(without_key)
    assert request_fingerprint(with_key) != request_fingerprint(
        build_request(text=f"{SAMPLE_TEXT} Extra sentence.")
    )


async def test_service_without_keys_never_touches_idempotency() -> None:
    store = MemoryStore()
    service: JobService = make_service(store=store)

    first = await service.submit(build_request())
    second = await service.submit(build_request())

    assert first.replayed is False
    assert second.body["job_id"] != first.body["job_id"]
    assert await store.get_idempotency("key-1") is None
