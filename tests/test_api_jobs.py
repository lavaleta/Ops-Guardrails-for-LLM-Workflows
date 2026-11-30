"""HTTP contract for jobs: envelopes, correlation IDs and idempotent replays."""

from __future__ import annotations

import httpx
from app.models import JobRequest
from app.service import request_fingerprint
from app.store.base import IdempotencyState
from fastapi import FastAPI

from conftest import SAMPLE_TEXT, make_client


def payload(**overrides: object) -> dict[str, object]:
    body: dict[str, object] = {"text": SAMPLE_TEXT}
    body.update(overrides)
    return body


async def test_root_lists_the_surface(client: httpx.AsyncClient) -> None:
    response = await client.get("/")

    assert response.status_code == 200
    assert response.json()["service"] == "ops-guardrails-llm"
    assert "POST /v1/jobs" in response.json()["endpoints"]["jobs"]


async def test_create_job_returns_a_resource(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/jobs", json=payload())

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "succeeded"
    assert body["task"] == "summarize"
    assert body["attempts"] == 1
    assert body["result"]["provider"] == "fake"
    assert body["error"] is None

    # The correlation ID is on the response and in the body, minted per request.
    assert body["correlation_id"] == response.headers["X-Request-ID"]


async def test_inbound_correlation_id_is_reused(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/v1/jobs", json=payload(), headers={"X-Request-ID": "trace-abc-123"}
    )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "trace-abc-123"
    assert response.json()["correlation_id"] == "trace-abc-123"


async def test_metadata_is_echoed_back(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/v1/jobs", json=payload(metadata={"tenant": "acme", "trace": "t-9"})
    )

    assert response.json()["metadata"] == {"tenant": "acme", "trace": "t-9"}


async def test_job_is_retrievable_by_id(client: httpx.AsyncClient) -> None:
    created = await client.post("/v1/jobs", json=payload())
    body = created.json()

    fetched = await client.get(f"/v1/jobs/{body['job_id']}")

    assert fetched.status_code == 200
    stored = fetched.json()
    assert stored["job_id"] == body["job_id"]
    assert stored["status"] == body["status"] == "succeeded"
    assert stored["result"] == body["result"]
    assert stored["correlation_id"] == body["correlation_id"]


async def test_unknown_job_returns_the_error_envelope(
    client: httpx.AsyncClient,
) -> None:
    response = await client.get("/v1/jobs/job_missing")

    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "not_found"
    assert error["details"] == {"job_id": "job_missing"}
    assert error["correlation_id"] == response.headers["X-Request-ID"]


async def test_idempotent_repeat_replays_identical_bytes(
    client: httpx.AsyncClient,
) -> None:
    headers = {"Idempotency-Key": "api-key-1"}

    first = await client.post("/v1/jobs", json=payload(), headers=headers)
    second = await client.post("/v1/jobs", json=payload(), headers=headers)

    assert first.status_code == second.status_code == 200
    assert second.headers.get("Idempotent-Replay") == "true"
    assert first.headers.get("Idempotent-Replay") is None
    assert first.content == second.content


async def test_reusing_a_key_with_a_new_payload_is_rejected(
    client: httpx.AsyncClient,
) -> None:
    headers = {"Idempotency-Key": "api-key-2"}
    await client.post("/v1/jobs", json=payload(), headers=headers)

    response = await client.post(
        "/v1/jobs", json=payload(text="Something else entirely."), headers=headers
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "idempotency_key_reuse"


async def test_in_flight_key_returns_409_with_retry_after(
    client: httpx.AsyncClient, app: FastAPI
) -> None:
    body = payload()
    key = "api-key-3"
    # Simulate a concurrent request that claimed the key and never finished.
    await app.state.service.store.acquire_idempotency(
        key, request_fingerprint(JobRequest(**body)), ttl_seconds=60
    )

    response = await client.post(
        "/v1/jobs", json=body, headers={"Idempotency-Key": key}
    )

    assert response.status_code == 409
    assert response.headers["Retry-After"] == "1"
    assert response.json()["error"]["code"] == "idempotency_in_progress"


async def test_failed_job_returns_502_and_is_dead_lettered() -> None:
    async with make_client() as (client, _app):
        await client.post("/_admin/faults", json={"faults": ["permanent"]})

        response = await client.post("/v1/jobs", json=payload())

        assert response.status_code == 502
        body = response.json()
        assert body["status"] == "failed"
        assert body["failure"]["reason"] == "permanent"
        assert body["error"]["code"] == "llm_job_failed"
        assert body["error"]["details"]["dead_letter"] is True

        listing = await client.get("/v1/dlq")
        assert listing.json()["depth"] == 1
        assert listing.json()["items"][0]["job_id"] == body["job_id"]


async def test_failed_job_is_replayed_idempotently() -> None:
    async with make_client() as (client, app):
        await client.post("/_admin/faults", json={"faults": ["permanent"]})

        first = await client.post(
            "/v1/jobs", json=payload(), headers={"Idempotency-Key": "api-key-5"}
        )
        second = await client.post(
            "/v1/jobs", json=payload(), headers={"Idempotency-Key": "api-key-5"}
        )

        assert first.status_code == second.status_code == 502
        assert second.headers["Idempotent-Replay"] == "true"
        assert second.content == first.content

        # The completed failure is recorded as such, not as a success.
        stored = await app.state.service.store.get_idempotency("api-key-5")
        assert stored is not None
        assert stored.state is IdempotencyState.FAILED
