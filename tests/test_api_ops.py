"""Operations surface: probes, metrics, stats, the DLQ workflow and demo faults."""

from __future__ import annotations

import httpx

from conftest import SAMPLE_TEXT, make_client


def payload(**overrides: object) -> dict[str, object]:
    body: dict[str, object] = {"text": SAMPLE_TEXT}
    body.update(overrides)
    return body


async def test_healthz_is_dependency_free(client: httpx.AsyncClient) -> None:
    response = await client.get("/healthz")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


async def test_readyz_reports_store_and_provider(client: httpx.AsyncClient) -> None:
    response = await client.get("/readyz")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["store"] == {"backend": "memory", "ok": True}
    assert body["llm"]["provider"] == "fake"
    assert body["llm"]["ok"] is True


async def test_metrics_expose_jobs_and_http(client: httpx.AsyncClient) -> None:
    await client.post("/v1/jobs", json=payload())

    response = await client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    body = response.text
    assert "llm_jobs_total" in body
    assert "llm_job_duration_seconds" in body
    assert "http_requests_total" in body
    assert "llm_dlq_depth" in body


async def test_stats_summarise_the_running_window(client: httpx.AsyncClient) -> None:
    await client.post("/v1/jobs", json=payload())

    response = await client.get("/stats")

    assert response.status_code == 200
    body = response.json()
    assert body["jobs"]["total"] == 1
    assert body["jobs"]["success_rate"] == 1.0
    assert body["latency"]["count"] == 1
    assert body["dlq"]["depth"] == 0


async def test_validation_errors_use_the_same_envelope(
    client: httpx.AsyncClient,
) -> None:
    response = await client.post("/v1/jobs", json={"text": "   "})

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["correlation_id"] == response.headers["X-Request-ID"]
    assert error["details"]["errors"][0]["loc"] == ["body", "text"]


async def test_unknown_fields_are_rejected(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/jobs", json=payload(prompt="typo"))

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


async def test_payload_limit_returns_413() -> None:
    async with make_client(max_input_chars=100) as (client, _app):
        response = await client.post("/v1/jobs", json=payload(text="a" * 150))

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


async def test_unknown_route_returns_the_envelope(client: httpx.AsyncClient) -> None:
    response = await client.get("/v2/nope")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "http_404"
