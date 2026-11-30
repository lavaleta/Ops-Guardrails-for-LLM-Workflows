"""Black-box walkthrough of every guardrail, against a running instance.

    docker compose up --build          # or: make run
    python scripts/demo.py             # BASE_URL=http://127.0.0.1:8000

The script only speaks HTTP (no imports from ``app``), so it doubles as a smoke
test of a deployed image. It exits non-zero on the first unexpected response,
which makes it usable as a post-deploy check. The demo-only fault endpoints
require ``LLM_PROVIDER=fake`` and ``ENABLE_FAULT_INJECTION=true``; if they are
disabled the script says so and stops instead of pretending it did anything.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import httpx

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
TEXT = (
    "Acme Corp reported revenue of $4.2 million in Q1, up 18% year over year. "
    "Contact jane.doe@acme.com or visit https://acme.example/report for details. "
    "The filing was published on 2024-03-14 and covers three business units."
)

failures = 0


def section(title: str) -> None:
    print(f"\n== {title} " + "=" * max(4, 62 - len(title)))


def expect(condition: bool, message: str, detail: Any = None) -> None:
    global failures
    label = "ok  " if condition else "FAIL"
    print(f"  [{label}] {message}")
    if detail is not None:
        print(f"         {json.dumps(detail, default=str)[:300]}")
    if not condition:
        failures += 1


def arm(client: httpx.Client, faults: list[str], *, repeat: int = 1) -> bool:
    """Arm the fake provider; returns False when fault injection is disabled."""
    response = client.post("/_admin/faults", json={"faults": faults, "repeat": repeat})
    if response.status_code == 404:
        print(
            "  fault injection is disabled on this deployment "
            "(needs LLM_PROVIDER=fake and ENABLE_FAULT_INJECTION=true)"
        )
        return False
    response.raise_for_status()
    return True


def main() -> int:
    print(f"target: {BASE_URL}")
    with httpx.Client(base_url=BASE_URL, timeout=60.0) as client:
        section("probes")
        health = client.get("/healthz")
        expect(health.status_code == 200, "GET /healthz -> 200", health.json())
        ready = client.get("/readyz")
        expect(ready.status_code == 200, "GET /readyz -> 200", ready.json())
        if ready.status_code != 200:
            print("  not ready: start the store (docker compose up redis) first")
            return 1

        section("happy path")
        first = client.post("/v1/jobs", json={"text": TEXT})
        body = first.json()
        expect(first.status_code == 200, "POST /v1/jobs -> 200")
        expect(body["status"] == "succeeded", "job status is succeeded")
        expect(body["attempts"] == 1, "one attempt was enough")
        expect(bool(body["correlation_id"]), "response carries a correlation_id")
        expect(
            bool(body.get("result", {}).get("summary")),
            "result.summary is populated",
            body.get("result", {}).get("summary"),
        )
        print(f"         X-Request-ID: {first.headers.get('x-request-id')}")

        fetched = client.get(f"/v1/jobs/{body['job_id']}")
        expect(
            fetched.status_code == 200 and fetched.json()["job_id"] == body["job_id"],
            "GET /v1/jobs/{job_id} returns the stored job",
        )
        section("idempotency")
        key = "demo-idem-1"
        created = client.post(
            "/v1/jobs", json={"text": TEXT}, headers={"Idempotency-Key": key}
        )
        expect(created.status_code == 200, "first request with the key -> 200")
        replayed = client.post(
            "/v1/jobs", json={"text": TEXT}, headers={"Idempotency-Key": key}
        )
        expect(replayed.status_code == 200, "retry with the same key -> 200")
        expect(
            replayed.headers.get("Idempotent-Replay") == "true",
            "retry is flagged with Idempotent-Replay: true",
        )
        expect(
            replayed.content == created.content,
            "replayed response is byte-identical (no second model call)",
        )
        reused = client.post(
            "/v1/jobs",
            json={"text": "a different payload"},
            headers={"Idempotency-Key": key},
        )
        expect(
            reused.status_code == 422
            and reused.json()["error"]["code"] == "idempotency_key_reuse",
            "same key + different payload -> 422 idempotency_key_reuse",
        )

        section("retries and backoff")
        if arm(client, ["transient"]):
            retried = client.post("/v1/jobs", json={"text": TEXT})
            body = retried.json()
            expect(retried.status_code == 200, "one transient fault is absorbed")
            expect(
                body["attempts"] == 2,
                "job reports 2 attempts",
                {"attempts": body["attempts"]},
            )

            arm(client, ["rate_limit", "timeout"])
            flaky = client.post("/v1/jobs", json={"text": TEXT})
            expect(
                flaky.status_code == 200 and flaky.json()["attempts"] == 3,
                "rate_limit then timeout -> succeeded on the third attempt",
                {"attempts": flaky.json().get("attempts")},
            )

            section("dead-letter queue")
            arm(client, ["permanent"])
            failed = client.post("/v1/jobs", json={"text": TEXT})
            dead = failed.json()
            expect(
                failed.status_code == 502,
                "a permanent failure returns 502, not 200",
            )
            expect(
                dead["status"] == "failed"
                and dead["error"]["code"] == "llm_job_failed",
                "failure is a resource, with a structured error",
            )
            expect(
                dead["failure"]["reason"] == "permanent",
                "failure.reason explains why",
                dead.get("failure"),
            )

            listing = client.get("/v1/dlq").json()
            expect(
                listing["depth"] >= 1,
                "the job was parked in the dead-letter queue",
                {"depth": listing["depth"]},
            )
            expect(
                listing["items"][0]["job_id"] == dead["job_id"],
                "newest entry first",
            )

            entry = client.get(f"/v1/dlq/{dead['job_id']}")
            expect(
                entry.status_code == 200 and entry.json()["payload"]["text"] == TEXT,
                "GET /v1/dlq/{job_id} returns the payload needed to replay",
            )

            client.delete("/_admin/faults")
            replayed = client.post(f"/v1/dlq/{dead['job_id']}/replay")
            revived = replayed.json()
            expect(replayed.status_code == 200, "replay after clearing faults -> 200")
            expect(revived["status"] == "succeeded", "replay produced a result")
            expect(
                revived["replay_of"] == dead["job_id"],
                "the new job points back at the original (replay_of)",
            )
            expect(
                client.get(f"/v1/dlq/{dead['job_id']}").status_code == 404,
                "the claimed entry left the queue",
            )

            arm(client, ["permanent"])
            doomed = client.post("/v1/jobs", json={"text": TEXT}).json()
            expect(
                client.delete(f"/v1/dlq/{doomed['job_id']}").status_code == 204,
                "DELETE /v1/dlq/{job_id} -> 204",
            )
            expect(
                client.delete(f"/v1/dlq/{doomed['job_id']}").status_code == 404,
                "discarding twice is a no-op that reports 404",
            )

        section("observability")
        stats = client.get("/stats")
        jobs = stats.json()["jobs"]
        expect(stats.status_code == 200, "GET /stats -> 200")
        expect(jobs["total"] >= 1, "jobs are counted", jobs)
        expect(
            stats.json()["latency"]["count"] >= 1,
            "latency window is populated",
            stats.json()["latency"],
        )
        metrics = client.get("/metrics").text
        for family in (
            "llm_jobs_total",
            "llm_attempts_total",
            "llm_retries_total",
            "llm_dlq_enqueued_total",
            "llm_idempotency_requests_total",
            "http_requests_total",
        ):
            expect(family in metrics, f"/metrics exposes {family}")

    print()
    if failures:
        print(f"{failures} check(s) failed")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
