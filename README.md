# Ops Guardrails for LLM Workflows

A small, production-shaped FastAPI service that runs LLM jobs behind the
operational guardrails an LLM call actually needs: retries with bounded
exponential backoff and jitter, idempotent request handling, a dead-letter
queue with replay, structured JSON logs carrying a correlation ID, and
Prometheus metrics.

The interesting part is not the LLM call. It is everything around it: what
happens when the provider 429s, when a client retries a request that already
succeeded, when a job exhausts its attempts, and how an on-call engineer finds
out. The default provider is a deterministic fake, so the whole service runs —
and the whole test suite passes — with no API keys and no network.

```
POST /v1/jobs ──▶ validate ──▶ idempotency claim ──▶ retry loop ──▶ respond
                                      │                    │
                                      │                    ├─ transient? back off, retry
                                      │                    └─ exhausted? ──▶ DLQ ──▶ replay/delete
                                      └─ same key? replay the stored response (no model call)
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

uvicorn app.main:app --port 8000
# then, in another shell:
python scripts/demo.py             # drives every guardrail end to end
```

Containers (API + Redis, with healthchecks and a non-root image):

```bash
docker compose up --build          # http://localhost:8000/docs
docker compose down -v
```

Or with `make`: `make install`, `make run`, `make demo`, `make check`, `make up`.

The service never requires configuration: `LLM_PROVIDER=fake` plus an in-memory
store is a valid deployment for a laptop. Redis is what makes it correct across
replicas. Copy `.env.example` to `.env` to override anything.

## API

Everything is under `/v1` except the probe, metric and demo endpoints. Errors
use one envelope: `{"error": {"code", "message", "details", "correlation_id"}}`.

| Method   | Path                        | Purpose                                                     |
| -------- | --------------------------- | ----------------------------------------------------------- |
| `POST`   | `/v1/jobs`                  | Run a job synchronously (200 success, 502 exhausted)        |
| `GET`    | `/v1/jobs/{job_id}`         | Fetch a stored job                                          |
| `GET`    | `/v1/dlq`                   | List dead-lettered jobs, newest first (`limit`, `offset`)    |
| `GET`    | `/v1/dlq/{job_id}`          | Inspect one entry, including the payload needed to replay    |
| `POST`   | `/v1/dlq/{job_id}/replay`   | Claim and re-run an entry                                   |
| `DELETE` | `/v1/dlq/{job_id}`          | Discard an entry (idempotent, 204)                          |
| `GET`    | `/healthz`                  | Liveness: never touches dependencies                        |
| `GET`    | `/readyz`                   | Readiness: store ping + provider credentials                |
| `GET`    | `/stats`                    | Rolling success rate, retries by reason, latency percentiles |
| `GET`    | `/metrics`                  | Prometheus exposition                                       |
| `POST`   | `/_admin/faults`            | Demo hook: arm faults on the fake provider                  |

### Success

```bash
curl -s localhost:8000/v1/jobs \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: 7f3c-tenant-42' \
  -d '{"text": "Acme Corp reported revenue of $4.2 million in Q1, up 18% YoY.",
       "metadata": {"tenant": "acme"}}' | jq
```

```json
{
  "job_id": "job_6f0c1b8a9d5e4f2c9b7a1c3d5e7f9a1b",
  "status": "succeeded",
  "task": "summarize",
  "attempts": 1,
  "result": {
    "summary": "Acme Corp reported revenue of $4.2 million in Q1, up 18% YoY.",
    "key_points": ["..."],
    "entities": [{"type": "organization", "value": "Acme Corp"}],
    "provider": "fake",
    "model": "fake-extractive-v1",
    "input_tokens": 0,
    "output_tokens": 0
  },
  "metadata": {"tenant": "acme"},
  "correlation_id": "f0a0a4c4b0e14a5f9d0f6e5b0f0c4b0e"
}
```

### Failure is a resource, not a mystery

A job that exhausts its retries (or fails permanently) returns **502** with the
same resource shape — `status: "failed"`, a `failure` object explaining the
reason, and `error.code: "llm_job_failed"` — and is parked in the dead-letter
queue, which is where `GET /v1/dlq` picks it up.

### Idempotency

Send `Idempotency-Key` (header) or `idempotency_key` (body). The first request
claims the key, runs, and stores the response; an identical retry replays the
stored bytes with `Idempotent-Replay: true` and never calls the model. The
fingerprint is a SHA-256 of the canonical payload, so key ordering and
whitespace cannot cause false conflicts.

| Situation                                       | Response                                 |
| ----------------------------------------------- | ---------------------------------------- |
| Key already completed, same payload             | stored response + `Idempotent-Replay: true` |
| Key already failed, same payload                | stored failure (502) — replay deterministically |
| Key in progress (concurrent duplicate)          | `409 idempotency_in_progress` + `Retry-After: 1` |
| Key reused with a different payload             | `422 idempotency_key_reuse`              |
| Header and body disagree                        | `422 validation_error`                   |


## How the guardrails work

### Retries and backoff

`app/retry.py` holds a single `RetryPolicy`: `max_attempts` attempts, delay
`base_delay * 2**(n-1)` capped at `max_delay`, then *equal jitter*
(`uniform(capped/2, capped)`) so simultaneous clients do not stampede the
provider at the same instant. A provider-supplied `Retry-After` wins, but is
capped by `max_delay` — a buggy header cannot park a worker for an hour.

Only errors that advertise themselves as retryable are retried:
`transient`, `rate_limit`, `timeout`, and `malformed_response` (one garbage
completion is a bad sample, not a broken request). `permanent` — a 400/422 from
the provider, a rejected model name — fails immediately. The executor returns an
outcome rather than raising, so the caller can persist exactly what happened:

```python
outcome = await run_with_retry(operation, policy)
outcome.ok, outcome.value, outcome.error, outcome.attempts
```

### Dead-letter queue and replay

A job that cannot succeed is written to the DLQ with its payload, its failure
reason, the attempt count and `first_failed_at`. The queue is:

* **ordered** by first failure (newest first) so the listing is useful in an
  incident, and paginated with `limit`/`offset`;
* **bounded** by `DLQ_MAX_ITEMS` — the oldest entries are evicted and counted in
  `llm_dlq_dropped_total`, because an unbounded operational queue is a leak;
* **claimed** atomically on replay, so two operators cannot replay the same
  entry twice; a failed replay re-parks the new attempt with `replay_of` and
  `replay_count` set, which preserves the audit trail instead of overwriting it.

`DELETE` is idempotent from the caller's point of view (204 the first time,
404 afterwards) and replaying a missing entry is a plain 404.

### Correlation IDs and logs

`CorrelationMiddleware` honours an inbound `X-Request-ID` (up to 128 chars),
otherwise mints a UUID4 hex, stores it in a `ContextVar`, and echoes it on the
response. Every log line is JSON in containers (`LOG_JSON=true`) and includes
`correlation_id` and `job_id`, so the access log line, the retry warnings and
the provider error can be joined with one filter. A handful of event names carry
the story:

```
http.request  job.started  llm.attempt_failed  llm.retry_scheduled
job.succeeded  job.failed  job.dead_lettered  dlq.replay_started
dlq.replay_finished  request.rejected  request.unhandled_error
```

500s are logged with a traceback; the response deliberately says
`internal_error` and nothing else, and the correlation ID is the bridge between
the two.

### Metrics

`/metrics` is plain Prometheus text. The families that matter during an
incident:

| Metric | Type | Why |
| ------ | ---- | --- |
| `llm_jobs_total{task,status}` | counter | throughput and success ratio |
| `llm_job_duration_seconds{task,status}` | histogram | end-to-end latency incl. backoff |
| `llm_job_attempts` | histogram | how many tries jobs really need |
| `llm_attempts_total{provider,outcome}` | counter | provider health |
| `llm_retries_total{reason}` | counter | *why* we are backing off |
| `llm_dlq_depth` | gauge | backlog, re-read on every scrape |
| `llm_dlq_enqueued_total{reason}` | counter | new poison messages |
| `llm_dlq_replays_total{outcome}` | counter | replay loop health |
| `llm_idempotency_requests_total{outcome}` | counter | replay/conflict ratio |
| `http_requests_total{method,route,status}` | counter | error rate by route |

`/stats` answers the same questions without a Prometheus server: a rolling
window of the last 500 jobs with success rate, retries by reason, p50/p95/p99
latency and DLQ depth. `/readyz` deliberately reports the store backend and
whether provider credentials are present, so a bad deploy is diagnosable from
one request.

### Fault injection (demo only)

`POST /_admin/faults` arms the fake provider so the guardrails can be shown —
and tested — without a flaky upstream:

```bash
curl -X POST localhost:8000/_admin/faults \
  -H 'Content-Type: application/json' \
  -d '{"faults": ["rate_limit", "timeout"], "repeat": 1}'
```

Supported faults: `transient`, `rate_limit`, `timeout`, `malformed`,
`permanent`. The endpoints return 404 unless `LLM_PROVIDER=fake` **and**
`ENABLE_FAULT_INJECTION=true`, which is the default for local runs and off in
any deployment that talks to a real provider.

## Configuration

Every setting is an environment variable (see `.env.example`); all have
defaults, so an unconfigured process still boots.

| Variable | Default | Notes |
| -------- | ------- | ----- |
| `SERVICE_NAME` | `ops-guardrails-llm` | used in logs |
| `ENVIRONMENT` | `local` | also the Redis key namespace: `og:<env>:...` |
| `LOG_LEVEL` | `INFO` | validated: DEBUG/INFO/WARNING/ERROR/CRITICAL |
| `LOG_JSON` | `true` | `false` gives readable local logs |
| `LLM_PROVIDER` | `fake` | `fake`, `anthropic`, `openai` |
| `LLM_MODEL` | per provider | `claude-sonnet-4-5`, `gpt-4o-mini`, `fake-extractive-v1` |
| `LLM_API_KEY` | — | required by the real providers; `/readyz` reports when missing |
| `LLM_BASE_URL` | provider default | for proxies and gateways |
| `LLM_TIMEOUT_SECONDS` | `30` | per attempt |
| `LLM_MAX_OUTPUT_TOKENS` | `512` | 16–8192 |
| `LLM_TEMPERATURE` | `0.0` | 0.0–2.0 |
| `MAX_ATTEMPTS` | `4` | 1–10, including the first attempt |
| `BACKOFF_BASE_SECONDS` | `0.5` | exponential base |
| `BACKOFF_MAX_SECONDS` | `8` | cap, also caps `Retry-After` |
| `BACKOFF_JITTER` | `true` | equal jitter |
| `STORE_BACKEND` | `memory` | `memory`, `redis`, `auto` (`.env.example` ships `auto`); `auto` warns before falling back |
| `REDIS_URL` | `redis://localhost:6379/0` | |
| `IDEMPOTENCY_TTL_SECONDS` | `86400` | ≥60 |
| `JOB_TTL_SECONDS` | `604800` | ≥60 |
| `DLQ_MAX_ITEMS` | `10000` | oldest entries evicted past this |
| `MAX_INPUT_CHARS` | `20000` | rejected with 413 before any provider call |
| `FAKE_LLM_LATENCY_MS` | `0` | demo: makes latency visible |
| `ENABLE_FAULT_INJECTION` | `true` | turn off wherever `/_admin/*` should not exist |

### Error codes

One envelope shape for every failure: `{"error": {"code", "message",
"details", "correlation_id"}}`.

| Code | Status | Meaning |
| ---- | ------ | ------- |
| `validation_error` | 422 | body/query/header failed validation |
| `payload_too_large` | 413 | `text` exceeds `MAX_INPUT_CHARS` |
| `not_found` | 404 | unknown job, DLQ entry, or admin route |
| `idempotency_in_progress` | 409 | same key still running; `Retry-After: 1` |
| `idempotency_key_reuse` | 422 | same key, different payload |
| `llm_job_failed` | 502 | job exhausted retries / failed permanently |
| `store_unavailable` | 503 | the store failed (Redis down with `STORE_BACKEND=redis`) |
| `service_starting` | 503 | lifespan has not finished wiring dependencies |
| `http_404` | 404 | unknown route (Starlette's 404, normalised) |
| `internal_error` | 500 | unexpected; details stay in the logs |

## Tests

```bash
pytest -q                 # 101 tests; the Redis half skips if no server
docker compose up -d redis && pytest -q   # runs both store backends
ruff check app tests scripts && ruff format --check app tests scripts
```

The suite builds the real `create_app()` with its lifespan behind
`httpx.ASGITransport`, so middleware, exception handlers and startup wiring are
exercised exactly as in production — no route functions called directly.
`tests/test_store_contract.py` is parameterised over both store backends and is
the guard against memory/Redis drift: it passes only if the two agree on
idempotency claims, DLQ ordering and replay semantics.

`scripts/demo.py` is the black-box counterpart: it drives a *running* instance
over HTTP and exits non-zero on the first unexpected response, so it works as a
post-deploy smoke test.

## Layout

```
app/
  main.py            app factory, lifespan, exception handlers
  routes.py          HTTP surface (jobs, DLQ, ops, demo admin)
  service.py         orchestration: idempotency, retry loop, DLQ, replay
  retry.py           RetryPolicy + run_with_retry
  models.py          request/response/stored documents
  errors.py          domain errors -> HTTP codes
  middleware.py      correlation ID + access log
  logging_setup.py   JSON formatter with correlation_id/job_id
  metrics.py         Prometheus collectors
  stats.py           rolling success rate and latency percentiles
  parsing.py         tolerant extraction of the model's JSON
  providers/         fake, anthropic, openai, registry, prompts
  store/             Store protocol, memory and Redis implementations
tests/               API, service, retry, parsing, provider, store contract
scripts/demo.py      black-box walkthrough
Dockerfile           non-root runtime image with a healthcheck
docker-compose.yml   api + redis, healthcheck-gated startup
```

## Design notes and deliberate limits

* **`auto` store backend is for laptops.** It logs a warning and falls back to
  per-process memory; containers set `STORE_BACKEND=redis` so a boot with Redis
  down fails fast instead of becoming silently inconsistent across replicas.
* **Synchronous jobs.** `POST /v1/jobs` waits for the result: simple to reason
  about, and honest about where latency comes from. An async job queue would be
  the next step, and the `Store` protocol already has the shape for it.
* **Payloads live inside DLQ entries.** Self-sufficient entries make replay
  trivial; a multi-megabyte payload belongs in object storage with a pointer
  here, which is why `MAX_INPUT_CHARS` exists.
* **`/stats` is per process.** The rolling window is in-memory by design;
  Prometheus is the cross-replica source of truth. `/metrics` re-reads the DLQ
  depth on every scrape, so the gauge is correct even when another replica
  enqueued the entry.
* **No authentication.** The `/_admin/*` hooks are demo scaffolding, disabled by
  `ENABLE_FAULT_INJECTION=false`; a real deployment terminates auth in front of
  the service.
* **Redis is operational state, not a system of record.** The compose Redis runs
  with persistence off; losing the queue loses replayability, not business data.
