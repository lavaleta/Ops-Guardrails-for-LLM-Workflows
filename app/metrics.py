"""Prometheus collectors.

Naming follows the usual ``<subsystem>_<name>_<unit>`` convention so the metric
names are queryable without a decoder ring:

* ``llm_jobs_total{task,status}`` — throughput and success rate
* ``llm_job_duration_seconds{task,status}`` — end-to-end latency (p95 through
  ``histogram_quantile``)
* ``llm_attempts_total{provider,outcome}`` / ``llm_attempt_duration_seconds``
* ``llm_retries_total{reason}`` — why we backed off
* ``llm_dlq_depth`` / ``llm_dlq_enqueued_total{reason}`` /
  ``llm_dlq_replays_total{outcome}``
* ``llm_idempotency_requests_total{outcome}``
* ``http_requests_total{method,route,status}`` / ``http_request_duration_seconds``
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

JOB_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0)
ATTEMPT_BUCKETS = (0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0)

JOBS_TOTAL = Counter(
    "llm_jobs_total",
    "LLM jobs processed, by task and terminal status.",
    ["task", "status"],
)
JOB_DURATION = Histogram(
    "llm_job_duration_seconds",
    "End-to-end job duration including retries and backoff.",
    ["task", "status"],
    buckets=JOB_BUCKETS,
)
JOB_ATTEMPTS = Histogram(
    "llm_job_attempts",
    "Attempts consumed per job (1 = first try succeeded).",
    buckets=(1, 2, 3, 4, 5, 6, 8, 10),
)
ATTEMPTS_TOTAL = Counter(
    "llm_attempts_total",
    "Provider calls, by provider and outcome.",
    ["provider", "outcome"],
)
ATTEMPT_DURATION = Histogram(
    "llm_attempt_duration_seconds",
    "Duration of a single provider call.",
    ["provider", "outcome"],
    buckets=ATTEMPT_BUCKETS,
)
RETRIES_TOTAL = Counter(
    "llm_retries_total",
    "Scheduled retries, by failure reason.",
    ["reason"],
)
TOKENS_TOTAL = Counter(
    "llm_tokens_total",
    "Tokens reported by the provider, by direction.",
    ["provider", "direction"],
)
DLQ_DEPTH = Gauge(
    "llm_dlq_depth",
    "Jobs currently parked in the dead-letter queue.",
)
DLQ_ENQUEUED = Counter(
    "llm_dlq_enqueued_total",
    "Jobs moved to the dead-letter queue, by reason.",
    ["reason"],
)
DLQ_REPLAYS = Counter(
    "llm_dlq_replays_total",
    "Dead-letter replays, by outcome.",
    ["outcome"],
)
DLQ_DROPPED = Counter(
    "llm_dlq_dropped_total",
    "Dead-letter entries dropped because DLQ_MAX_ITEMS was reached.",
)
DLQ_PURGED = Counter(
    "llm_dlq_purged_total",
    "Dead-letter entries deleted by an operator.",
)
IDEMPOTENCY_TOTAL = Counter(
    "llm_idempotency_requests_total",
    "Requests carrying an idempotency key, by outcome.",
    ["outcome"],
)
SUCCESS_RATE = Gauge(
    "llm_job_success_rate",
    "Success rate over the in-process rolling window (see /stats).",
)
LATENCY_P95 = Gauge(
    "llm_job_latency_p95_seconds",
    "p95 job latency over the in-process rolling window (see /stats).",
)
HTTP_REQUESTS = Counter(
    "http_requests_total",
    "HTTP requests handled, by method, route template and status.",
    ["method", "route", "status"],
)
HTTP_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds.",
    ["method", "route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)
