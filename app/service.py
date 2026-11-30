"""Job orchestration.

One function per use case, and every cross-cutting concern is visible in the
same read-through: claim the idempotency key, run the provider under the retry
policy, validate the answer, persist the outcome, park failures in the DLQ. No
hidden background workers - the HTTP request is the unit of work, which keeps
the failure modes obvious (a crash mid-job leaves an ``in_progress`` claim that
TTLs out, and the client's retry takes over).
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from . import metrics
from .config import Settings
from .context import get_correlation_id, reset_job_id, set_job_id
from .errors import (
    IdempotencyKeyReuse,
    NotFound,
    PayloadTooLarge,
    RequestInProgress,
    ValidationFailed,
)
from .models import (
    DLQItem,
    DLQListResponse,
    ErrorDetail,
    FailureKind,
    JobFailure,
    JobRecord,
    JobRequest,
    JobResponse,
    JobResult,
    StatsResponse,
    utcnow,
)
from .parsing import parse_llm_output
from .providers.base import (
    LLMProvider,
    LLMRequest,
    ProviderError,
    UnexpectedProviderError,
)
from .retry import RetryEvent, RetryPolicy, run_with_retry
from .stats import StatsCollector
from .store.base import IdempotencyOutcome, Store

logger = logging.getLogger("app.jobs")

# Job failures are a job outcome, not a transport failure: 502 tells the caller
# "the upstream model failed", while the body still carries the full resource.
JOB_FAILED_STATUS = 502


def request_fingerprint(request: JobRequest) -> str:
    """Stable hash of the semantic payload, used for idempotency conflict checks.

    ``idempotency_key`` is excluded because it is transport metadata, and the body
    is canonicalised so key ordering or whitespace cannot cause false conflicts.
    """
    payload = request.model_dump(mode="json", exclude={"idempotency_key"})
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def resolve_idempotency_key(header_value: str | None, body: JobRequest) -> str | None:
    """The header wins; a conflicting body field is a client bug worth a 422."""
    body_value = body.idempotency_key
    if header_value and body_value and header_value != body_value:
        raise ValidationFailed(
            "Idempotency-Key header and body.idempotency_key disagree",
            details={"header": header_value, "body": body_value},
        )
    return header_value or body_value


@dataclass(slots=True)
class Submission:
    """A rendered HTTP response awaiting serialisation."""

    status_code: int
    body: dict[str, Any]
    replayed: bool = False
    record: JobRecord | None = None


class JobService:
    """The application core: no FastAPI imports, so it is trivially testable."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: Store,
        provider: LLMProvider,
        stats: StatsCollector | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.provider = provider
        self.stats = stats or StatsCollector()
        self.policy = RetryPolicy.from_settings(settings)

    # ------------------------------------------------------------------ jobs
    async def submit(
        self, request: JobRequest, *, idempotency_key: str | None = None
    ) -> Submission:
        """Run a job, or replay the stored answer for a repeated key."""
        self._enforce_limits(request)
        key = resolve_idempotency_key(idempotency_key, request)
        correlation_id = get_correlation_id()

        if key:
            acquire = await self.store.acquire_idempotency(
                key,
                request_fingerprint(request),
                ttl_seconds=self.settings.idempotency_ttl_seconds,
            )
            metrics.IDEMPOTENCY_TOTAL.labels(acquire.outcome.value).inc()
            record = acquire.record

            if acquire.outcome is IdempotencyOutcome.MISMATCH:
                logger.warning(
                    "idempotency.mismatch",
                    extra={"idempotency_key": key, "job_id": record.job_id},
                )
                raise IdempotencyKeyReuse(
                    "Idempotency-Key was already used with a different payload",
                    details={"idempotency_key": key, "job_id": record.job_id},
                )

            if acquire.outcome is IdempotencyOutcome.IN_PROGRESS:
                logger.info(
                    "idempotency.in_progress",
                    extra={"idempotency_key": key, "job_id": record.job_id},
                )
                raise RequestInProgress(
                    "an identical request is still being processed; retry shortly"
                )

            if acquire.outcome is IdempotencyOutcome.REPLAY:
                stored_job = (
                    await self.store.get_job(record.job_id) if record.job_id else None
                )
                logger.info(
                    "idempotency.replay",
                    extra={
                        "idempotency_key": key,
                        "job_id": record.job_id,
                        "status_code": record.status_code,
                    },
                )
                return Submission(
                    status_code=record.status_code or 200,
                    body=record.body or {},
                    replayed=True,
                    record=stored_job,
                )

        try:
            job = await self._run(request, correlation_id=correlation_id)
        except BaseException:
            # Never leave a dangling claim behind: the client must be able to
            # retry after a crash or an unexpected exception.
            if key:
                await self.store.release_idempotency(key)
            raise

        submission = self._to_submission(job)
        if key:
            await self.store.complete_idempotency(
                key,
                status_code=submission.status_code,
                body=submission.body,
                job_id=job.job_id,
                ttl_seconds=self.settings.idempotency_ttl_seconds,
            )
        return submission

    async def get_job(self, job_id: str) -> JobRecord:
        job = await self.store.get_job(job_id)
        if job is None:
            raise NotFound(f"job {job_id} not found", details={"job_id": job_id})
        return job

    async def replay(self, job_id: str) -> Submission:
        """Take a failed job out of the DLQ and run it again."""
        claimed = await self.store.claim_dlq_entry(job_id)
        if claimed is None:
            raise NotFound(
                f"job {job_id} is not in the dead-letter queue",
                details={"job_id": job_id},
            )

        logger.info(
            "dlq.replay_started",
            extra={
                "job_id": job_id,
                "replay_count": claimed.replay_count + 1,
                "origin_job_id": claimed.replay_of or claimed.job_id,
            },
        )
        replayed = await self._run(
            claimed.payload,
            correlation_id=claimed.correlation_id or get_correlation_id(),
            replay_of=claimed.replay_of or claimed.job_id,
            replay_count=claimed.replay_count + 1,
        )
        metrics.DLQ_REPLAYS.labels(replayed.status).inc()
        logger.info(
            "dlq.replay_finished",
            extra={"job_id": replayed.job_id, "status": replayed.status},
        )
        return self._to_submission(replayed)

    async def purge(self, job_id: str) -> None:
        if not await self.store.remove_from_dlq(job_id):
            raise NotFound(
                f"job {job_id} is not in the dead-letter queue",
                details={"job_id": job_id},
            )
        metrics.DLQ_PURGED.inc()
        metrics.DLQ_DEPTH.set(await self.store.dlq_depth())
        logger.info("dlq.entry_purged", extra={"job_id": job_id})

    # --------------------------------------------------------------- queries
    async def list_dlq(self, *, limit: int, offset: int) -> DLQListResponse:
        jobs = await self.store.list_dlq(limit=limit, offset=offset)
        depth = await self.store.dlq_depth()
        metrics.DLQ_DEPTH.set(depth)
        return DLQListResponse(
            depth=depth,
            returned=len(jobs),
            limit=limit,
            offset=offset,
            items=[DLQItem.from_record(job) for job in jobs],
        )

    async def get_dlq_entry(self, job_id: str) -> JobRecord:
        job = await self.store.get_dlq_entry(job_id)
        if job is None:
            raise NotFound(
                f"job {job_id} is not in the dead-letter queue",
                details={"job_id": job_id},
            )
        return job

    async def snapshot(self) -> StatsResponse:
        depth = await self.store.dlq_depth()
        metrics.DLQ_DEPTH.set(depth)
        return self.stats.snapshot(dlq_depth=depth)

    # ------------------------------------------------------------- internals
    async def _run(
        self,
        request: JobRequest,
        *,
        correlation_id: str,
        replay_of: str | None = None,
        replay_count: int = 0,
    ) -> JobRecord:
        """Execute one job end to end and return its final record."""
        job_id = f"job_{uuid4().hex}"
        started = time.perf_counter()
        record = JobRecord(
            job_id=job_id,
            task=request.task,
            payload=request,
            correlation_id=correlation_id,
            replay_of=replay_of,
            replay_count=replay_count,
        )
        # Persisted before the first provider call so ``GET /v1/jobs/{id}``
        # answers while the job is still running.
        await self.store.put_job(record)

        # The job ID stays in the context until the outcome is recorded, so even
        # the final failure and dead-letter lines carry it.
        token = set_job_id(job_id)
        try:
            logger.info(
                "job.started",
                extra={
                    "task": request.task,
                    "text_chars": len(request.text),
                    "replay_of": replay_of,
                    "replay_count": replay_count,
                },
            )

            outcome = await run_with_retry(
                lambda _attempt_number: self._attempt(request, record),
                self.policy,
                on_attempt=self._on_attempt,
                on_retry=self._on_retry,
            )

            duration = time.perf_counter() - started
            record.attempts = outcome.attempts
            record.updated_at = utcnow()

            if outcome.ok and outcome.value is not None:
                self._mark_succeeded(record, outcome.value, duration)
            else:
                self._mark_failed(record, outcome.error, duration)

            await self.store.put_job(record)
            if record.status == "failed":
                await self.store.add_to_dlq(record)
                reason = record.failure.reason if record.failure else "unexpected"
                metrics.DLQ_ENQUEUED.labels(reason).inc()
                logger.error(
                    "job.dead_lettered",
                    extra={"job_id": job_id, "reason": reason},
                )

            metrics.JOBS_TOTAL.labels(record.task, record.status).inc()
            metrics.JOB_DURATION.labels(record.task, record.status).observe(duration)
            metrics.JOB_ATTEMPTS.observe(outcome.attempts)
            metrics.DLQ_DEPTH.set(await self.store.dlq_depth())
            self.stats.record_job(record)
            return record
        finally:
            reset_job_id(token)

    async def _attempt(self, request: JobRequest, record: JobRecord) -> JobResult:
        """One provider call plus validation. Raises to trigger a retry."""
        options = request.options
        response = await self.provider.complete(
            LLMRequest(
                task=request.task,
                text=request.text,
                instructions=options.instructions,
                max_output_tokens=(
                    options.max_output_tokens or self.settings.llm_max_output_tokens
                ),
                temperature=(
                    self.settings.llm_temperature
                    if options.temperature is None
                    else options.temperature
                ),
            ),
            job_id=record.job_id,
        )
        output = parse_llm_output(response.text)
        return JobResult.from_output(
            output,
            provider=self.provider.name,
            model=response.model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
        )

    # ------------------------------------------------------------- outcomes
    def _mark_succeeded(
        self, record: JobRecord, result: JobResult, duration: float
    ) -> None:
        record.status = "succeeded"
        record.result = result
        record.failure = None
        metrics.TOKENS_TOTAL.labels(self.provider.name, "input").inc(
            result.input_tokens
        )
        metrics.TOKENS_TOTAL.labels(self.provider.name, "output").inc(
            result.output_tokens
        )
        logger.info(
            "job.succeeded",
            extra={
                "attempts": record.attempts,
                "duration_ms": round(duration * 1000, 2),
                "provider": result.provider,
                "model": result.model,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "key_points": len(result.key_points),
                "entities": len(result.entities),
            },
        )

    def _mark_failed(
        self, record: JobRecord, error: BaseException | None, duration: float
    ) -> None:
        if isinstance(error, ProviderError):
            reason: FailureKind = error.kind
            retryable = error.retryable
            retry_after = error.retry_after
        elif error is not None:
            reason = "unexpected"
            retryable = False
            retry_after = None
        else:  # pragma: no cover - defensive, the executor always sets one
            error = UnexpectedProviderError("job failed without an error")
            reason = error.kind
            retryable = error.retryable
            retry_after = None

        message = (str(error) or error.__class__.__name__)[:500]
        record.status = "failed"
        record.failure = JobFailure(
            reason=reason,
            message=message,
            retryable=retryable,
            attempts=record.attempts,
            retry_after_seconds=retry_after,
        )
        record.first_failed_at = record.updated_at
        logger.error(
            "job.failed",
            extra={
                "attempts": record.attempts,
                "reason": reason,
                "retryable": retryable,
                "duration_ms": round(duration * 1000, 2),
                "error": message[:300],
            },
        )

    def _to_submission(self, record: JobRecord) -> Submission:
        """Render a record, attaching the error envelope for failed jobs."""
        response = JobResponse.from_record(record)
        status_code = 200
        if record.status == "failed":
            status_code = JOB_FAILED_STATUS
            failure = record.failure
            reason = failure.reason if failure else "unexpected"
            response.error = ErrorDetail(
                code="llm_job_failed",
                message=(
                    f"LLM job failed after {record.attempts} attempt(s): {reason}"
                ),
                details={
                    "job_id": record.job_id,
                    "reason": reason,
                    "retryable": bool(failure and failure.retryable),
                    "dead_letter": True,
                },
                correlation_id=record.correlation_id or get_correlation_id(),
            )
        return Submission(
            status_code=status_code,
            body=response.model_dump(mode="json"),
            replayed=False,
            record=record,
        )

    # ---------------------------------------------------------------- hooks
    def _on_attempt(
        self, attempt: int, duration: float, error: BaseException | None
    ) -> None:
        outcome = "ok" if error is None else str(getattr(error, "kind", "unexpected"))
        metrics.ATTEMPTS_TOTAL.labels(self.provider.name, outcome).inc()
        metrics.ATTEMPT_DURATION.labels(self.provider.name, outcome).observe(duration)
        if error is not None:
            logger.warning(
                "llm.attempt_failed",
                extra={
                    "attempt": attempt,
                    "reason": outcome,
                    "duration_ms": round(duration * 1000, 2),
                    "error": str(error)[:300],
                },
            )

    def _on_retry(self, event: RetryEvent, error: BaseException) -> None:
        metrics.RETRIES_TOTAL.labels(event.reason).inc()
        self.stats.record_retry(event.reason)
        logger.warning(
            "llm.retry_scheduled",
            extra={
                "attempt": event.attempt,
                "reason": event.reason,
                "backoff_seconds": round(event.delay, 3),
            },
        )

    def _enforce_limits(self, request: JobRequest) -> None:
        limit = self.settings.max_input_chars
        if len(request.text) > limit:
            raise PayloadTooLarge(
                f"text exceeds the {limit}-character limit",
                details={"limit": limit, "actual": len(request.text)},
            )
