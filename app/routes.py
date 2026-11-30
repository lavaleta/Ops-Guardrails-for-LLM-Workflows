"""HTTP surface.

Routes stay thin: parse/validate, delegate to :class:`~app.service.JobService`,
render. Every behaviour that matters operationally (retries, idempotency, DLQ)
lives behind the service so it can be unit-tested without ASGI.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, Query, Request, Response, status
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import __version__, metrics
from .dependencies import get_service
from .errors import NotFound
from .models import (
    DLQItem,
    DLQListResponse,
    JobRequest,
    JobResponse,
    StatsResponse,
)
from .providers.fake import SUPPORTED_FAULTS, FakeProvider
from .service import JobService, Submission

router = APIRouter()

DLQ_TAG = "dead-letter queue"
OPS_TAG = "operations"
ADMIN_TAG = "admin (demo)"


def _job_response(submission: Submission) -> JSONResponse:
    """Serialise a submission, flagging idempotent replays."""
    headers = {"Idempotent-Replay": "true"} if submission.replayed else None
    return JSONResponse(
        status_code=submission.status_code,
        content=submission.body,
        headers=headers,
    )


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------
@router.post(
    "/v1/jobs",
    response_model=JobResponse,
    status_code=status.HTTP_200_OK,
    summary="Run an LLM job",
    description=(
        "Runs one job synchronously. Send an `Idempotency-Key` header (or "
        "`idempotency_key` in the body) to make retries safe: the second call "
        "replays the stored response instead of calling the model again. A job "
        "that exhausts its retries still returns a resource, with "
        "`status=failed` and HTTP 502, and is parked in the dead-letter queue."
    ),
    tags=["jobs"],
)
async def create_job(
    payload: JobRequest,
    service: Annotated[JobService, Depends(get_service)],
    idempotency_key: Annotated[
        str | None,
        Header(
            alias="Idempotency-Key",
            description="Client-generated key that makes retries idempotent.",
            max_length=128,
        ),
    ] = None,
) -> Response:
    submission = await service.submit(payload, idempotency_key=idempotency_key)
    return _job_response(submission)


@router.get(
    "/v1/jobs/{job_id}",
    response_model=JobResponse,
    summary="Fetch a job",
    tags=["jobs"],
)
async def get_job(
    job_id: str,
    service: Annotated[JobService, Depends(get_service)],
) -> JobResponse:
    return JobResponse.from_record(await service.get_job(job_id))


# ---------------------------------------------------------------------------
# Dead-letter queue
# ---------------------------------------------------------------------------
class DLQEntryResponse(DLQItem):
    """A dead-letter entry plus the payload needed to understand it."""

    payload: JobRequest


@router.get(
    "/v1/dlq",
    response_model=DLQListResponse,
    summary="List failed jobs, newest first",
    tags=[DLQ_TAG],
)
async def list_dlq(
    service: Annotated[JobService, Depends(get_service)],
    limit: Annotated[int, Query(ge=1, le=200, description="Page size.")] = 50,
    offset: Annotated[int, Query(ge=0, description="Items to skip.")] = 0,
) -> DLQListResponse:
    return await service.list_dlq(limit=limit, offset=offset)


@router.get(
    "/v1/dlq/{job_id}",
    response_model=DLQEntryResponse,
    summary="Inspect a dead-letter entry",
    tags=[DLQ_TAG],
)
async def get_dlq_entry(
    job_id: str,
    service: Annotated[JobService, Depends(get_service)],
) -> DLQEntryResponse:
    job = await service.get_dlq_entry(job_id)
    entry = DLQItem.from_record(job)
    return DLQEntryResponse(**entry.model_dump(), payload=job.payload)


@router.post(
    "/v1/dlq/{job_id}/replay",
    response_model=JobResponse,
    summary="Replay a dead-letter entry",
    description=(
        "Claims the entry (removing it from the queue so two operators cannot "
        "replay the same job twice), re-runs it under the same retry policy and "
        "returns the new job resource. A failure during the replay re-parks the "
        "new attempt with `replay_of` pointing at the original job."
    ),
    tags=[DLQ_TAG],
)
async def replay_dlq_entry(
    job_id: str,
    service: Annotated[JobService, Depends(get_service)],
) -> Response:
    submission = await service.replay(job_id)
    return _job_response(submission)


@router.delete(
    "/v1/dlq/{job_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Discard a dead-letter entry",
    tags=[DLQ_TAG],
)
async def delete_dlq_entry(
    job_id: str,
    service: Annotated[JobService, Depends(get_service)],
) -> Response:
    await service.purge(job_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------
@router.get(
    "/stats",
    response_model=StatsResponse,
    summary="Rolling success rate, retries and latency percentiles",
    tags=[OPS_TAG],
)
async def stats(
    service: Annotated[JobService, Depends(get_service)],
) -> StatsResponse:
    return await service.snapshot()


@router.get("/healthz", summary="Liveness probe", tags=[OPS_TAG])
async def healthz() -> dict[str, Any]:
    """Answers as long as the process is running; never touches dependencies."""
    return {"status": "ok", "version": __version__}


@router.get("/readyz", summary="Readiness probe", tags=[OPS_TAG])
async def readyz(request: Request) -> JSONResponse:
    """Reports whether this replica can actually serve jobs."""
    store = getattr(request.app.state, "store", None)
    provider = getattr(request.app.state, "provider", None)

    if store is None or provider is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "starting", "version": __version__},
        )

    store_ok = await store.ping()
    provider_ok, provider_detail = provider.ready()
    ready = store_ok and provider_ok
    status_code = status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE

    return JSONResponse(
        status_code=status_code,
        content={
            "status": "ready" if ready else "degraded",
            "version": __version__,
            "store": {"backend": store.backend, "ok": store_ok},
            "llm": {
                "provider": provider.name,
                "model": provider.model,
                "ok": provider_ok,
                "detail": provider_detail,
            },
        },
    )


@router.get(
    "/metrics",
    summary="Prometheus exposition",
    include_in_schema=False,
    tags=[OPS_TAG],
)
async def prometheus_metrics(request: Request) -> Response:
    store = getattr(request.app.state, "store", None)
    if store is not None:
        # Re-read on scrape so the gauge is right even when another replica
        # mutates the shared queue.
        metrics.DLQ_DEPTH.set(await store.dlq_depth())
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.get("/", include_in_schema=False)
async def index() -> dict[str, Any]:
    return {
        "service": "ops-guardrails-llm",
        "version": __version__,
        "docs": "/docs",
        "endpoints": {
            "jobs": ["POST /v1/jobs", "GET /v1/jobs/{job_id}"],
            "dlq": [
                "GET /v1/dlq",
                "GET /v1/dlq/{job_id}",
                "POST /v1/dlq/{job_id}/replay",
                "DELETE /v1/dlq/{job_id}",
            ],
            "ops": ["GET /stats", "GET /metrics", "GET /healthz", "GET /readyz"],
        },
    }


# ---------------------------------------------------------------------------
# Demo-only fault injection (fake provider)
# ---------------------------------------------------------------------------
class FaultInjectionRequest(BaseModel):
    """Arrange the next N provider calls to fail (or to be slow)."""

    model_config = ConfigDict(extra="forbid")

    faults: list[str] = Field(
        default_factory=list,
        max_length=32,
        description=(
            f"Sequence of failures to raise. Supported: {', '.join(SUPPORTED_FAULTS)}."
        ),
    )
    repeat: int = Field(
        default=1,
        ge=1,
        le=100,
        description="Repeat the fault sequence this many times.",
    )
    latency_ms: int | None = Field(
        default=None,
        ge=0,
        le=60_000,
        description="Optional artificial latency applied to every call.",
    )

    @field_validator("faults")
    @classmethod
    def _known_faults(cls, value: list[str]) -> list[str]:
        unknown = sorted(set(value) - set(SUPPORTED_FAULTS))
        if unknown:
            raise ValueError(
                f"unknown fault(s): {', '.join(unknown)}; "
                f"supported: {', '.join(SUPPORTED_FAULTS)}"
            )
        return value


class FaultInjectionState(BaseModel):
    provider: str
    enabled: bool
    faults: list[str]
    latency_ms: int


def _fake_provider(request: Request) -> FakeProvider:
    provider = getattr(request.app.state, "provider", None)
    settings = getattr(request.app.state, "settings", None)
    if (
        not isinstance(provider, FakeProvider)
        or settings is None
        or not settings.enable_fault_injection
    ):
        raise NotFound(
            "fault injection is unavailable: it requires LLM_PROVIDER=fake and "
            "ENABLE_FAULT_INJECTION=true"
        )
    return provider


@router.get(
    "/_admin/faults",
    response_model=FaultInjectionState,
    summary="Inspect the pending fault plan",
    tags=[ADMIN_TAG],
)
async def get_faults(request: Request) -> FaultInjectionState:
    provider = _fake_provider(request)
    return FaultInjectionState(
        provider=provider.name,
        enabled=True,
        faults=provider.fault_plan,
        latency_ms=provider.latency_ms,
    )


@router.post(
    "/_admin/faults",
    response_model=FaultInjectionState,
    summary="Arm the fake provider",
    description=(
        "Demo hook. Arm a fault plan, send a job, and watch the retry, "
        "dead-letter and replay paths in the logs and in `/metrics`."
    ),
    tags=[ADMIN_TAG],
)
async def set_faults(
    payload: FaultInjectionRequest, request: Request
) -> FaultInjectionState:
    provider = _fake_provider(request)
    provider.set_faults(payload.faults, repeat=payload.repeat)
    if payload.latency_ms is not None:
        provider.set_latency_ms(payload.latency_ms)
    return FaultInjectionState(
        provider=provider.name,
        enabled=True,
        faults=provider.fault_plan,
        latency_ms=provider.latency_ms,
    )


@router.delete(
    "/_admin/faults",
    response_model=FaultInjectionState,
    summary="Disarm the fake provider",
    tags=[ADMIN_TAG],
)
async def clear_faults(request: Request) -> FaultInjectionState:
    provider = _fake_provider(request)
    provider.clear_faults()
    provider.set_latency_ms(0)
    return FaultInjectionState(
        provider=provider.name,
        enabled=True,
        faults=provider.fault_plan,
        latency_ms=provider.latency_ms,
    )
