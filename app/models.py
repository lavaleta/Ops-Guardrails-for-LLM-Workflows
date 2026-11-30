"""Domain models: the request, the job lifecycle, and the API documents."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

TaskName = Literal["summarize", "extract"]
JobStatus = Literal["running", "succeeded", "failed"]
FailureKind = Literal[
    "rate_limit",
    "transient",
    "timeout",
    "malformed_response",
    "permanent",
    "unexpected",
]

PREVIEW_CHARS = 180


def utcnow() -> datetime:
    return datetime.now(UTC)


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------
class JobOptions(BaseModel):
    """Per-request overrides of the provider defaults."""

    model_config = ConfigDict(extra="forbid")

    max_output_tokens: int | None = Field(default=None, ge=16, le=8192)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    instructions: str | None = Field(
        default=None,
        max_length=2_000,
        description="Free-form steering appended to the task prompt.",
    )


class JobRequest(BaseModel):
    """A single LLM job."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    task: TaskName = Field(default="summarize", description="What to do with the text.")
    text: str = Field(
        min_length=1, max_length=20_000, description="Payload to process."
    )
    options: JobOptions = Field(default_factory=JobOptions)
    idempotency_key: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Alternative to the Idempotency-Key header.",
    )
    metadata: dict[str, str] = Field(
        default_factory=dict,
        description="Opaque labels echoed back on the job (tenant, trace, ...).",
    )

    @field_validator("text")
    @classmethod
    def _reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


# ---------------------------------------------------------------------------
# LLM output
# ---------------------------------------------------------------------------
class Entity(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: str = Field(default="mention", max_length=64)
    value: str = Field(min_length=1, max_length=256)


class LLMOutput(BaseModel):
    """Validated shape of what the model must return."""

    model_config = ConfigDict(extra="ignore")

    summary: str = Field(min_length=1, max_length=4_000)
    key_points: list[str] = Field(default_factory=list, max_length=20)
    entities: list[Entity] = Field(default_factory=list, max_length=50)

    @field_validator("summary", "key_points")
    @classmethod
    def _strip(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                raise ValueError("must not be blank")
            return stripped
        return [item.strip() for item in value if item and item.strip()]


class JobResult(BaseModel):
    """Enriched LLM output plus provider telemetry."""

    summary: str
    key_points: list[str] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0

    @classmethod
    def from_output(
        cls,
        output: LLMOutput,
        *,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> JobResult:
        return cls(
            summary=output.summary,
            key_points=output.key_points,
            entities=output.entities,
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


class JobFailure(BaseModel):
    """Why a job ended up in the dead-letter queue."""

    reason: FailureKind
    message: str
    retryable: bool
    attempts: int
    retry_after_seconds: float | None = None
    occurred_at: datetime = Field(default_factory=utcnow)


# ---------------------------------------------------------------------------
# Stored records
# ---------------------------------------------------------------------------
class JobRecord(BaseModel):
    """Everything needed to render a job and to replay it later.

    The payload is stored inline so a DLQ entry is self-sufficient. A larger
    system would keep the payload in object storage and store a reference.
    """

    job_id: str
    task: TaskName
    status: JobStatus = "running"
    payload: JobRequest
    correlation_id: str | None = None
    attempts: int = 0
    result: JobResult | None = None
    failure: JobFailure | None = None
    replay_of: str | None = None
    replay_count: int = 0
    first_failed_at: datetime | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)

    @property
    def duration_seconds(self) -> float:
        return max((self.updated_at - self.created_at).total_seconds(), 0.0)

    @property
    def text_preview(self) -> str:
        text = " ".join(self.payload.text.split())
        return text[:PREVIEW_CHARS] + ("…" if len(text) > PREVIEW_CHARS else "")


# ---------------------------------------------------------------------------
# API documents
# ---------------------------------------------------------------------------
class ErrorDetail(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    correlation_id: str | None = None


class JobResponse(BaseModel):
    """Job resource returned by ``POST /v1/jobs`` and friends."""

    job_id: str
    status: JobStatus
    task: TaskName
    attempts: int
    replayed: bool = False
    replay_of: str | None = None
    replay_count: int = 0
    created_at: datetime
    updated_at: datetime
    result: JobResult | None = None
    failure: JobFailure | None = None
    metadata: dict[str, str] = Field(default_factory=dict)
    correlation_id: str | None = None
    error: ErrorDetail | None = None

    @classmethod
    def from_record(cls, record: JobRecord, *, replayed: bool = False) -> JobResponse:
        return cls(
            job_id=record.job_id,
            status=record.status,
            task=record.task,
            attempts=record.attempts,
            replayed=replayed,
            replay_of=record.replay_of,
            replay_count=record.replay_count,
            created_at=record.created_at,
            updated_at=record.updated_at,
            result=record.result,
            failure=record.failure,
            metadata=record.payload.metadata,
            correlation_id=record.correlation_id,
        )


class DLQItem(BaseModel):
    job_id: str
    task: TaskName
    reason: str
    message: str
    retryable: bool
    attempts: int
    replay_count: int
    replay_of: str | None = None
    correlation_id: str | None = None
    first_failed_at: datetime | None = None
    last_attempt_at: datetime
    text_preview: str

    @classmethod
    def from_record(cls, record: JobRecord) -> DLQItem:
        failure = record.failure
        return cls(
            job_id=record.job_id,
            task=record.task,
            reason=failure.reason if failure else "unknown",
            message=failure.message if failure else "",
            retryable=failure.retryable if failure else False,
            attempts=record.attempts,
            replay_count=record.replay_count,
            replay_of=record.replay_of,
            correlation_id=record.correlation_id,
            first_failed_at=record.first_failed_at,
            last_attempt_at=record.updated_at,
            text_preview=record.text_preview,
        )


class DLQListResponse(BaseModel):
    depth: int
    returned: int
    limit: int
    offset: int
    items: list[DLQItem]


class LatencyStats(BaseModel):
    count: int
    avg_ms: float | None = None
    p50_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None
    max_ms: float | None = None


class JobStats(BaseModel):
    total: int
    succeeded: int
    failed: int
    success_rate: float | None = None
    retries: int = 0
    retries_by_reason: dict[str, int] = Field(default_factory=dict)


class DLQStats(BaseModel):
    depth: int


class StatsResponse(BaseModel):
    """Human/dashboard friendly snapshot (Prometheus scrapes ``/metrics``)."""

    window: int
    jobs: JobStats
    latency: LatencyStats
    dlq: DLQStats
