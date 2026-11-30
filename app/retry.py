"""Retry policy and executor.

The policy is intentionally boring: exponential backoff, capped, with equal
jitter, plus respect for the provider's ``Retry-After``. The executor returns an
outcome instead of raising so callers can persist a precise failure record.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any


def _default_retryable(exc: BaseException) -> bool:
    """Only errors that explicitly advertise themselves as retryable."""
    return bool(getattr(exc, "retryable", False))


def _error_reason(exc: BaseException) -> str:
    return str(getattr(exc, "kind", "") or exc.__class__.__name__)


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Exponential backoff parameters."""

    max_attempts: int = 4
    base_delay: float = 0.5
    max_delay: float = 8.0
    jitter: bool = True

    def compute_delay(
        self,
        failed_attempt: int,
        retry_after: float | None = None,
        *,
        rng: random.Random | None = None,
    ) -> float:
        """Seconds to wait before the next attempt.

        ``failed_attempt`` is 1-based (the attempt that just failed). A provider
        supplied ``Retry-After`` wins, capped by ``max_delay`` so a buggy header
        cannot stall a worker for an hour.
        """
        if retry_after is not None and retry_after >= 0:
            return min(float(retry_after), self.max_delay)

        exponent = max(failed_attempt - 1, 0)
        capped = min(self.base_delay * (2**exponent), self.max_delay)
        if not self.jitter or capped <= 0:
            return capped
        # Equal jitter: keeps a floor so a retry storm does not hammer upstream
        # at the same instant, while still spreading clients out.
        generator = rng or random
        return generator.uniform(capped / 2, capped)

    @classmethod
    def from_settings(cls, settings: Any) -> RetryPolicy:
        return cls(
            max_attempts=settings.max_attempts,
            base_delay=settings.backoff_base_seconds,
            max_delay=settings.backoff_max_seconds,
            jitter=settings.backoff_jitter,
        )


@dataclass(frozen=True, slots=True)
class RetryEvent:
    """One scheduled retry."""

    attempt: int
    delay: float
    reason: str
    error: str


@dataclass
class RetryOutcome[T]:
    """Result of :func:`run_with_retry`."""

    value: T | None
    error: BaseException | None
    attempts: int
    duration_seconds: float
    events: list[RetryEvent] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def retries(self) -> int:
        return len(self.events)


AttemptHook = Callable[[int, float, BaseException | None], None]
RetryHook = Callable[[RetryEvent, BaseException], None]


async def run_with_retry[T](
    operation: Callable[[int], Awaitable[T]],
    policy: RetryPolicy,
    *,
    retryable: Callable[[BaseException], bool] | None = None,
    on_attempt: AttemptHook | None = None,
    on_retry: RetryHook | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: random.Random | None = None,
) -> RetryOutcome[T]:
    """Run ``operation`` until it succeeds or the policy gives up."""
    is_retryable = retryable or _default_retryable
    events: list[RetryEvent] = []
    started = time.perf_counter()
    attempt = 0

    while attempt < max(policy.max_attempts, 1):
        attempt += 1
        attempt_started = time.perf_counter()
        try:
            value = await operation(attempt)
        except Exception as exc:  # classified by the policy, never swallowed
            elapsed = time.perf_counter() - attempt_started
            if on_attempt is not None:
                on_attempt(attempt, elapsed, exc)

            exhausted = attempt >= policy.max_attempts
            if exhausted or not is_retryable(exc):
                return RetryOutcome(
                    value=None,
                    error=exc,
                    attempts=attempt,
                    duration_seconds=time.perf_counter() - started,
                    events=events,
                )

            delay = policy.compute_delay(
                attempt, getattr(exc, "retry_after", None), rng=rng
            )
            event = RetryEvent(
                attempt=attempt,
                delay=delay,
                reason=_error_reason(exc),
                error=str(exc),
            )
            events.append(event)
            if on_retry is not None:
                on_retry(event, exc)
            if delay > 0:
                await sleep(delay)
            continue

        if on_attempt is not None:
            on_attempt(attempt, time.perf_counter() - attempt_started, None)

        return RetryOutcome(
            value=value,
            error=None,
            attempts=attempt,
            duration_seconds=time.perf_counter() - started,
            events=events,
        )

    # Unreachable: max_attempts is clamped to at least one iteration.
    raise RuntimeError("retry loop exited without an outcome")
