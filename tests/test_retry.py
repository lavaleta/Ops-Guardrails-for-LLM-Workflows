"""Retry policy arithmetic and the retry executor."""

from __future__ import annotations

import random

import pytest
from app.providers.base import (
    PermanentProviderError,
    RateLimitError,
    TransientError,
)
from app.retry import RetryPolicy, run_with_retry


def test_backoff_is_exponential_without_jitter() -> None:
    policy = RetryPolicy(max_attempts=5, base_delay=0.5, max_delay=8.0, jitter=False)

    assert [policy.compute_delay(attempt) for attempt in (1, 2, 3, 4)] == [
        0.5,
        1.0,
        2.0,
        4.0,
    ]


def test_backoff_is_capped_at_max_delay() -> None:
    policy = RetryPolicy(max_attempts=10, base_delay=1.0, max_delay=3.0, jitter=False)

    assert policy.compute_delay(9) == 3.0


def test_jitter_stays_within_equal_jitter_bounds() -> None:
    policy = RetryPolicy(max_attempts=5, base_delay=2.0, max_delay=10.0, jitter=True)
    rng = random.Random(1234)

    delays = [policy.compute_delay(3, rng=rng) for _ in range(200)]

    # Attempt 3 doubles twice: 2s -> 8s, then equal jitter halves the floor.
    assert all(4.0 <= delay <= 8.0 for delay in delays), delays
    # Equal jitter must actually spread, otherwise retries still stampede.
    assert len(set(delays)) > 1


def test_retry_after_wins_but_is_capped() -> None:
    policy = RetryPolicy(max_attempts=4, base_delay=0.5, max_delay=8.0, jitter=True)

    assert policy.compute_delay(1, retry_after=2.5) == 2.5
    assert policy.compute_delay(1, retry_after=3600) == 8.0


async def test_success_on_first_attempt_does_not_sleep() -> None:
    sleeps: list[float] = []

    async def sleep(delay: float) -> None:
        sleeps.append(delay)

    calls: list[int] = []

    async def operation(attempt: int) -> str:
        calls.append(attempt)
        return "ok"

    outcome = await run_with_retry(operation, RetryPolicy(max_attempts=3), sleep=sleep)

    assert outcome.ok is True
    assert outcome.value == "ok"
    assert outcome.attempts == 1
    assert outcome.retries == 0
    assert calls == [1]
    assert sleeps == []


async def test_retryable_errors_are_retried_then_succeed() -> None:
    sleeps: list[float] = []

    async def sleep(delay: float) -> None:
        sleeps.append(delay)

    async def operation(attempt: int) -> str:
        if attempt < 3:
            raise TransientError("503 from upstream")
        return "third time lucky"

    outcome = await run_with_retry(
        operation,
        RetryPolicy(max_attempts=4, base_delay=0.5, max_delay=8.0, jitter=False),
        sleep=sleep,
    )

    assert outcome.ok is True
    assert outcome.attempts == 3
    assert [event.reason for event in outcome.events] == ["transient", "transient"]
    assert [event.delay for event in outcome.events] == [0.5, 1.0]
    assert sleeps == [0.5, 1.0]


async def test_exhausted_budget_returns_the_last_error() -> None:
    async def sleep(_delay: float) -> None:
        return None

    async def operation(_attempt: int) -> str:
        raise RateLimitError("429", retry_after=0.0)

    outcome = await run_with_retry(
        operation, RetryPolicy(max_attempts=3, base_delay=0.0), sleep=sleep
    )

    assert outcome.ok is False
    assert outcome.attempts == 3
    assert isinstance(outcome.error, RateLimitError)
    assert outcome.retries == 2


async def test_permanent_errors_fail_fast() -> None:
    calls: list[int] = []

    async def operation(attempt: int) -> str:
        calls.append(attempt)
        raise PermanentProviderError("400 invalid_request_error")

    outcome = await run_with_retry(operation, RetryPolicy(max_attempts=5))

    assert outcome.ok is False
    assert outcome.attempts == 1
    assert calls == [1]
    assert isinstance(outcome.error, PermanentProviderError)


async def test_hooks_observe_every_attempt_and_retry() -> None:
    attempts: list[tuple[int, bool]] = []
    retries: list[tuple[int, str]] = []

    async def operation(attempt: int) -> str:
        if attempt == 1:
            raise TransientError("boom")
        return "ok"

    outcome = await run_with_retry(
        operation,
        RetryPolicy(max_attempts=3, base_delay=0.0),
        on_attempt=lambda attempt, _duration, error: attempts.append(
            (attempt, error is None)
        ),
        on_retry=lambda event, _exc: retries.append((event.attempt, event.reason)),
    )

    assert outcome.ok is True
    assert attempts == [(1, False), (2, True)]
    assert retries == [(1, "transient")]


async def test_unknown_exceptions_are_not_retried_by_default() -> None:
    async def operation(_attempt: int) -> str:
        raise ValueError("a bug, not an outage")

    outcome = await run_with_retry(operation, RetryPolicy(max_attempts=4))

    assert outcome.attempts == 1
    assert isinstance(outcome.error, ValueError)


async def test_custom_retryable_predicate_is_honoured() -> None:
    async def operation(_attempt: int) -> str:
        raise ValueError("retry me anyway")

    outcome = await run_with_retry(
        operation,
        RetryPolicy(max_attempts=2),
        retryable=lambda exc: isinstance(exc, ValueError),
        sleep=_no_sleep,
    )

    assert outcome.attempts == 2
    assert isinstance(outcome.error, ValueError)


async def _no_sleep(_delay: float) -> None:
    return None


@pytest.mark.parametrize("max_attempts", [0, 1])
async def test_max_attempts_is_clamped_to_at_least_one(max_attempts: int) -> None:
    outcome = await run_with_retry(
        lambda _attempt: _raise_permanent(), RetryPolicy(max_attempts=max_attempts)
    )

    assert outcome.attempts == 1


async def _raise_permanent() -> str:
    raise PermanentProviderError("nope")
