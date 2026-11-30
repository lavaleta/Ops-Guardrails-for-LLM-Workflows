"""The fake provider: real extractive output plus scripted outages."""

from __future__ import annotations

import time

import pytest
from app.parsing import parse_llm_output
from app.providers.base import (
    LLMRequest,
    MalformedResponseError,
    PermanentProviderError,
    ProviderTimeout,
    RateLimitError,
    TransientError,
)
from app.providers.fake import SUPPORTED_FAULTS, FakeProvider

TEXT = (
    "Acme Corp reported revenue of $4.2 million in Q1. "
    "Contact jane.doe@acme.com or visit https://acme.example/report. "
    "The filing was published on 2024-03-14."
)


def request(text: str = TEXT) -> LLMRequest:
    return LLMRequest(task="summarize", text=text)


async def test_healthy_output_is_valid_and_extractive() -> None:
    provider = FakeProvider()

    response = await provider.complete(request(), job_id="job_test")
    output = parse_llm_output(response.text)

    assert output.summary
    assert output.key_points
    assert response.model == "fake-extractive-v1"
    assert response.input_tokens > 0
    assert response.output_tokens > 0

    kinds = {entity.type for entity in output.entities}
    assert {"email", "url", "date", "amount"} <= kinds


async def test_output_is_deterministic() -> None:
    provider = FakeProvider()

    first = await provider.complete(request(), job_id="job_a")
    second = await provider.complete(request(), job_id="job_b")

    assert first.text == second.text
    assert provider.calls == 2


async def test_fault_plan_is_consumed_in_order() -> None:
    provider = FakeProvider(faults=["transient", "transient"])
    provider.set_faults(["rate_limit"])

    with pytest.raises(RateLimitError):
        await provider.complete(request(), job_id="job_test")

    # The plan is now empty, so the next call is healthy.
    response = await provider.complete(request(), job_id="job_test")
    assert parse_llm_output(response.text).summary


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("rate_limit", RateLimitError),
        ("transient", TransientError),
        ("timeout", ProviderTimeout),
        ("permanent", PermanentProviderError),
    ],
)
async def test_faults_map_onto_the_error_taxonomy(
    fault: str, error: type[Exception]
) -> None:
    provider = FakeProvider(faults=[fault])

    with pytest.raises(error):
        await provider.complete(request(), job_id="job_test")


async def test_rate_limit_advertises_retry_after() -> None:
    provider = FakeProvider(faults=["rate_limit"])

    with pytest.raises(RateLimitError) as caught:
        await provider.complete(request(), job_id="job_test")

    assert caught.value.retry_after is not None
    assert caught.value.retryable is True


async def test_malformed_fault_returns_unparseable_text() -> None:
    provider = FakeProvider(faults=["malformed"])

    response = await provider.complete(request(), job_id="job_test")

    with pytest.raises(MalformedResponseError):
        parse_llm_output(response.text)


def test_repeat_expands_the_fault_plan() -> None:
    provider = FakeProvider()
    provider.set_faults(["transient"], repeat=3)

    assert provider.fault_plan == ["transient", "transient", "transient"]

    provider.clear_faults()
    assert provider.fault_plan == []


def test_unknown_faults_are_rejected() -> None:
    provider = FakeProvider()

    with pytest.raises(ValueError):
        provider.set_faults(["gremlins"])

    assert set(SUPPORTED_FAULTS) == {
        "rate_limit",
        "transient",
        "timeout",
        "malformed",
        "permanent",
    }


async def test_latency_is_applied() -> None:
    provider = FakeProvider(latency_ms=50)

    started = time.perf_counter()
    await provider.complete(request(), job_id="job_test")
    elapsed = time.perf_counter() - started

    assert elapsed >= 0.045
    assert provider.latency_ms == 50

    provider.set_latency_ms(-10)  # clamped, never negative
    assert provider.latency_ms == 0


async def test_ready_and_aclose_are_no_ops() -> None:
    provider = FakeProvider()

    assert provider.ready() == (True, "fake provider always ready")
    assert await provider.aclose() is None
