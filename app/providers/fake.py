"""Deterministic offline provider used for demos, tests and CI.

It performs real extractive work (sentence splitting, regex entity extraction) so
the API returns plausible output, and it can inject failures on demand so the
retry/backoff/DLQ behaviour can be demonstrated without an API key.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import re
from collections import deque
from typing import Literal

from .base import (
    LLMRequest,
    LLMResponse,
    PermanentProviderError,
    ProviderTimeout,
    RateLimitError,
    TransientError,
)

FaultName = Literal["rate_limit", "transient", "timeout", "malformed", "permanent"]

_FAULTS: frozenset[str] = frozenset(
    {"rate_limit", "transient", "timeout", "malformed", "permanent"}
)

#: Public list used by ``POST /_admin/faults`` for validation and docs.
SUPPORTED_FAULTS: tuple[str, ...] = tuple(sorted(_FAULTS))

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_URL = re.compile(r"https?://[^\s<>\"')]+")
_AMOUNT = re.compile(
    r"(?:[$€£]\s?\d[\d,.]*(?:\s?(?:k|m|bn|million|billion))?)", re.IGNORECASE
)
_DATE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2})\b"
)


class FakeProvider:
    """Offline stand-in for a real LLM vendor."""

    name = "fake"

    def __init__(
        self,
        *,
        model: str = "fake-extractive-v1",
        latency_ms: int = 0,
        faults: tuple[str, ...] | list[str] = (),
        seed: int = 1337,
    ) -> None:
        self.model = model
        self._latency_ms = max(latency_ms, 0)
        self._faults: deque[str] = deque(faults)
        self._rng = random.Random(seed)
        self.calls = 0

    # -- control surface (used by /_admin/faults and tests) ----------------
    def set_faults(
        self, faults: list[str] | tuple[str, ...], *, repeat: int = 1
    ) -> None:
        unknown = sorted(set(faults) - _FAULTS)
        if unknown:
            raise ValueError(f"unknown fault(s): {', '.join(unknown)}")
        self._faults = deque(list(faults) * max(repeat, 1))

    def clear_faults(self) -> None:
        self._faults.clear()

    @property
    def fault_plan(self) -> list[str]:
        return list(self._faults)

    def set_latency_ms(self, latency_ms: int) -> None:
        self._latency_ms = max(latency_ms, 0)

    @property
    def latency_ms(self) -> int:
        return self._latency_ms

    def ready(self) -> tuple[bool, str]:
        return True, "fake provider always ready"

    async def aclose(self) -> None:  # nothing to release
        return None

    # -- provider interface ------------------------------------------------
    async def complete(self, request: LLMRequest, *, job_id: str) -> LLMResponse:
        self.calls += 1
        if self._latency_ms:
            await asyncio.sleep(self._latency_ms / 1000)

        fault = self._faults.popleft() if self._faults else None
        if fault == "rate_limit":
            raise RateLimitError(
                "fake provider simulated 429 (rate limit exceeded)",
                retry_after=0.01,
                status_code=429,
            )
        if fault == "transient":
            raise TransientError(
                "fake provider simulated 503 (upstream unavailable)",
                status_code=503,
            )
        if fault == "timeout":
            raise ProviderTimeout("fake provider simulated read timeout")
        if fault == "permanent":
            raise PermanentProviderError(
                "fake provider simulated 400 (invalid_request_error)",
                status_code=400,
            )
        if fault == "malformed":
            return LLMResponse(
                text="I'm sorry, but I can't help with that request.",
                model=self.model,
                input_tokens=self._tokens(request.text),
                output_tokens=12,
            )
        return self._healthy_response(request)

    # -- internals ---------------------------------------------------------
    def _healthy_response(self, request: LLMRequest) -> LLMResponse:
        sentences = [
            s.strip() for s in _SENTENCE_SPLIT.split(request.text.strip()) if s.strip()
        ]
        if not sentences:
            sentences = [request.text.strip()]

        summary = " ".join(sentences[:2])[:400]
        key_points = [s[:220] for s in sentences[:5]] or [summary]
        entities = self._entities(request.text)

        text = json.dumps(
            {
                "summary": summary,
                "key_points": key_points,
                "entities": entities,
            },
            ensure_ascii=False,
        )
        return LLMResponse(
            text=text,
            model=self.model,
            input_tokens=self._tokens(request.text),
            output_tokens=self._tokens(text),
        )

    @staticmethod
    def _tokens(value: str) -> int:
        """Rough token estimate (~4 chars/token), good enough for metrics."""
        return max(1, math.ceil(len(value) / 4))

    def _entities(self, text: str) -> list[dict[str, str]]:
        found: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()

        def add(kind: str, value: str) -> None:
            value = value.strip()
            key = (kind, value.lower())
            if value and key not in seen and len(found) < 10:
                seen.add(key)
                found.append({"type": kind, "value": value})

        for match in _EMAIL.findall(text):
            add("email", match)
        for match in _URL.findall(text):
            add("url", match)
        for match in _DATE.findall(text):
            add("date", match)
        for match in _AMOUNT.findall(text):
            add("amount", match)
        return found
