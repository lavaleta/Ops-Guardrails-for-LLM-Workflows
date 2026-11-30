"""Shared HTTP plumbing for the vendor adapters.

Keeping status classification in one place is what makes the retry policy
provider-independent: 429 -> ``RateLimitError``, 5xx/408/409 -> ``TransientError``,
everything else 4xx -> ``PermanentProviderError``.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from .base import (
    PermanentProviderError,
    ProviderTimeout,
    RateLimitError,
    TransientError,
)


def parse_retry_after(value: str | None) -> float | None:
    """Parse ``Retry-After`` as delta-seconds or an HTTP-date."""
    if not value:
        return None
    try:
        return max(float(value), 0.0)
    except ValueError:
        pass
    try:
        moment = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return max((moment - datetime.now(UTC)).total_seconds(), 0.0)


def _snippet(response: httpx.Response, limit: int = 400) -> str:
    try:
        body = " ".join(response.text.split())
    except Exception:  # decoding must never mask the HTTP error
        return f"<{len(response.content)} bytes>"
    return body[:limit] + ("…" if len(body) > limit else "")


def raise_for_status(response: httpx.Response, *, provider: str) -> None:
    """Map an error response onto the provider error taxonomy."""
    status = response.status_code
    if status < 400:
        return

    retry_after = parse_retry_after(response.headers.get("retry-after"))
    detail = _snippet(response)

    if status == 429:
        raise RateLimitError(
            f"{provider} rate limited the request (429): {detail}",
            retry_after=retry_after,
            status_code=status,
        )
    if status in (408, 409, 425) or status >= 500:
        raise TransientError(
            f"{provider} upstream error ({status}): {detail}",
            retry_after=retry_after,
            status_code=status,
        )
    raise PermanentProviderError(
        f"{provider} rejected the request ({status}): {detail}",
        status_code=status,
    )


async def post_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    provider: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """POST JSON and return the decoded envelope, translating failures."""
    try:
        response = await client.post(url, json=payload, headers=headers)
    except httpx.TimeoutException as exc:
        # Ambiguous outcome: the provider may have processed it. The job ID is
        # sent as Idempotency-Key so the retry cannot double-charge.
        raise ProviderTimeout(f"{provider} request timed out: {exc!r}") from exc
    except httpx.HTTPError as exc:
        raise TransientError(f"{provider} transport error: {exc!r}") from exc

    raise_for_status(response, provider=provider)

    try:
        data = response.json()
    except ValueError as exc:
        snippet = _snippet(response, 120)
        raise TransientError(
            f"{provider} returned a non-JSON response envelope: {snippet}"
        ) from exc
    if not isinstance(data, dict):
        raise TransientError(f"{provider} returned an unexpected response envelope")
    return data


async def with_timeout(coro: Any, seconds: float) -> Any:
    """Small helper used by the fake provider to simulate slow upstreams."""
    return await asyncio.wait_for(coro, timeout=seconds)
