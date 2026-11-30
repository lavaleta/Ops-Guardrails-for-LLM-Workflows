"""In-process rolling statistics backing ``/stats``.

Prometheus is the long-term store, but a histogram does not give you a p95
without a scrape and a query. This collector answers the two questions an
operator asks during an incident right away: *what is the success rate* and
*what does p95 look like*, over the last N jobs.
"""

from __future__ import annotations

import math
import threading
from collections import Counter, deque

from . import metrics
from .models import (
    DLQStats,
    JobRecord,
    JobStats,
    LatencyStats,
    StatsResponse,
)


def _percentile(sorted_values: list[float], quantile: float) -> float | None:
    """Nearest-rank percentile (no interpolation, no numpy)."""
    if not sorted_values:
        return None
    rank = max(math.ceil(quantile * len(sorted_values)) - 1, 0)
    return sorted_values[min(rank, len(sorted_values) - 1)]


class StatsCollector:
    """Counters plus a bounded latency window."""

    def __init__(self, window: int = 500) -> None:
        self.window = window
        self._latencies: deque[float] = deque(maxlen=window)
        self._total = 0
        self._succeeded = 0
        self._failed = 0
        self._retries = 0
        self._retry_reasons: Counter[str] = Counter()
        self._lock = threading.Lock()

    def record_retry(self, reason: str) -> None:
        with self._lock:
            self._retries += 1
            self._retry_reasons[reason] += 1

    def record_job(self, record: JobRecord) -> None:
        with self._lock:
            self._total += 1
            if record.status == "succeeded":
                self._succeeded += 1
            elif record.status == "failed":
                self._failed += 1
            self._latencies.append(record.duration_seconds)
            success_rate = self._succeeded / self._total if self._total else None
            p95 = _percentile(sorted(self._latencies), 0.95)

        if success_rate is not None:
            metrics.SUCCESS_RATE.set(success_rate)
        if p95 is not None:
            metrics.LATENCY_P95.set(p95)

    def snapshot(self, *, dlq_depth: int) -> StatsResponse:
        with self._lock:
            total = self._total
            succeeded = self._succeeded
            failed = self._failed
            retries = self._retries
            by_reason = dict(self._retry_reasons)
            latencies = sorted(self._latencies)

        count = len(latencies)
        avg_ms = (sum(latencies) / count * 1000) if count else None
        p50 = _percentile(latencies, 0.50)
        p95 = _percentile(latencies, 0.95)
        p99 = _percentile(latencies, 0.99)

        return StatsResponse(
            window=self.window,
            jobs=JobStats(
                total=total,
                succeeded=succeeded,
                failed=failed,
                success_rate=(succeeded / total) if total else None,
                retries=retries,
                retries_by_reason=by_reason,
            ),
            latency=LatencyStats(
                count=count,
                avg_ms=avg_ms,
                p50_ms=p50 * 1000 if p50 is not None else None,
                p95_ms=p95 * 1000 if p95 is not None else None,
                p99_ms=p99 * 1000 if p99 is not None else None,
                max_ms=max(latencies) * 1000 if latencies else None,
            ),
            dlq=DLQStats(depth=dlq_depth),
        )
