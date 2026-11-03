"""High-precision latency tracking and system resource profiling for Milestone R4-05.

Provides:
- LatencyTracker: Tracks per-stage pipeline execution latencies (P50, P90, P95, P99) in ns/ms.
- SystemProfiler: Gathers CPU, RAM, Redis memory, and Neo4j throughput metrics.
"""

from __future__ import annotations

import logging
import math
import time
from collections import defaultdict
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import psutil

logger = logging.getLogger(__name__)


def compute_percentiles(durations_ms: list[float]) -> dict[str, float]:
    """Calculate statistical distribution and percentiles (P50, P90, P95, P99) in ms.

    Uses linear interpolation for percentile estimation.
    """
    if not durations_ms:
        return {
            "count": 0,
            "min_ms": 0.0,
            "max_ms": 0.0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p90_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "std_ms": 0.0,
        }

    sorted_vals = sorted(durations_ms)
    n = len(sorted_vals)
    mean_val = sum(sorted_vals) / n
    variance = sum((x - mean_val) ** 2 for x in sorted_vals) / n if n > 1 else 0.0
    std_val = math.sqrt(variance)

    def get_percentile(p: float) -> float:
        if n == 1:
            return sorted_vals[0]
        k = (n - 1) * (p / 100.0)
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return sorted_vals[int(k)]
        d0 = sorted_vals[int(f)] * (c - k)
        d1 = sorted_vals[int(c)] * (k - f)
        return d0 + d1

    return {
        "count": n,
        "min_ms": round(sorted_vals[0], 4),
        "max_ms": round(sorted_vals[-1], 4),
        "mean_ms": round(mean_val, 4),
        "p50_ms": round(get_percentile(50.0), 4),
        "p90_ms": round(get_percentile(90.0), 4),
        "p95_ms": round(get_percentile(95.0), 4),
        "p99_ms": round(get_percentile(99.0), 4),
        "std_ms": round(std_val, 4),
    }


class LatencyTracker:
    """High-precision latency tracker for clinical pipeline stages."""

    def __init__(self) -> None:
        self._records_ns: dict[str, list[int]] = defaultdict(list)

    def record_ns(self, stage: str, duration_ns: int) -> None:
        """Record duration in nanoseconds for a specific pipeline stage."""
        self._records_ns[stage].append(max(0, duration_ns))

    def record_ms(self, stage: str, duration_ms: float) -> None:
        """Record duration in milliseconds for a specific pipeline stage."""
        self._records_ns[stage].append(max(0, int(duration_ms * 1_000_000)))

    def record(self, stage: str, duration_seconds: float) -> None:
        """Record duration in seconds for a specific pipeline stage."""
        self._records_ns[stage].append(max(0, int(duration_seconds * 1_000_000_000)))

    @contextmanager
    def measure_stage(self, stage: str) -> Generator[None, None, None]:
        """Context manager measuring execution latency of a code block in nanoseconds."""
        t0 = time.perf_counter_ns()
        try:
            yield
        finally:
            t1 = time.perf_counter_ns()
            self.record_ns(stage, t1 - t0)

    def get_stage_durations_ms(self, stage: str) -> list[float]:
        """Retrieve all recorded durations for a stage in milliseconds."""
        return [ns / 1_000_000.0 for ns in self._records_ns.get(stage, [])]

    def get_stage_stats(self, stage: str) -> dict[str, float]:
        """Compute latency percentiles and distribution for a specific stage."""
        return compute_percentiles(self.get_stage_durations_ms(stage))

    def get_all_stats(self) -> dict[str, dict[str, float]]:
        """Compute latency percentiles and distribution across all tracked stages."""
        return {stage: self.get_stage_stats(stage) for stage in sorted(self._records_ns.keys())}

    def clear(self) -> None:
        """Reset all recorded latencies."""
        self._records_ns.clear()


class SystemProfiler:
    """Profiles pipeline execution latency and host/database resource consumption."""

    def __init__(
        self,
        latency_tracker: LatencyTracker | None = None,
        redis_client: Any | None = None,
    ) -> None:
        self.tracker = latency_tracker or LatencyTracker()
        self.redis_client = redis_client
        self._process = psutil.Process()

        self._start_time: float | None = None
        self._stop_time: float | None = None
        self._ram_start_mb: float = 0.0
        self._ram_end_mb: float = 0.0
        self._ram_peak_mb: float = 0.0

    def _get_current_ram_mb(self) -> float:
        """Read current process Resident Set Size (RSS) in Megabytes."""
        try:
            return round(self._process.memory_info().rss / (1024 * 1024), 2)
        except Exception:
            return 0.0

    def _get_cpu_percent(self) -> float:
        """Read process CPU utilization percentage."""
        try:
            return round(self._process.cpu_percent(interval=None), 2)
        except Exception:
            return 0.0

    def _get_redis_memory(self) -> str | None:
        """Retrieve Redis memory utilization if client is connected."""
        if self.redis_client is not None:
            try:
                info = self.redis_client.info("memory")
                return str(info.get("used_memory_human", f"{info.get('used_memory', 0)}B"))
            except Exception as exc:
                logger.debug("Failed querying Redis memory: %s", exc)
        return None

    def start_profiling(self) -> None:
        """Begin system profiling and take initial baseline resource readings."""
        self._start_time = time.perf_counter()
        self._stop_time = None
        self._ram_start_mb = self._get_current_ram_mb()
        self._ram_peak_mb = self._ram_start_mb
        self._get_cpu_percent()  # Baseline priming call

    def snapshot(self) -> dict[str, Any]:
        """Capture instantaneous resource snapshot and update peak memory."""
        current_ram = self._get_current_ram_mb()
        if current_ram > self._ram_peak_mb:
            self._ram_peak_mb = current_ram

        return {
            "ram_rss_mb": current_ram,
            "ram_peak_mb": self._ram_peak_mb,
            "cpu_percent": self._get_cpu_percent(),
            "redis_memory": self._get_redis_memory(),
        }

    def stop_profiling(self) -> None:
        """Conclude system profiling and finalize resource readings."""
        self._stop_time = time.perf_counter()
        self._ram_end_mb = self._get_current_ram_mb()
        if self._ram_end_mb > self._ram_peak_mb:
            self._ram_peak_mb = self._ram_end_mb

    def summarize(
        self,
        total_documents: int,
        failed_documents: int = 0,
        skipped_documents: int = 0,
    ) -> dict[str, Any]:
        """Generate comprehensive benchmark performance summary."""
        if self._stop_time is None:
            self.stop_profiling()

        start = self._start_time or time.perf_counter()
        stop = self._stop_time or time.perf_counter()
        duration = max(0.0001, stop - start)

        successful_documents = max(0, total_documents - failed_documents - skipped_documents)
        throughput_sec = total_documents / duration
        throughput_hour = throughput_sec * 3600.0
        success_rate = (successful_documents / total_documents * 100.0) if total_documents else 0.0

        latency_breakdown = self.tracker.get_all_stats()

        return {
            "duration_seconds": round(duration, 4),
            "throughput_docs_per_sec": round(throughput_sec, 2),
            "throughput_docs_per_hour": round(throughput_hour, 2),
            "total_documents": total_documents,
            "successful_documents": successful_documents,
            "skipped_documents": skipped_documents,
            "failed_documents": failed_documents,
            "success_rate_pct": round(success_rate, 2),
            "latency_breakdown_ms": latency_breakdown,
            "system_resources": {
                "ram_start_mb": self._ram_start_mb,
                "ram_end_mb": self._ram_end_mb,
                "ram_peak_mb": self._ram_peak_mb,
                "ram_delta_mb": round(self._ram_end_mb - self._ram_start_mb, 2),
                "cpu_percent": self._get_cpu_percent(),
                "redis_memory": self._get_redis_memory(),
            },
        }
