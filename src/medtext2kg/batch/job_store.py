"""Redis-backed, process-independent batch telemetry."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import redis
from pydantic import BaseModel, Field

from medtext2kg.common.status import JobStatus, TelemetryLogLevel
from medtext2kg.config import get_settings

KEY_PREFIX = "medtext2kg:batch:job:"
OWNER_PREFIX = "medtext2kg:batch:owner:"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class BatchTelemetryLog(BaseModel):
    timestamp: str
    message: str
    level: TelemetryLogLevel = TelemetryLogLevel.INFO


class BatchTelemetry(BaseModel):
    job_id: str
    tenant_id: str
    status: JobStatus = JobStatus.PENDING
    filename: str | None = None
    total_docs: int = Field(default=0, description="Document count in the submitted batch.")
    processed_docs: int = Field(default=0, description="Documents that finished processing.")
    failed_docs: int = Field(default=0, description="Documents that failed processing.")
    committed_docs: int = Field(default=0, description="Documents with committed entities.")
    quarantined_docs: int = Field(
        default=0, description="Documents containing one or more quarantined entities."
    )
    committed_entities: int = Field(
        default=0, description="Entity count committed to the main graph."
    )
    quarantined_entities: int = Field(default=0, description="Entity count routed to quarantine.")
    success_count: int = Field(
        default=0, description="Backward-compatible alias measured in documents."
    )
    quarantine_count: int = Field(
        default=0, description="Backward-compatible alias measured in documents."
    )
    error_count: int = Field(
        default=0, description="Backward-compatible alias measured in documents."
    )
    speed_docs_per_sec: float = 0.0
    progress_percent: float = 0.0
    duration_seconds: float = 0.0
    logs: list[BatchTelemetryLog] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    started_at: str | None = None
    completed_at: str | None = None
    last_heartbeat: str = Field(default_factory=utc_now_iso)
    owner_id: str | None = None


class BatchJobStore:
    def __init__(
        self, *, client: redis.Redis | None = None, ttl_seconds: int | None = None
    ) -> None:
        settings = get_settings()
        self._ttl = ttl_seconds or settings.batch_job_ttl_seconds
        self._max_logs = settings.batch_max_log_lines
        self._client = (
            client
            if client is not None
            else redis.Redis.from_url(
                settings.redis_url,
                socket_timeout=2.0,
                socket_connect_timeout=2.0,
                decode_responses=True,
            )
        )
        self._client.ping()
        self.owner_id = uuid4().hex
        self._stop = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None

    @property
    def is_using_redis(self) -> bool:
        return True

    @property
    def ttl_seconds(self) -> int:
        return self._ttl

    @staticmethod
    def _key(job_id: str) -> str:
        return f"{KEY_PREFIX}{job_id}"

    def start(self) -> None:
        if self._heartbeat_thread is not None:
            return
        self._client.set(f"{OWNER_PREFIX}{self.owner_id}", "alive", ex=30)
        self._stop.clear()

        def heartbeat() -> None:
            while not self._stop.wait(10):
                try:
                    self._client.set(f"{OWNER_PREFIX}{self.owner_id}", "alive", ex=30)
                    self.mark_interrupted_jobs_failed()
                except redis.RedisError:
                    continue

        self._heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
        self._heartbeat_thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join(timeout=5)
            self._heartbeat_thread = None
        self._client.delete(f"{OWNER_PREFIX}{self.owner_id}")
        self._client.close()

    def create(self, telemetry: BatchTelemetry) -> BatchTelemetry:
        self.start()
        telemetry = telemetry.model_copy(update={"owner_id": self.owner_id})
        if not self._client.set(
            self._key(telemetry.job_id), telemetry.model_dump_json(), ex=self._ttl, nx=True
        ):
            raise ValueError("Batch job already exists")
        return telemetry

    def get(self, job_id: str) -> BatchTelemetry | None:
        raw = self._client.get(self._key(job_id))
        return BatchTelemetry.model_validate_json(raw) if raw is not None else None

    def exists(self, job_id: str) -> bool:
        return bool(self._client.exists(self._key(job_id)))

    def _mutate(self, job_id: str, transform) -> BatchTelemetry | None:
        key = self._key(job_id)
        with self._client.pipeline() as pipe:
            for _ in range(100):
                try:
                    pipe.watch(key)
                    raw = pipe.get(key)
                    if raw is None:
                        pipe.unwatch()
                        return None
                    current = BatchTelemetry.model_validate_json(raw)
                    updated = transform(current)
                    if updated is None:
                        pipe.unwatch()
                        return None
                    pipe.multi()
                    pipe.set(key, updated.model_dump_json(), ex=self._ttl)
                    pipe.execute()
                    return updated
                except redis.WatchError:
                    continue
        raise redis.RedisError("Batch update contention exceeded its retry limit")

    def update(self, job_id: str, **fields: Any) -> BatchTelemetry | None:
        fields.setdefault("last_heartbeat", utc_now_iso())
        if "logs" in fields:
            fields["logs"] = fields["logs"][-self._max_logs :]
        if "errors" in fields:
            fields["errors"] = fields["errors"][-20:]
        return self._mutate(
            job_id,
            lambda current: BatchTelemetry.model_validate({**current.model_dump(), **fields}),
        )

    def append_log(
        self, job_id: str, message: str, level: TelemetryLogLevel | str = TelemetryLogLevel.INFO
    ) -> None:
        entry = BatchTelemetryLog(timestamp=utc_now_iso(), message=message, level=level)
        self._mutate(
            job_id,
            lambda current: current.model_copy(
                update={"logs": [*current.logs, entry][-self._max_logs :]}
            ),
        )

    def list_job_ids(self, tenant_id: str | None = None, limit: int | None = 50) -> list[str]:
        jobs = []
        for key in self._client.scan_iter(match=f"{KEY_PREFIX}*", count=200):
            if isinstance(key, bytes):
                key = key.decode()
            job_id = key.removeprefix(KEY_PREFIX)
            job = self.get(job_id)
            if job is not None and (tenant_id is None or job.tenant_id == tenant_id):
                jobs.append(job)
        jobs.sort(key=lambda job: (job.created_at, job.job_id), reverse=True)
        return [job.job_id for job in (jobs if limit is None else jobs[:limit])]

    def mark_interrupted_jobs_failed(self) -> int:
        count = 0
        for job_id in self.list_job_ids(limit=None):

            def recover(job: BatchTelemetry) -> BatchTelemetry | None:
                if job.status not in (JobStatus.PENDING, JobStatus.RUNNING):
                    return None
                if job.owner_id and self._client.exists(f"{OWNER_PREFIX}{job.owner_id}"):
                    return None
                return job.model_copy(
                    update={
                        "status": JobStatus.UNKNOWN,
                        "completed_at": utc_now_iso(),
                        "logs": [
                            *job.logs,
                            BatchTelemetryLog(
                                timestamp=utc_now_iso(),
                                message="Worker ownership expired; final state is UNKNOWN.",
                                level=TelemetryLogLevel.WARN,
                            ),
                        ][-self._max_logs :],
                    }
                )

            if self._mutate(job_id, recover) is not None:
                count += 1
        return count


_store_singleton: BatchJobStore | None = None
_store_lock = threading.Lock()


def get_job_store() -> BatchJobStore:
    global _store_singleton
    with _store_lock:
        if _store_singleton is None:
            _store_singleton = BatchJobStore()
        return _store_singleton


def reset_job_store() -> None:
    global _store_singleton
    with _store_lock:
        if _store_singleton is not None:
            _store_singleton.close()
        _store_singleton = None
