"""Task Queue and Asynchronous Processing Architecture for Milestone R4-03.

Provides:
- Task Schema with lifecycle states: PENDING, PROCESSING, SUCCESS, FAILED, RETRYING.
- Redis-backed task queue with in-memory fallback for offline/isolated execution.
- Exponential backoff with jitter retry mechanism for transient system/database failures.
- Dead-Letter Queue (DLQ) with dual storage (Redis and local persistent JSONL).
"""

from __future__ import annotations

import logging
import random
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from medtext2kg.config import get_settings

logger = logging.getLogger(__name__)

DEFAULT_DLQ_FILE = Path("data/dlq/failed_tasks.jsonl")


class TaskStatus(str, Enum):
    """Lifecycle states of a clinical pipeline task."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    RETRYING = "RETRYING"


class PipelineTask(BaseModel):
    """Structured representation of a document ingestion pipeline task."""

    task_id: str = Field(default_factory=lambda: f"task-{uuid4().hex[:12]}")
    document_id: str = Field(..., description="Unique clinical document identifier")
    raw_text: str = Field(..., description="Raw clinical text payload")
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    retry_count: int = Field(default=0, ge=0)
    max_retries: int = Field(default=3, ge=0)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    error_trace: str | None = Field(default=None, description="Latest failure trace or explanation")
    metadata: dict[str, Any] = Field(default_factory=dict)

    def mark_updated(self) -> None:
        self.updated_at = datetime.now(timezone.utc).isoformat()


def calculate_backoff(
    retry_count: int,
    base_seconds: float = 0.5,
    max_seconds: float = 30.0,
    jitter_factor: float = 0.5,
) -> float:
    """Calculate exponential backoff duration with randomized jitter.

    Formula:
        t = min(base * (2 ** retry_count), max_seconds)
        jitter = random.uniform(0, jitter_factor * t)
        total = t + jitter
    """
    exp_backoff = min(base_seconds * (2**retry_count), max_seconds)
    if jitter_factor <= 0.0:
        return float(exp_backoff)
    jitter = random.uniform(0.0, jitter_factor * exp_backoff)
    return exp_backoff + jitter


def is_fatal_error(error: Exception | str) -> bool:
    """Classify whether an error is unrecoverable (fatal) or transient.

    Fatal errors skip retries and immediately divert to the Dead-Letter Queue.
    """
    err_str = str(error).lower()
    fatal_indicators = [
        "schema validation",
        "valueerror",
        "typeerror",
        "unsupported",
        "empty or blank",
        "corrupt",
        "invalid format",
        "jsondecodeerror",
    ]
    return any(indicator in err_str for indicator in fatal_indicators)


class TaskQueue:
    """Production Redis-backed task queue with in-memory fallback for testing."""

    def __init__(
        self,
        redis_client: Any | None = None,
        *,
        queue_key: str = "medtext2kg:queue:tasks",
        tasks_hash_key: str = "medtext2kg:queue:task_data",
        dlq_key: str = "medtext2kg:queue:dlq",
        dlq_file_path: Path | str | None = DEFAULT_DLQ_FILE,
        in_memory_fallback: bool = True,
        force_in_memory: bool = False,
    ) -> None:
        self.queue_key = queue_key
        self.tasks_hash_key = tasks_hash_key
        self.dlq_key = dlq_key
        self.dlq_file_path = Path(dlq_file_path) if dlq_file_path else None
        self.in_memory_fallback = in_memory_fallback
        self.force_in_memory = force_in_memory

        self._redis = redis_client
        self._is_redis_active = False

        # In-memory fallback structures
        self._mem_queue: list[str] = []
        self._mem_tasks: dict[str, PipelineTask] = {}
        self._mem_dlq: list[str] = []

        if not self.force_in_memory:
            self._init_connection()

    def _init_connection(self) -> None:
        if self._redis is not None:
            try:
                self._redis.ping()
                self._is_redis_active = True
                logger.info("TaskQueue initialized with provided Redis client.")
                return
            except Exception as exc:
                logger.warning("Provided Redis client failed ping: %s", exc)

        # Attempt connection via settings
        try:
            import redis

            settings = get_settings()
            client = redis.Redis(
                host=settings.redis_host,
                port=settings.redis_port,
                db=settings.redis_db,
                socket_timeout=2.0,
            )
            client.ping()
            self._redis = client
            self._is_redis_active = True
            logger.info(
                "TaskQueue connected to Redis at %s:%s",
                settings.redis_host,
                settings.redis_port,
            )
        except Exception as exc:
            if self.in_memory_fallback:
                self._is_redis_active = False
                logger.warning(
                    "Redis unavailable (%s). Falling back to in-memory TaskQueue.", exc
                )
            else:
                raise

    @property
    def is_using_redis(self) -> bool:
        return self._is_redis_active

    def enqueue(self, task: PipelineTask) -> str:
        """Enqueue a new task for processing."""
        task.status = TaskStatus.PENDING
        task.mark_updated()

        if self._is_redis_active and self._redis is not None:
            serialized = task.model_dump_json()
            self._redis.hset(self.tasks_hash_key, task.task_id, serialized)
            self._redis.lpush(self.queue_key, task.task_id)
        else:
            self._mem_tasks[task.task_id] = task.model_copy(deep=True)
            self._mem_queue.append(task.task_id)

        return task.task_id

    def dequeue(self, timeout: int = 1) -> PipelineTask | None:
        """Dequeue the next available task and transition its status to PROCESSING."""
        task_id: str | None = None

        if self._is_redis_active and self._redis is not None:
            # RPOP or BRPOP for FIFO order
            if timeout > 0:
                item = self._redis.brpop(self.queue_key, timeout=timeout)
                if item:
                    _, raw_id = item
                    task_id = raw_id.decode("utf-8") if isinstance(raw_id, bytes) else str(raw_id)
            else:
                raw_id = self._redis.rpop(self.queue_key)
                if raw_id:
                    task_id = raw_id.decode("utf-8") if isinstance(raw_id, bytes) else str(raw_id)
        else:
            if self._mem_queue:
                task_id = self._mem_queue.pop(0)

        if not task_id:
            return None

        task = self.get_task(task_id)
        if task:
            task.status = TaskStatus.PROCESSING
            task.mark_updated()
            self._save_task(task)
        return task

    def get_task(self, task_id: str) -> PipelineTask | None:
        """Retrieve task by ID."""
        if self._is_redis_active and self._redis is not None:
            raw = self._redis.hget(self.tasks_hash_key, task_id)
            if not raw:
                return None
            decoded = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            return PipelineTask.model_validate_json(decoded)
        return self._mem_tasks.get(task_id)

    def _save_task(self, task: PipelineTask) -> None:
        """Persist task updates in storage."""
        if self._is_redis_active and self._redis is not None:
            self._redis.hset(self.tasks_hash_key, task.task_id, task.model_dump_json())
        else:
            self._mem_tasks[task.task_id] = task.model_copy(deep=True)

    def update_status(
        self,
        task_id: str,
        status: TaskStatus,
        error_trace: str | None = None,
    ) -> PipelineTask:
        """Update task status and error trace."""
        task = self.get_task(task_id)
        if not task:
            raise KeyError(f"Task with id {task_id!r} not found")
        task.status = status
        if error_trace is not None:
            task.error_trace = error_trace
        task.mark_updated()
        self._save_task(task)
        return task

    def handle_failure(
        self,
        task: PipelineTask,
        error: Exception | str,
        *,
        force_dlq: bool = False,
    ) -> bool:
        """Handle task execution failure with retry or routing to Dead-Letter Queue (DLQ).

        Returns:
            bool: True if the task was re-queued for retry, False if routed to DLQ.
        """
        err_msg = str(error)
        task.error_trace = err_msg

        if force_dlq or is_fatal_error(error) or task.retry_count >= task.max_retries:
            reason = (
                f"Exceeded max_retries ({task.retry_count}/{task.max_retries})"
                if task.retry_count >= task.max_retries
                else f"Fatal unrecoverable error: {err_msg}"
            )
            self.route_to_dlq(task, reason=reason)
            return False

        # Transient error eligible for exponential backoff retry
        task.retry_count += 1
        task.status = TaskStatus.RETRYING
        backoff_sec = calculate_backoff(task.retry_count)
        task.metadata["next_retry_backoff_sec"] = backoff_sec
        task.mark_updated()
        self._save_task(task)

        # In production backoff might delay via sorted set; for queue we re-enqueue
        if self._is_redis_active and self._redis is not None:
            self._redis.lpush(self.queue_key, task.task_id)
        else:
            self._mem_queue.append(task.task_id)

        logger.info(
            "Task %s scheduled for retry %d/%d (backoff: %.2fs)",
            task.task_id,
            task.retry_count,
            task.max_retries,
            backoff_sec,
        )
        return True

    def route_to_dlq(self, task: PipelineTask, reason: str) -> None:
        """Route failed task to Dead-Letter Queue in Redis and append to persistent file."""
        task.status = TaskStatus.FAILED
        task.error_trace = f"{task.error_trace or ''}\nDLQ Reason: {reason}".strip()
        task.mark_updated()
        self._save_task(task)

        # Store in Redis DLQ list
        if self._is_redis_active and self._redis is not None:
            self._redis.lpush(self.dlq_key, task.task_id)
        else:
            self._mem_dlq.append(task.task_id)

        # Append to persistent JSONL file
        if self.dlq_file_path:
            try:
                self.dlq_file_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.dlq_file_path, "a", encoding="utf-8") as f:
                    f.write(task.model_dump_json() + "\n")
            except Exception as exc:
                logger.error("Failed writing task %s to DLQ file: %s", task.task_id, exc)

        logger.warning("Task %s routed to Dead-Letter Queue. Reason: %s", task.task_id, reason)

    def get_dlq_tasks(self, limit: int = 50) -> list[PipelineTask]:
        """Fetch tasks currently residing in the Dead-Letter Queue."""
        tasks: list[PipelineTask] = []
        if self._is_redis_active and self._redis is not None:
            ids = self._redis.lrange(self.dlq_key, 0, limit - 1)
            for raw_id in ids:
                tid = raw_id.decode("utf-8") if isinstance(raw_id, bytes) else str(raw_id)
                t = self.get_task(tid)
                if t:
                    tasks.append(t)
        else:
            for tid in self._mem_dlq[:limit]:
                t = self.get_task(tid)
                if t:
                    tasks.append(t)
        return tasks

    def requeue_dlq_task(self, task_id: str) -> bool:
        """Replay/re-queue a failed task from the Dead-Letter Queue."""
        task = self.get_task(task_id)
        if not task or task.status != TaskStatus.FAILED:
            return False

        # Reset retry counter and update status
        task.retry_count = 0
        task.status = TaskStatus.PENDING
        task.error_trace = None
        task.mark_updated()
        self._save_task(task)

        if self._is_redis_active and self._redis is not None:
            self._redis.lrem(self.dlq_key, 0, task_id)
            self._redis.lpush(self.queue_key, task_id)
        else:
            if task_id in self._mem_dlq:
                self._mem_dlq.remove(task_id)
            self._mem_queue.append(task_id)

        logger.info("Task %s successfully requeued from DLQ.", task_id)
        return True

    def size(self) -> int:
        """Get pending queue length."""
        if self._is_redis_active and self._redis is not None:
            return int(self._redis.llen(self.queue_key))
        return len(self._mem_queue)

    def dlq_size(self) -> int:
        """Get Dead-Letter Queue length."""
        if self._is_redis_active and self._redis is not None:
            return int(self._redis.llen(self.dlq_key))
        return len(self._mem_dlq)

    def clear(self) -> None:
        """Clear queue and DLQ data (useful for testing)."""
        if self._is_redis_active and self._redis is not None:
            self._redis.delete(self.queue_key, self.tasks_hash_key, self.dlq_key)
        self._mem_queue.clear()
        self._mem_tasks.clear()
        self._mem_dlq.clear()
