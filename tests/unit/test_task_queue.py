"""Unit tests for TaskQueue, PipelineTask, exponential backoff, and DLQ."""

from pathlib import Path

import pytest

from medtext2kg.queue.task_queue import (
    PipelineTask,
    TaskQueue,
    TaskStatus,
    calculate_backoff,
    is_fatal_error,
)


def test_pipeline_task_initialization():
    task = PipelineTask(document_id="doc-101", raw_text="Patient has fever and cough.")
    assert task.document_id == "doc-101"
    assert task.raw_text == "Patient has fever and cough."
    assert task.status == TaskStatus.PENDING
    assert task.retry_count == 0
    assert task.max_retries == 3
    assert task.task_id.startswith("task-")
    assert task.created_at is not None
    assert task.updated_at is not None


def test_calculate_backoff_exponential_growth():
    b0 = calculate_backoff(0, base_seconds=1.0, jitter_factor=0.0)
    b1 = calculate_backoff(1, base_seconds=1.0, jitter_factor=0.0)
    b2 = calculate_backoff(2, base_seconds=1.0, jitter_factor=0.0)

    assert b0 == 1.0
    assert b1 == 2.0
    assert b2 == 4.0

    # With jitter
    bj = calculate_backoff(2, base_seconds=1.0, jitter_factor=0.5)
    assert 4.0 <= bj <= 6.0


def test_is_fatal_error():
    assert is_fatal_error(ValueError("Schema validation failed for entity")) is True
    assert is_fatal_error("Input clinical text cannot be empty or blank") is True
    assert is_fatal_error("Invalid format: missing root key") is True
    assert is_fatal_error(ConnectionError("Neo4j database connection timed out")) is False
    assert is_fatal_error("ServiceUnavailable: Redis broker busy") is False


def test_task_queue_in_memory_enqueue_dequeue():
    queue = TaskQueue(force_in_memory=True)
    queue.clear()

    task1 = PipelineTask(document_id="doc-1", raw_text="First note")
    task2 = PipelineTask(document_id="doc-2", raw_text="Second note")

    queue.enqueue(task1)
    queue.enqueue(task2)

    assert queue.size() == 2

    dq1 = queue.dequeue(timeout=0)
    assert dq1 is not None
    assert dq1.task_id == task1.task_id
    assert dq1.status == TaskStatus.PROCESSING

    dq2 = queue.dequeue(timeout=0)
    assert dq2 is not None
    assert dq2.task_id == task2.task_id
    assert dq2.status == TaskStatus.PROCESSING

    assert queue.size() == 0
    assert queue.dequeue(timeout=0) is None


def test_task_queue_update_status():
    queue = TaskQueue(force_in_memory=True)
    task = PipelineTask(document_id="doc-status-test", raw_text="Status check note")
    queue.enqueue(task)

    popped = queue.dequeue(timeout=0)
    assert popped is not None

    updated = queue.update_status(popped.task_id, TaskStatus.SUCCESS)
    assert updated.status == TaskStatus.SUCCESS

    retrieved = queue.get_task(popped.task_id)
    assert retrieved is not None
    assert retrieved.status == TaskStatus.SUCCESS


def test_task_queue_transient_retry_and_dlq_escalation(tmp_path: Path):
    dlq_file = tmp_path / "dlq.jsonl"
    queue = TaskQueue(
        force_in_memory=True,
        dlq_file_path=dlq_file,
    )
    task = PipelineTask(
        document_id="doc-retry-test",
        raw_text="Temporary timeout note",
        max_retries=2,
    )
    queue.enqueue(task)

    # First attempt fails (transient error)
    t = queue.dequeue(timeout=0)
    assert t is not None
    retried = queue.handle_failure(t, "Neo4j connection timeout")
    assert retried is True
    assert t.retry_count == 1
    assert t.status == TaskStatus.RETRYING
    assert queue.size() == 1
    assert queue.dlq_size() == 0

    # Second attempt fails (transient error)
    t2 = queue.dequeue(timeout=0)
    assert t2 is not None
    retried2 = queue.handle_failure(t2, "Neo4j connection timeout #2")
    assert retried2 is True
    assert t2.retry_count == 2
    assert t2.status == TaskStatus.RETRYING

    # Third attempt exceeds max_retries=2 -> must divert to DLQ
    t3 = queue.dequeue(timeout=0)
    assert t3 is not None
    retried3 = queue.handle_failure(t3, "Neo4j connection timeout #3")
    assert retried3 is False
    assert t3.status == TaskStatus.FAILED
    assert queue.size() == 0
    assert queue.dlq_size() == 1

    # Check DLQ inspection
    dlq_tasks = queue.get_dlq_tasks()
    assert len(dlq_tasks) == 1
    assert dlq_tasks[0].task_id == task.task_id
    assert "Exceeded max_retries" in dlq_tasks[0].error_trace

    # Verify persistent DLQ file was written
    assert dlq_file.exists()
    content = dlq_file.read_text(encoding="utf-8")
    assert task.task_id in content


def test_task_queue_fatal_error_immediately_routes_to_dlq(tmp_path: Path):
    dlq_file = tmp_path / "fatal_dlq.jsonl"
    queue = TaskQueue(
        force_in_memory=True,
        dlq_file_path=dlq_file,
    )
    task = PipelineTask(document_id="doc-fatal", raw_text="Corrupt payload")
    queue.enqueue(task)

    t = queue.dequeue(timeout=0)
    assert t is not None
    retried = queue.handle_failure(t, ValueError("Fatal schema validation failure"))
    assert retried is False
    assert t.status == TaskStatus.FAILED
    assert queue.dlq_size() == 1
    assert queue.size() == 0


def test_task_queue_dlq_requeue(tmp_path: Path):
    queue = TaskQueue(
        force_in_memory=True,
        dlq_file_path=tmp_path / "requeue.jsonl",
    )
    task = PipelineTask(document_id="doc-requeue", raw_text="Recoverable note")
    queue.enqueue(task)

    t = queue.dequeue(timeout=0)
    assert t is not None
    queue.route_to_dlq(t, "Routing to DLQ for manual inspection")
    assert queue.dlq_size() == 1
    assert queue.size() == 0

    success = queue.requeue_dlq_task(t.task_id)
    assert success is True
    assert queue.dlq_size() == 0
    assert queue.size() == 1

    requeued_task = queue.dequeue(timeout=0)
    assert requeued_task is not None
    assert requeued_task.task_id == t.task_id
    assert requeued_task.retry_count == 0


def test_task_queue_live_redis_if_available():
    """Verify live Redis queue operations if Redis is running."""
    import redis

    try:
        client = redis.Redis(host="localhost", port=6379, socket_timeout=1.0)
        client.ping()
    except Exception:
        pytest.skip("Local Redis container not reachable")

    test_q_key = f"medtext2kg:test:q:{pytest.importorskip('uuid').uuid4().hex[:8]}"
    test_hash_key = f"{test_q_key}:data"
    test_dlq_key = f"{test_q_key}:dlq"

    queue = TaskQueue(
        redis_client=client,
        queue_key=test_q_key,
        tasks_hash_key=test_hash_key,
        dlq_key=test_dlq_key,
    )
    assert queue.is_using_redis is True

    try:
        t = PipelineTask(document_id="live-redis-doc", raw_text="Live Redis note")
        queue.enqueue(t)
        assert queue.size() == 1

        dequeued = queue.dequeue(timeout=1)
        assert dequeued is not None
        assert dequeued.document_id == "live-redis-doc"
        assert queue.size() == 0

        queue.update_status(dequeued.task_id, TaskStatus.SUCCESS)
        retrieved = queue.get_task(dequeued.task_id)
        assert retrieved is not None
        assert retrieved.status == TaskStatus.SUCCESS
    finally:
        queue.clear()
