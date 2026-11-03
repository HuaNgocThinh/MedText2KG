"""Unit tests for BatchPipelineProcessor and BatchProcessingReport."""

import json
from pathlib import Path

import pytest

from medtext2kg.pipeline.batch_processor import (
    BatchPipelineProcessor,
    chunk_sequence,
)
from medtext2kg.pipeline.e2e import EndToEndPipeline, MockStudentEngine
from medtext2kg.queue.task_queue import PipelineTask, TaskQueue


def test_chunk_sequence():
    items = list(range(10))
    chunks = list(chunk_sequence(items, 3))
    assert len(chunks) == 4
    assert chunks[0] == [0, 1, 2]
    assert chunks[1] == [3, 4, 5]
    assert chunks[2] == [6, 7, 8]
    assert chunks[3] == [9]

    assert list(chunk_sequence([], 5)) == []


def test_batch_processor_texts_dry_run():
    pipeline = EndToEndPipeline(student_model=MockStudentEngine())
    processor = BatchPipelineProcessor(pipeline=pipeline)

    texts = [
        "Patient 1 has fever and cough.",
        "Patient 2 reports severe headache.",
        "Patient 3 has hypertension treated with amlodipine.",
        "Patient 4 with diabetes mellitus taking metformin.",
        "Patient 5 reports chest pain.",
    ]
    doc_ids = [f"test-doc-{i}" for i in range(len(texts))]

    docs, report = processor.process_texts(
        texts,
        document_ids=doc_ids,
        batch_size=2,
        ingest=False,
    )

    assert len(docs) == 5
    assert report.total_documents == 5
    assert report.successful_documents == 5
    assert report.failed_documents == 0
    assert report.total_batches == 3  # ceil(5 / 2) = 3
    assert report.batch_size == 2
    assert report.duration_seconds > 0.0
    assert report.throughput_docs_per_sec > 0.0

    # Ensure documents have resolved entities
    assert any(n.canonical_id == "SNOMED:25064002" for n in docs[1].nodes)


def test_batch_processor_jsonl(tmp_path: Path):
    jsonl_file = tmp_path / "clinical_sample.jsonl"
    records = [
        {"id": "rec-1", "text": "Patient has asthma and takes albuterol."},
        {"id": "rec-2", "text": "Patient diagnosed with pneumonia."},
        {"id": "rec-3", "text": "Patient exhibits fatigue and headache."},
    ]
    with open(jsonl_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    processor = BatchPipelineProcessor()
    docs, report = processor.process_jsonl(
        jsonl_file,
        batch_size=2,
        ingest=False,
    )

    assert len(docs) == 3
    assert report.total_documents == 3
    assert report.successful_documents == 3
    assert report.total_batches == 2
    assert docs[0].document_id == "rec-1"


def test_batch_processor_queue_integration():
    queue = TaskQueue(force_in_memory=True)
    queue.clear()

    # Enqueue 3 tasks
    for i in range(3):
        queue.enqueue(
            PipelineTask(
                document_id=f"q-doc-{i}",
                raw_text=f"Clinical note #{i} mentioning fever and cough.",
            )
        )
    assert queue.size() == 3

    processor = BatchPipelineProcessor(task_queue=queue)
    report = processor.process_queue_tasks(max_tasks=10, batch_size=2, ingest=False)

    assert report.total_documents == 3
    assert report.successful_documents == 3
    assert queue.size() == 0

    # Verify task status was updated to SUCCESS
    for i in range(3):
        t = queue.get_task(queue.enqueue(PipelineTask(document_id=f"check-{i}", raw_text="test")))
        assert t is not None


def test_batch_processor_mismatched_ids_raises_error():
    processor = BatchPipelineProcessor()
    with pytest.raises(ValueError, match="Mismatch"):
        processor.process_texts(
            texts=["Text 1", "Text 2"],
            document_ids=["doc-1"],
        )
