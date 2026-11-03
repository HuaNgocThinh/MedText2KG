"""Unit tests for IncrementalTracker and duplicate processing avoidance."""

from medtext2kg.pipeline.batch_processor import BatchPipelineProcessor
from medtext2kg.pipeline.e2e import EndToEndPipeline, MockStudentEngine
from medtext2kg.pipeline.incremental import (
    DocumentUpdateStatus,
    IncrementalTracker,
    compute_content_sha256,
)


def test_compute_content_sha256_invariance():
    h1 = compute_content_sha256("Patient has hypertension and asthma.")
    h2 = compute_content_sha256("  Patient   has hypertension  and asthma.\n\t")
    h3 = compute_content_sha256("Patient has hypertension and diabetes.")

    assert len(h1) == 64
    assert h1 == h2
    assert h1 != h3


def test_incremental_tracker_status_transitions():
    tracker = IncrementalTracker(force_in_memory=True)
    tracker.clear()

    doc_id = "doc-status-inc-1"
    initial_text = "Patient presenting with acute chest pain."

    # 1. First encounter -> NEW
    status, h1 = tracker.check_status(doc_id, initial_text)
    assert status == DocumentUpdateStatus.NEW
    assert len(h1) == 64

    # Record the document
    tracker.record_document(doc_id, h1)

    # 2. Same text again -> SKIP
    status_skip, h2 = tracker.check_status(doc_id, initial_text)
    assert status_skip == DocumentUpdateStatus.SKIP
    assert h2 == h1

    # 3. Modified text -> STALE
    modified_text = "Patient presenting with acute chest pain and shortness of breath."
    status_stale, h3 = tracker.check_status(doc_id, modified_text)
    assert status_stale == DocumentUpdateStatus.STALE
    assert h3 != h1


def test_incremental_tracker_filter_documents():
    tracker = IncrementalTracker(force_in_memory=True)
    tracker.clear()

    # Pre-record doc-1
    t1 = "Patient with headache."
    h1 = compute_content_sha256(t1)
    tracker.record_document("doc-1", h1)

    batch = [
        ("doc-1", t1),  # Unchanged -> SKIP
        ("doc-2", "Patient with cough."),  # Unseen -> NEW
        ("doc-1-mod", "Patient with headache and nausea."),  # Unseen -> NEW
    ]

    to_process, skipped = tracker.filter_documents(batch)
    assert skipped == ["doc-1"]
    assert len(to_process) == 2
    assert to_process[0][0] == "doc-2"
    assert to_process[0][3] == DocumentUpdateStatus.NEW
    assert to_process[1][0] == "doc-1-mod"
    assert to_process[1][3] == DocumentUpdateStatus.NEW


def test_batch_processor_with_incremental_tracker():
    tracker = IncrementalTracker(force_in_memory=True)
    tracker.clear()

    pipeline = EndToEndPipeline(student_model=MockStudentEngine())
    processor = BatchPipelineProcessor(
        pipeline=pipeline,
        incremental_tracker=tracker,
    )

    texts = [
        "Patient 1 has fever.",
        "Patient 2 has cough.",
        "Patient 3 has fatigue.",
    ]
    doc_ids = ["inc-doc-1", "inc-doc-2", "inc-doc-3"]

    # First run -> all 3 processed
    docs1, report1 = processor.process_texts(
        texts,
        document_ids=doc_ids,
        ingest=False,
    )
    assert len(docs1) == 3
    assert report1.successful_documents == 3
    assert report1.skipped_documents == 0

    # Second run with exact same text -> all 3 skipped!
    docs2, report2 = processor.process_texts(
        texts,
        document_ids=doc_ids,
        ingest=False,
    )
    assert len(docs2) == 0
    assert report2.successful_documents == 0
    assert report2.skipped_documents == 3

    # Third run with 1 document updated -> only 1 processed, 2 skipped!
    updated_texts = [
        "Patient 1 has fever.",  # Unchanged -> SKIP
        "Patient 2 has severe cough and dyspnea.",  # Modified -> STALE
        "Patient 3 has fatigue.",  # Unchanged -> SKIP
    ]
    docs3, report3 = processor.process_texts(
        updated_texts,
        document_ids=doc_ids,
        ingest=False,
    )
    assert len(docs3) == 1
    assert docs3[0].document_id == "inc-doc-2"
    assert report3.successful_documents == 1
    assert report3.skipped_documents == 2
