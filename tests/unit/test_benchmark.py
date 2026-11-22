"""Unit tests for Milestone R4-05: Performance Benchmark & System Profiling."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from medtext2kg.benchmark.data_loader import ClinicalDatasetLoader
from medtext2kg.benchmark.profiler import (
    LatencyTracker,
    SystemProfiler,
    compute_percentiles,
)
from medtext2kg.graphir.models import GraphIRDocument
from medtext2kg.pipeline.batch_processor import BatchPipelineProcessor
from medtext2kg.pipeline.e2e import EndToEndPipeline


@pytest.mark.artifact
def test_clinical_dataset_loader_path_resolution() -> None:
    loader = ClinicalDatasetLoader()
    assert loader.file_path.exists()
    assert loader.file_path.name == "disease_diagnosis.csv"

    with pytest.raises(FileNotFoundError):
        ClinicalDatasetLoader("non_existent_dataset.csv")


def test_clinical_dataset_loader_narrative_generation() -> None:
    sample_row = {
        "Patient_ID": "101",
        "Age": "45",
        "Gender": "Female",
        "Symptom_1": "Cough",
        "Symptom_2": "Fever",
        "Symptom_3": "Fatigue",
        "Heart_Rate_bpm": "88",
        "Body_Temperature_C": "38.5",
        "Blood_Pressure_mmHg": "120/80",
        "Oxygen_Saturation_%": "97",
        "Diagnosis": "Bronchitis",
        "Severity": "Moderate",
        "Treatment_Plan": "Medication and rest",
    }
    narrative = ClinicalDatasetLoader.generate_narrative(sample_row)
    assert (
        "Patient 101 is a 45-year-old Female presenting with Cough, Fever, and Fatigue."
        in narrative
    )
    assert (
        "Vital signs: Heart Rate 88 bpm, Temperature 38.5 C, BP 120/80 mmHg, SpO2 97%."
        in narrative
    )
    assert "Diagnosed with Bronchitis (Moderate)." in narrative
    assert "Prescribed plan: Medication and rest." in narrative


@pytest.mark.artifact
def test_clinical_dataset_loader_load_and_stream() -> None:
    loader = ClinicalDatasetLoader()
    stream_gen = loader.iter_records()
    first_record = next(stream_gen)

    assert first_record["document_id"] == "doc-patient-1"
    assert first_record["patient_id"] == "1"
    assert "text" in first_record
    assert "raw_text" in first_record
    assert isinstance(first_record["metadata"]["symptoms"], list)
    assert len(first_record["metadata"]["symptoms"]) >= 1

    all_records = loader.load_all()
    assert len(all_records) == 2000
    assert all_records[0]["patient_id"] == "1"
    assert all_records[-1]["patient_id"] == "2000"


def test_compute_percentiles_empty() -> None:
    stats = compute_percentiles([])
    assert stats["count"] == 0
    assert stats["mean_ms"] == 0.0
    assert stats["p50_ms"] == 0.0
    assert stats["p95_ms"] == 0.0
    assert stats["p99_ms"] == 0.0


def test_compute_percentiles_distribution() -> None:
    data = [float(x) for x in range(1, 101)]  # 1.0 to 100.0
    stats = compute_percentiles(data)
    assert stats["count"] == 100
    assert stats["min_ms"] == 1.0
    assert stats["max_ms"] == 100.0
    assert math.isclose(stats["mean_ms"], 50.5, abs_tol=1e-3)
    assert math.isclose(stats["p50_ms"], 50.5, abs_tol=1e-3)
    assert math.isclose(stats["p90_ms"], 90.1, abs_tol=1e-3)
    assert math.isclose(stats["p95_ms"], 95.05, abs_tol=1e-3)
    assert math.isclose(stats["p99_ms"], 99.01, abs_tol=1e-3)


def test_latency_tracker_recording_and_context_manager() -> None:
    tracker = LatencyTracker()

    tracker.record_ns("t_test", 1_000_000)  # 1 ms
    tracker.record_ms("t_test", 2.0)  # 2 ms
    tracker.record("t_test", 0.003)  # 3 ms

    with tracker.measure_stage("t_test"):
        _ = sum(i for i in range(1000))

    durations = tracker.get_stage_durations_ms("t_test")
    assert len(durations) == 4
    assert durations[0] == 1.0
    assert durations[1] == 2.0
    assert durations[2] == 3.0
    assert durations[3] > 0.0

    stats = tracker.get_stage_stats("t_test")
    assert stats["count"] == 4
    assert stats["min_ms"] > 0.0

    all_stats = tracker.get_all_stats()
    assert "t_test" in all_stats

    tracker.clear()
    assert len(tracker.get_stage_durations_ms("t_test")) == 0


def test_system_profiler_lifecycle() -> None:
    tracker = LatencyTracker()
    mock_redis = MagicMock()
    mock_redis.info.return_value = {"used_memory_human": "2.4M", "used_memory": 2516582}

    profiler = SystemProfiler(latency_tracker=tracker, redis_client=mock_redis)
    profiler.start_profiling()

    tracker.record_ms("t_deid", 0.5)
    tracker.record_ms("t_inference", 1.2)

    snap = profiler.snapshot()
    assert "ram_rss_mb" in snap
    assert "cpu_percent" in snap
    assert snap["redis_memory"] == "2.4M"

    profiler.stop_profiling()
    summary = profiler.summarize(total_documents=100, failed_documents=0)

    assert summary["total_documents"] == 100
    assert summary["successful_documents"] == 100
    assert summary["failed_documents"] == 0
    assert summary["success_rate_pct"] == 100.0
    assert summary["throughput_docs_per_sec"] > 0.0
    assert summary["throughput_docs_per_hour"] > 0.0
    assert "t_deid" in summary["latency_breakdown_ms"]
    assert "t_inference" in summary["latency_breakdown_ms"]
    assert summary["system_resources"]["redis_memory"] == "2.4M"


def test_pipeline_latency_tracking_integration() -> None:
    tracker = LatencyTracker()
    pipeline = EndToEndPipeline(latency_tracker=tracker)

    sample_text = (
        "Patient 42 presents with severe bronchitis, continuous coughing, and high fever. "
        "Prescribed albuterol and advised bed rest."
    )
    doc = pipeline.process_text(sample_text, document_id="doc-test-1", ingest=False)
    assert isinstance(doc, GraphIRDocument)

    stats = tracker.get_all_stats()
    assert "t_deid" in stats
    assert "t_retrieval" in stats
    assert "t_inference" in stats
    assert "t_resolution" in stats

    assert stats["t_deid"]["count"] == 1
    assert stats["t_inference"]["count"] == 1
    assert stats["t_resolution"]["count"] == 1


def test_batch_processor_latency_tracking_integration(tmp_path: Path) -> None:
    tracker = LatencyTracker()
    mock_neo4j = MagicMock()
    mock_neo4j.bulk_ingest_documents.return_value = {
        "documents_ingested": 4,
        "nodes_ingested": 8,
        "edges_ingested": 12,
    }

    processor = BatchPipelineProcessor(
        neo4j_sink=mock_neo4j,
        latency_tracker=tracker,
        default_batch_size=2,
    )

    texts = [
        f"Patient {i} presents with cough and fever. Prescribed rest."
        for i in range(4)
    ]
    doc_ids = [f"test-doc-{i}" for i in range(4)]

    docs, report = processor.process_texts(
        texts,
        document_ids=doc_ids,
        ingest=True,
        skip_unchanged=False,
    )
    assert len(docs) == 4
    assert report.successful_documents == 4

    stats = tracker.get_all_stats()
    assert "t_deid" in stats
    assert "t_neo4j_sink" in stats
    assert "t_neo4j_sink_batch" in stats

    # 4 individual documents processed, 2 batches of size 2
    assert stats["t_deid"]["count"] == 4
    assert stats["t_neo4j_sink"]["count"] == 4
    assert stats["t_neo4j_sink_batch"]["count"] == 2
