"""Crash-safe and fail-closed R2-06 Student inference resume tests."""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.student.inference import StudentInferenceError, run_validation_inference
from medtext2kg.student.io import atomic_write_bytes, jsonl_bytes
from medtext2kg.student.models import (
    StudentPrediction,
    StudentPredictionStatus,
)
from medtext2kg.student.prediction_storage import (
    StudentPredictionCheckpointError,
    StudentPredictionStore,
)

FIXED_TIME = datetime(2026, 10, 5, tzinfo=timezone.utc)


def validation_samples(count: int) -> list[DatasetSample]:
    return [
        DatasetSample(
            id=f"sample-{index}",
            source="fixture",
            text=f"Medical text {index}.",
            split="validation",
        )
        for index in range(1, count + 1)
    ]


def error_prediction(
    sample_id: str,
    status: StudentPredictionStatus = StudentPredictionStatus.GENERATION_ERROR,
) -> StudentPrediction:
    return StudentPrediction(
        sample_id=sample_id,
        status=status,
        raw_response="[]" if status is StudentPredictionStatus.PARSE_ERROR else None,
        latency_ms=1,
        error=(
            "Student output must be one JSON object"
            if status is StudentPredictionStatus.PARSE_ERROR
            else "simulated generation error"
        ),
    )


def read_predictions(path: Path) -> list[StudentPrediction]:
    return [
        StudentPrediction.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class CountingEngine:
    def __init__(
        self,
        *,
        max_new_tokens: int = 1536,
        fail_on: str | None = None,
        statuses: dict[str, StudentPredictionStatus] | None = None,
    ) -> None:
        self.max_new_tokens = max_new_tokens
        self.fail_on = fail_on
        self.statuses = statuses or {}
        self.calls: list[str] = []
        self.model = SimpleNamespace(config=SimpleNamespace(_commit_hash="model-revision"))
        self.tokenizer = SimpleNamespace(init_kwargs={"_commit_hash": "tokenizer-revision"})

    def predict(self, sample: DatasetSample) -> StudentPrediction:
        self.calls.append(sample.id)
        if sample.id == self.fail_on:
            raise RuntimeError("simulated fatal interruption")
        return error_prediction(
            sample.id,
            self.statuses.get(sample.id, StudentPredictionStatus.GENERATION_ERROR),
        )


def run_inference(
    tmp_path: Path,
    samples: list[DatasetSample],
    engine: CountingEngine,
    *,
    resume: bool = False,
    model_name: str = "Qwen/Qwen3-1.7B",
    adapter_path: str | Path | None = None,
    progress=None,
):
    dataset_path = tmp_path / "validation.jsonl"
    if not dataset_path.exists():
        dataset_path.write_text("fixed validation identity\n", encoding="utf-8")
    return run_validation_inference(
        samples,
        engine=engine,
        output_path=tmp_path / "predictions.jsonl",
        model_name=model_name,
        dataset_path=dataset_path,
        manifest_path=tmp_path / "manifest.json",
        experiment_id="r2_06_zero_shot",
        adapter_path=adapter_path,
        seed=42,
        resume=resume,
        progress=progress,
        timestamp=lambda: FIXED_TIME,
    )


def test_fresh_run_durably_checkpoints_every_sample_in_input_order(tmp_path):
    samples = validation_samples(4)
    engine = CountingEngine()
    checkpoint_snapshots = []

    def inspect_checkpoint(_message):
        checkpoint_snapshots.append(
            [record.sample_id for record in read_predictions(tmp_path / "predictions.jsonl")]
        )

    predictions, manifest = run_inference(
        tmp_path,
        samples,
        engine,
        progress=inspect_checkpoint,
    )

    assert engine.calls == [sample.id for sample in samples]
    assert checkpoint_snapshots == [
        ["sample-1"],
        ["sample-1", "sample-2"],
        ["sample-1", "sample-2", "sample-3"],
        ["sample-1", "sample-2", "sample-3", "sample-4"],
    ]
    assert [prediction.sample_id for prediction in predictions] == [
        "sample-1",
        "sample-2",
        "sample-3",
        "sample-4",
    ]
    assert len({prediction.sample_id for prediction in predictions}) == 4
    assert manifest.completed_count == 4
    assert manifest.remaining_count == 0
    assert manifest.resumed is False


def test_interrupted_run_resumes_only_remaining_samples(tmp_path):
    samples = validation_samples(4)
    interrupted = CountingEngine(fail_on="sample-3")

    with pytest.raises(RuntimeError, match="fatal interruption"):
        run_inference(tmp_path, samples, interrupted)

    assert [record.sample_id for record in read_predictions(tmp_path / "predictions.jsonl")] == [
        "sample-1",
        "sample-2",
    ]
    resumed = CountingEngine()
    progress_messages = []

    predictions, manifest = run_inference(
        tmp_path,
        samples,
        resumed,
        resume=True,
        progress=progress_messages.append,
    )

    assert resumed.calls == ["sample-3", "sample-4"]
    assert [prediction.sample_id for prediction in predictions] == [
        "sample-1",
        "sample-2",
        "sample-3",
        "sample-4",
    ]
    assert progress_messages[0] == "Resume: existing=2 remaining=2 total=4"
    assert manifest.completed_count == 4
    assert manifest.skipped_existing_count == 2
    assert manifest.resumed is True


def test_parse_error_is_completed_and_never_retried(tmp_path):
    samples = validation_samples(1)
    initial = CountingEngine(statuses={"sample-1": StudentPredictionStatus.PARSE_ERROR})
    run_inference(tmp_path, samples, initial)
    resumed = CountingEngine()

    predictions, manifest = run_inference(tmp_path, samples, resumed, resume=True)

    assert resumed.calls == []
    assert predictions[0].status is StudentPredictionStatus.PARSE_ERROR
    assert manifest.skipped_existing_count == 1


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("not-json\n", "Unable to load Student prediction checkpoint"),
        ('{"status":"generation_error"}\n', "Unable to load Student prediction checkpoint"),
    ],
)
def test_resume_rejects_malformed_or_shapeless_jsonl(tmp_path, contents, message):
    (tmp_path / "predictions.jsonl").write_text(contents, encoding="utf-8")
    engine = CountingEngine()

    with pytest.raises(StudentPredictionCheckpointError, match=message):
        run_inference(tmp_path, validation_samples(1), engine, resume=True)

    assert engine.calls == []


def test_resume_rejects_duplicate_existing_ids(tmp_path):
    prediction = error_prediction("sample-1")
    atomic_write_bytes(tmp_path / "predictions.jsonl", jsonl_bytes([prediction, prediction]))
    engine = CountingEngine()

    with pytest.raises(StudentPredictionCheckpointError, match="Duplicate sample_id"):
        run_inference(tmp_path, validation_samples(1), engine, resume=True)

    assert engine.calls == []


def test_resume_rejects_unknown_existing_id(tmp_path):
    atomic_write_bytes(
        tmp_path / "predictions.jsonl",
        jsonl_bytes([error_prediction("unknown-sample")]),
    )
    engine = CountingEngine()

    with pytest.raises(StudentPredictionCheckpointError, match="Unknown sample_id"):
        run_inference(tmp_path, validation_samples(1), engine, resume=True)

    assert engine.calls == []


def test_resume_rejects_existing_output_without_manifest(tmp_path):
    atomic_write_bytes(
        tmp_path / "predictions.jsonl",
        jsonl_bytes([error_prediction("sample-1")]),
    )
    engine = CountingEngine()

    with pytest.raises(StudentInferenceError, match="requires the existing experiment manifest"):
        run_inference(tmp_path, validation_samples(1), engine, resume=True)

    assert engine.calls == []


@pytest.mark.parametrize(
    ("initial_kwargs", "resume_kwargs", "message"),
    [
        ({}, {"engine": CountingEngine(max_new_tokens=768)}, "generation_settings"),
        ({}, {"model_name": "different-model"}, "model_name"),
        (
            {"adapter_path": "adapter-a"},
            {"adapter_path": "adapter-b"},
            "adapter_path",
        ),
    ],
)
def test_resume_rejects_incompatible_settings(
    tmp_path,
    initial_kwargs,
    resume_kwargs,
    message,
):
    samples = validation_samples(1)
    initial_engine = CountingEngine()
    run_inference(tmp_path, samples, initial_engine, **initial_kwargs)
    resume_engine = resume_kwargs.pop("engine", CountingEngine())

    with pytest.raises(StudentInferenceError, match=message):
        run_inference(
            tmp_path,
            samples,
            resume_engine,
            resume=True,
            **resume_kwargs,
        )

    assert resume_engine.calls == []


def test_atomic_write_failure_preserves_previous_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "predictions.jsonl"
    first = error_prediction("sample-1")
    atomic_write_bytes(path, jsonl_bytes([first]))
    original = path.read_bytes()
    store = StudentPredictionStore(path, ["sample-1", "sample-2"], resume=True)

    def fail_replace(_source, _destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr("medtext2kg.student.io.os.replace", fail_replace)

    with pytest.raises(OSError, match="replace failure"):
        store.checkpoint(error_prediction("sample-2"))

    assert path.read_bytes() == original
    assert len(store) == 1
    assert not list(tmp_path.glob(".predictions.jsonl.*.tmp"))


def test_checkpoint_serialization_uses_validation_order_not_insertion_order(tmp_path):
    path = tmp_path / "predictions.jsonl"
    store = StudentPredictionStore(
        path,
        ["sample-1", "sample-2", "sample-3"],
        resume=False,
    )
    store.reset()

    store.checkpoint(error_prediction("sample-3"))
    store.checkpoint(error_prediction("sample-1"))
    store.checkpoint(error_prediction("sample-2"))

    assert [record.sample_id for record in read_predictions(path)] == [
        "sample-1",
        "sample-2",
        "sample-3",
    ]


def test_empty_resume_behaves_as_new_run(tmp_path):
    samples = validation_samples(2)
    engine = CountingEngine()

    predictions, manifest = run_inference(tmp_path, samples, engine, resume=True)

    assert engine.calls == ["sample-1", "sample-2"]
    assert [prediction.sample_id for prediction in predictions] == [
        "sample-1",
        "sample-2",
    ]
    assert manifest.resumed is True
    assert manifest.skipped_existing_count == 0


def test_matching_post_sft_adapter_resume_skips_completed_prediction(tmp_path):
    samples = validation_samples(1)
    run_inference(tmp_path, samples, CountingEngine(), adapter_path="adapter-a")
    resumed = CountingEngine()

    predictions, manifest = run_inference(
        tmp_path,
        samples,
        resumed,
        adapter_path="adapter-a",
        resume=True,
    )

    assert resumed.calls == []
    assert len(predictions) == 1
    assert manifest.adapter_path == str((Path.cwd() / "adapter-a").resolve())
