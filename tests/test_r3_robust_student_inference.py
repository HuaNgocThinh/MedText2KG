"""Network-free R3-06 validation harness and retained-checkpoint tests."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from medtext2kg.datasets.loader import write_dataset_jsonl
from medtext2kg.datasets.models import DatasetSample
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.student.io import file_sha256
from medtext2kg.student.kd_text_only_inference import (
    StudentKDTextOnlyInferenceError,
    frozen_text_only_adapter_identity,
)
from medtext2kg.student.models import StudentPrediction, StudentPredictionStatus
from medtext2kg.student.r3_inference import (
    R3InferenceError,
    build_r3_model_visible_messages,
    build_selection_manifest,
    load_r3_training_config,
    require_validation_dataset_path,
    run_r3_validation_inference,
    select_r3_retained_checkpoint,
    validate_r3_adapter,
    validate_regime,
)
from medtext2kg.student.r3_training_models import R3ValidationMeasurement
from medtext2kg.validation.ontology_validator import OntologyValidator
from tests.dataset_sample_factory import make_dataset_sample

TEXT_CONFIG = Path("configs/student/r3_robust_text_only_kd_v1.yaml")


def validation_sample(sample_id: str = "validation-1") -> DatasetSample:
    return make_dataset_sample(sample_id).model_copy(update={"split": "validation"})


def write_r3_adapter(path: Path, *, base_model: str = "Qwen/Qwen3-1.7B") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": base_model}), encoding="utf-8"
    )
    (path / "adapter_model.safetensors").write_bytes(b"synthetic-r3-adapter")
    return path


class FakeR3Engine:
    def __init__(self):
        self.validator = OntologyValidator(load_ontology())

    def predict(self, sample: DatasetSample) -> StudentPrediction:
        graph = sample.gold_graph.model_copy(update={"document_id": None, "metadata": {}})
        validation = self.validator.validate(graph)
        return StudentPrediction(
            sample_id=sample.id,
            status=StudentPredictionStatus.VALID,
            raw_response=graph.model_dump_json(),
            graph=graph,
            validation=validation,
            latency_ms=1,
        )


def test_r3_adapter_identity_accepts_r3_and_does_not_use_r2_sha(tmp_path):
    config = load_r3_training_config(TEXT_CONFIG)
    adapter = write_r3_adapter(tmp_path / "adapter")

    identity = validate_r3_adapter(config, adapter, regime="robust_text_only_kd")

    assert identity.base_model == config.base_model
    assert identity.adapter_model_sha256 == file_sha256(adapter / "adapter_model.safetensors")

    with pytest.raises(StudentKDTextOnlyInferenceError, match="Frozen Model B adapter mismatch"):
        frozen_text_only_adapter_identity(adapter)


def test_r3_adapter_missing_identity_and_base_mismatch_fail_closed(tmp_path):
    config = load_r3_training_config(TEXT_CONFIG)
    missing = tmp_path / "missing"
    with pytest.raises(R3InferenceError, match="directory"):
        validate_r3_adapter(config, missing)

    wrong = write_r3_adapter(tmp_path / "wrong", base_model="other-model")
    with pytest.raises(R3InferenceError, match="base-model mismatch"):
        validate_r3_adapter(config, wrong)

    cross_regime = write_r3_adapter(tmp_path / "r3_robust_ontology_aware_kd_v1" / "adapter")
    with pytest.raises(R3InferenceError, match="training identity mismatch"):
        validate_r3_adapter(config, cross_regime)


def test_r3_validation_input_and_regime_guards_are_closed(tmp_path):
    config = load_r3_training_config(TEXT_CONFIG)
    with pytest.raises(R3InferenceError, match="test"):
        require_validation_dataset_path(tmp_path / "test.jsonl")
    with pytest.raises(R3InferenceError, match="regime mismatch"):
        validate_regime(config, "robust_ontology_aware_kd")


def test_r3_prompt_is_text_only_and_excludes_audit_metadata():
    sample = validation_sample("secret-sample").model_copy(
        update={
            "text": "The patient has flu.",
            "source_metadata": {
                "source_dataset_id": "r3_hard_dataset_v1",
                "difficulty_tags": ["domain_shift"],
            },
        }
    )
    rendered = "\n".join(
        message.content
        for message in build_r3_model_visible_messages(sample, regime="robust_text_only_kd")
    )

    assert sample.text in rendered
    assert "secret-sample" not in rendered
    assert "r3_hard_dataset_v1" not in rendered
    assert "difficulty_tags" not in rendered
    assert "Ontology schema context" not in rendered


def test_r3_validation_run_writes_predictions_manifest_and_metrics(tmp_path):
    sample = validation_sample()
    validation_path = tmp_path / "validation.jsonl"
    write_dataset_jsonl([sample], validation_path)
    config = load_r3_training_config(TEXT_CONFIG)
    adapter = write_r3_adapter(tmp_path / "checkpoint-1180")

    run = run_r3_validation_inference(
        [sample],
        engine=FakeR3Engine(),
        config=config,
        adapter_path=adapter,
        output_path=tmp_path / "predictions.jsonl",
        manifest_path=tmp_path / "manifest.json",
        validation_data_path=validation_path,
        checkpoint_step=1180,
        timestamp=lambda: datetime.now(timezone.utc),
    )

    assert run.manifest.test_split_accessed is False
    assert run.manifest.adapter.checkpoint_step == 1180
    assert run.metrics.semantic_exact_match_rate == 1
    assert len(run.predictions) == 1


def test_r3_checkpoint_selection_reuses_frozen_tie_break_policy():
    config = load_r3_training_config(TEXT_CONFIG)
    measurements = [
        R3ValidationMeasurement(
            checkpoint_id="checkpoint-1190",
            checkpoint_step=1190,
            validation_dataset=config.validation_policy.validation_datasets[0],
            semantic_exact_match_rate=0.8,
            ontology_valid_rate=0.9,
        ),
        R3ValidationMeasurement(
            checkpoint_id="checkpoint-1180",
            checkpoint_step=1180,
            validation_dataset=config.validation_policy.validation_datasets[0],
            semantic_exact_match_rate=0.8,
            ontology_valid_rate=0.9,
        ),
        R3ValidationMeasurement(
            checkpoint_id="checkpoint-1191",
            checkpoint_step=1191,
            validation_dataset=config.validation_policy.validation_datasets[0],
            semantic_exact_match_rate=0.7,
            ontology_valid_rate=1.0,
        ),
    ]

    selected = select_r3_retained_checkpoint(measurements, policy=config.validation_policy)
    manifest = build_selection_manifest(
        config=config,
        validation_dataset=config.validation_policy.validation_datasets[0],
        measurements=measurements,
        selected=selected,
    )

    assert selected.checkpoint_step == 1180
    assert manifest["selection_scope"]["type"] == "retained_checkpoints_only"
    assert manifest["selection_scope"]["evaluated_checkpoint_steps"] == [1180, 1190, 1191]
    assert manifest["selection_scope"]["save_total_limit"] == 3
    assert manifest["test_split_accessed"] is False


def test_r3_selection_rejects_test_dataset():
    config = load_r3_training_config(TEXT_CONFIG)
    measurement = R3ValidationMeasurement(
        checkpoint_id="checkpoint-1180",
        checkpoint_step=1180,
        validation_dataset="test.jsonl",
        semantic_exact_match_rate=1,
        ontology_valid_rate=1,
    )
    with pytest.raises(R3InferenceError, match="test"):
        select_r3_retained_checkpoint([measurement], policy=config.validation_policy)
