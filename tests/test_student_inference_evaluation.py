"""Network-free R2-06 inference, manifests, and validation metrics."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.student.evaluation import (
    StudentEvaluationError,
    evaluate_validation_predictions,
)
from medtext2kg.student.inference import StudentInferenceEngine, run_validation_inference
from medtext2kg.student.models import StudentPrediction, StudentPredictionStatus
from medtext2kg.validation.ontology_validator import OntologyValidator
from scripts.evaluate_student_predictions import parse_args as parse_evaluation_args
from scripts.run_student_inference import parse_args as parse_inference_args
from tests.filtering_fakes import medical_graph


class FakeTensor:
    def __init__(self, values):
        self.values = values
        self.shape = (1, len(values))

    def to(self, _device):
        return self


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    init_kwargs = {"_commit_hash": "tokenizer-revision"}

    def __init__(self, response):
        self.response = response
        self.messages = None

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        assert kwargs["enable_thinking"] is False
        return {"input_ids": FakeTensor([10, 11]), "attention_mask": FakeTensor([1, 1])}

    def decode(self, output_ids, *, skip_special_tokens):
        assert output_ids == [99]
        assert skip_special_tokens is True
        return self.response


class FakeModel:
    device = "cpu"
    config = SimpleNamespace(_commit_hash="model-revision")

    def generate(self, **kwargs):
        assert kwargs["do_sample"] is False
        return [[10, 11, 99]]


def validation_sample(sample_id="validation-1", graph=None):
    return DatasetSample(
        id=sample_id,
        source="fixture",
        text="The patient has flu.",
        source_metadata={"diagnosis_label": "SECRET"},
        gold_graph=graph or medical_graph(document_id=sample_id),
        split="validation",
    )


def test_inference_uses_text_only_prompt_and_strict_validation():
    graph = medical_graph(document_id=None)
    tokenizer = FakeTokenizer(graph.model_dump_json(exclude_none=False))
    engine = StudentInferenceEngine(model=FakeModel(), tokenizer=tokenizer)

    prediction = engine.predict(validation_sample())

    assert prediction.status is StudentPredictionStatus.VALID
    assert tokenizer.messages[1] == {"role": "user", "content": "The patient has flu."}
    rendered = json.dumps(tokenizer.messages)
    assert "validation-1" not in rendered
    assert "SECRET" not in rendered
    assert "ontology_context" not in rendered


def test_inference_manifest_and_predictions_exclude_gold(tmp_path):
    graph = medical_graph(document_id=None)
    engine = StudentInferenceEngine(
        model=FakeModel(),
        tokenizer=FakeTokenizer(graph.model_dump_json(exclude_none=False)),
    )
    dataset_path = tmp_path / "validation.jsonl"
    dataset_path.write_text("fixture\n", encoding="utf-8")
    output_path = tmp_path / "predictions.jsonl"
    manifest_path = tmp_path / "manifest.json"

    predictions, manifest = run_validation_inference(
        [validation_sample()],
        engine=engine,
        output_path=output_path,
        model_name="Qwen/Qwen3-1.7B",
        dataset_path=dataset_path,
        manifest_path=manifest_path,
        experiment_id="zero-shot",
        timestamp=lambda: datetime(2026, 10, 2, tzinfo=timezone.utc),
    )

    assert len(predictions) == 1
    assert manifest.model_revision == "model-revision"
    assert manifest.tokenizer_revision == "tokenizer-revision"
    assert manifest.generation_settings["do_sample"] is False
    assert "gold" not in output_path.read_text().casefold()
    assert manifest_path.exists()


def test_evaluation_reuses_patient_and_order_invariant_semantic_comparator():
    gold = medical_graph(
        patient_id="source-patient",
        target_id="source-disease",
        document_id="validation-1",
    )
    predicted = medical_graph(patient_id="patient_1", target_id="disease_1", document_id=None)
    predicted = predicted.model_copy(update={"entities": list(reversed(predicted.entities))})
    validation = OntologyValidator(load_ontology()).validate(predicted)
    prediction = StudentPrediction(
        sample_id="validation-1",
        status=StudentPredictionStatus.VALID,
        raw_response=predicted.model_dump_json(),
        graph=predicted,
        validation=validation,
        latency_ms=1,
    )

    metrics = evaluate_validation_predictions([prediction], [validation_sample(graph=gold)])

    assert metrics.parse_success_count == 1
    assert metrics.ontology_valid_count == 1
    assert metrics.entity_exact_match_count == 1
    assert metrics.relation_exact_match_count == 1
    assert metrics.semantic_exact_match_count == 1


def test_r2_06_inference_and_evaluation_reject_test_split():
    with pytest.raises(SystemExit):
        parse_inference_args(["--split", "test"])
    with pytest.raises(SystemExit):
        parse_evaluation_args(["--split", "test"])
    test_sample = validation_sample().model_copy(update={"split": "test"})
    with pytest.raises(StudentEvaluationError, match="validation"):
        evaluate_validation_predictions([], [test_sample])
