"""Network-free R2-06 inference, manifests, and validation metrics."""

import json
import sys
from datetime import datetime, timezone
from types import ModuleType, SimpleNamespace

import pytest

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.student.evaluation import (
    StudentEvaluationError,
    evaluate_validation_predictions,
)
from medtext2kg.student.inference import (
    DEFAULT_MAX_NEW_TOKENS,
    StudentInferenceEngine,
    run_validation_inference,
)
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
        assert kwargs["max_new_tokens"] == 1536
        return [[10, 11, 99]]


class FakeCuda:
    def __init__(self, *, available, native_bf16):
        self.available = available
        self.native_bf16 = native_bf16

    def is_available(self):
        return self.available

    def is_bf16_supported(self, including_emulation=True):
        return True if including_emulation else self.native_bf16


class LoadedModel:
    device = "cpu"
    config = SimpleNamespace(_commit_hash="model-revision")

    def __init__(self):
        self.eval_called = False

    def eval(self):
        self.eval_called = True


@pytest.mark.parametrize(
    ("cuda_available", "native_bf16", "dtype_name", "expected_device_map"),
    [
        (False, False, "float32", "cpu"),
        (True, False, "float16", {"": 0}),
        (True, True, "bfloat16", {"": 0}),
    ],
)
def test_inference_loader_uses_explicit_dtype_and_one_device(
    monkeypatch,
    cuda_available,
    native_bf16,
    dtype_name,
    expected_device_map,
):
    fake_torch = ModuleType("torch")
    fake_torch.cuda = FakeCuda(available=cuda_available, native_bf16=native_bf16)
    fake_torch.float32 = object()
    fake_torch.float16 = object()
    fake_torch.bfloat16 = object()
    captured = {}
    loaded_model = LoadedModel()

    class FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            captured["tokenizer"] = (model_name, kwargs)
            return SimpleNamespace(init_kwargs={})

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            captured["model"] = (model_name, kwargs)
            return loaded_model

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoTokenizer = FakeAutoTokenizer
    fake_transformers.AutoModelForCausalLM = FakeAutoModel
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    engine = StudentInferenceEngine.load(revision="fixed-revision")

    model_name, model_kwargs = captured["model"]
    assert model_name == "Qwen/Qwen3-1.7B"
    assert model_kwargs["revision"] == "fixed-revision"
    assert model_kwargs["device_map"] == expected_device_map
    assert model_kwargs["dtype"] is getattr(fake_torch, dtype_name)
    assert "torch_dtype" not in model_kwargs
    assert model_kwargs["device_map"] != "auto"
    assert loaded_model.eval_called
    assert engine.max_new_tokens == 1536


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
    assert DEFAULT_MAX_NEW_TOKENS == 1536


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
    assert manifest.generation_settings["max_new_tokens"] == 1536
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
    assert parse_inference_args([]).max_new_tokens == 1536
    assert parse_inference_args([]).resume is False
    assert parse_inference_args(["--resume"]).resume is True
    assert parse_inference_args(["--adapter", "adapter"]).max_new_tokens == 1536
    with pytest.raises(SystemExit):
        parse_inference_args(["--split", "test"])
    with pytest.raises(SystemExit):
        parse_evaluation_args(["--split", "test"])
    test_sample = validation_sample().model_copy(update={"split": "test"})
    with pytest.raises(StudentEvaluationError, match="validation"):
        evaluate_validation_predictions([], [test_sample])
