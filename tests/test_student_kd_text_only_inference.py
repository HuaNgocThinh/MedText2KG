"""Network-free Model B inference, strict output, and resume tests."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.evaluation.protocol import load_final_evaluation_protocol
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.student.evaluation import evaluate_validation_predictions
from medtext2kg.student.io import atomic_write_bytes, file_sha256, jsonl_bytes
from medtext2kg.student.kd_inference import build_student_kd_inference_messages
from medtext2kg.student.kd_text_only_inference import (
    EXPECTED_MODEL_B_ADAPTER_SHA256,
    StudentKDTextOnlyInferenceEngine,
    StudentKDTextOnlyInferenceError,
    build_student_kd_text_only_inference_messages,
    frozen_text_only_adapter_identity,
    run_student_kd_text_only_validation_inference,
    validate_student_kd_text_only_resume_compatibility,
)
from medtext2kg.student.models import (
    StudentMessage,
    StudentPrediction,
    StudentPredictionStatus,
)
from medtext2kg.student.prediction_storage import StudentPredictionCheckpointError
from medtext2kg.student.prompts import build_student_messages
from medtext2kg.validation.ontology_validator import OntologyValidator
from scripts.run_student_kd_text_only_inference import parse_args, require_validation_input_path
from tests.distillation_fakes import RecordingRetriever
from tests.filtering_fakes import invalid_ontology_graph, medical_graph

FIXED_TIME = datetime(2026, 10, 9, tzinfo=timezone.utc)


class FakeTensor:
    def __init__(self, values):
        self.values = values
        self.shape = (1, len(values))

    def to(self, _device):
        return self


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    name_or_path = "Qwen/Qwen3-1.7B"
    chat_template = "fixed fake Qwen chat template"
    init_kwargs = {"_commit_hash": "tokenizer-revision"}

    def __init__(self, response):
        self.response = response
        self.messages = None
        self.template_kwargs = None

    def __len__(self):
        return 1000

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.template_kwargs = kwargs
        return {"input_ids": FakeTensor([10, 11]), "attention_mask": FakeTensor([1, 1])}

    def decode(self, output_ids, *, skip_special_tokens):
        assert output_ids == [99, 100]
        assert skip_special_tokens is True
        return self.response


class FakeModel:
    device = "cpu"
    config = SimpleNamespace(_commit_hash="model-revision")

    def __init__(self):
        self.generation_kwargs = None

    def generate(self, **kwargs):
        self.generation_kwargs = kwargs
        return [[10, 11, 99, 100]]


def validation_sample(sample_id="validation-1"):
    return DatasetSample(
        id=sample_id,
        source="SOURCE_ONLY_SENTINEL",
        text="AUTHORITATIVE_MEDICAL_TEXT: The patient reports cough.",
        source_metadata={
            "Patient_ID": "PATIENT_ID_ONLY_SENTINEL",
            "hidden_diagnosis": "HIDDEN_DIAGNOSIS_ONLY_SENTINEL",
            "semantic_diff": "SEMANTIC_DIFF_ONLY_SENTINEL",
            "treatment_plan": "TREATMENT_PLAN_ONLY_SENTINEL",
            "teacher_metadata": "TEACHER_METADATA_ONLY_SENTINEL",
        },
        gold_graph=medical_graph(
            target_name="GOLD_GRAPH_ONLY_SENTINEL",
            document_id=sample_id,
        ),
        ontology_context={"sentinel": "ONTOLOGY_CONTEXT_ONLY_SENTINEL"},
        teacher_output=medical_graph(
            target_name="TEACHER_OUTPUT_ONLY_SENTINEL",
            document_id=sample_id,
        ),
        split="validation",
    )


def test_input_isolation_calls_canonical_builder_with_exact_medical_text(monkeypatch):
    import medtext2kg.student.kd_text_only_inference as inference_module

    sample = validation_sample()
    received = []

    def recording_builder(text):
        received.append(text)
        return [
            StudentMessage(role="system", content="canonical system"),
            StudentMessage(role="user", content=text),
        ]

    monkeypatch.setattr(
        inference_module,
        "build_student_kd_text_only_messages",
        recording_builder,
    )

    messages = build_student_kd_text_only_inference_messages(sample)

    assert received == [sample.text]
    assert messages[1].content == sample.text


def test_real_prompt_contains_medical_text_and_no_hidden_or_ontology_inputs():
    sample = validation_sample()
    messages = build_student_kd_text_only_inference_messages(sample)
    rendered = json.dumps([message.model_dump() for message in messages])

    assert messages[0].content.startswith("Prompt version: student_kd_text_only_v1")
    assert messages[1].content == sample.text
    assert sample.text in rendered
    assert "OntologyContext" not in rendered
    assert "Ontology schema context" not in rendered
    for forbidden in (
        sample.id,
        "SOURCE_ONLY_SENTINEL",
        "PATIENT_ID_ONLY_SENTINEL",
        "HIDDEN_DIAGNOSIS_ONLY_SENTINEL",
        "SEMANTIC_DIFF_ONLY_SENTINEL",
        "TREATMENT_PLAN_ONLY_SENTINEL",
        "TEACHER_METADATA_ONLY_SENTINEL",
        "GOLD_GRAPH_ONLY_SENTINEL",
        "ONTOLOGY_CONTEXT_ONLY_SENTINEL",
        "TEACHER_OUTPUT_ONLY_SENTINEL",
    ):
        assert forbidden not in rendered


def test_generation_is_deterministic_non_thinking_and_has_no_sampling_flags():
    graph = medical_graph(document_id=None)
    tokenizer = FakeTokenizer(graph.model_dump_json(exclude_none=False))
    model = FakeModel()
    engine = StudentKDTextOnlyInferenceEngine(model=model, tokenizer=tokenizer)

    prediction = engine.predict(validation_sample())

    assert prediction.status is StudentPredictionStatus.VALID
    assert prediction.output_token_count == 2
    assert tokenizer.template_kwargs == {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_tensors": "pt",
        "return_dict": True,
        "enable_thinking": False,
    }
    assert model.generation_kwargs["do_sample"] is False
    assert model.generation_kwargs["max_new_tokens"] == 1536
    assert "temperature" not in model.generation_kwargs
    assert "top_p" not in model.generation_kwargs
    assert "top_k" not in model.generation_kwargs
    assert not hasattr(engine, "repair")


@pytest.mark.parametrize(
    "response",
    [
        '[{"document_id":null,"entities":[],"relations":[],"metadata":{}}]',
        '```json\n{"document_id":null,"entities":[],"relations":[],"metadata":{}}\n```',
        'Here is JSON: {"document_id":null,"entities":[],"relations":[],"metadata":{}}',
        '{"document_id":null,"entities":[],"relations":[],"metadata":{}} trailing',
    ],
)
def test_strict_parser_preserves_noisy_output_as_parse_failure(response):
    engine = StudentKDTextOnlyInferenceEngine(
        model=FakeModel(),
        tokenizer=FakeTokenizer(response),
    )

    prediction = engine.predict(validation_sample())

    assert prediction.status is StudentPredictionStatus.PARSE_ERROR
    assert prediction.raw_response == response
    assert prediction.graph is None
    assert prediction.validation is None


def test_valid_graph_parses_and_ontology_invalid_graph_is_not_corrected():
    valid = medical_graph(document_id=None)
    valid_prediction = StudentKDTextOnlyInferenceEngine(
        model=FakeModel(),
        tokenizer=FakeTokenizer(valid.model_dump_json(exclude_none=False)),
    ).predict(validation_sample())
    invalid = invalid_ontology_graph(document_id=None)
    invalid_prediction = StudentKDTextOnlyInferenceEngine(
        model=FakeModel(),
        tokenizer=FakeTokenizer(invalid.model_dump_json(exclude_none=False)),
    ).predict(validation_sample())

    assert valid_prediction.status is StudentPredictionStatus.VALID
    assert valid_prediction.graph == valid
    assert invalid_prediction.status is StudentPredictionStatus.ONTOLOGY_INVALID
    assert invalid_prediction.graph == invalid
    assert invalid_prediction.validation is not None
    assert invalid_prediction.validation.is_valid is False


class FakeCuda:
    def is_available(self):
        return True

    def is_bf16_supported(self, including_emulation=True):
        return True if including_emulation else False

    def device_count(self):
        return 1


class LoadedModel:
    config = SimpleNamespace(_commit_hash="model-revision")

    def __init__(self):
        self.eval_called = False

    def eval(self):
        self.eval_called = True


def write_adapter(path: Path, *, suffix=b"fixed") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_bytes(b'{"peft_type":"LORA"}' + suffix)
    (path / "adapter_model.safetensors").write_bytes(b"safetensors" + suffix)
    return path


def freeze_test_adapter(monkeypatch, path: Path) -> Path:
    adapter = write_adapter(path)
    monkeypatch.setitem(
        EXPECTED_MODEL_B_ADAPTER_SHA256,
        "adapter_config_sha256",
        file_sha256(adapter / "adapter_config.json"),
    )
    monkeypatch.setitem(
        EXPECTED_MODEL_B_ADAPTER_SHA256,
        "adapter_model_sha256",
        file_sha256(adapter / "adapter_model.safetensors"),
    )
    return adapter


def test_loader_uses_t4_fp16_single_device_and_frozen_adapter(tmp_path, monkeypatch):
    fake_torch = ModuleType("torch")
    fake_torch.cuda = FakeCuda()
    fake_torch.float32 = object()
    fake_torch.float16 = object()
    fake_torch.bfloat16 = object()
    captured = {}
    loaded_model = LoadedModel()

    class FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            return SimpleNamespace(init_kwargs={}, model_name=model_name, kwargs=kwargs)

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            captured["model"] = (model_name, kwargs)
            return loaded_model

    class FakePeftModel:
        @classmethod
        def from_pretrained(cls, model, adapter_path):
            captured["adapter"] = adapter_path
            return model

    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = FakeAutoTokenizer
    transformers.AutoModelForCausalLM = FakeAutoModel
    peft = ModuleType("peft")
    peft.PeftModel = FakePeftModel
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "peft", peft)
    adapter = freeze_test_adapter(monkeypatch, tmp_path / "adapter")

    engine = StudentKDTextOnlyInferenceEngine.load(adapter_path=adapter)

    model_name, kwargs = captured["model"]
    assert model_name == "Qwen/Qwen3-1.7B"
    assert kwargs["dtype"] is fake_torch.float16
    assert kwargs["device_map"] == {"": 0}
    assert "torch_dtype" not in kwargs
    assert kwargs["device_map"] != "auto"
    assert captured["adapter"] == str(adapter)
    assert loaded_model.eval_called
    assert engine.runtime_dtype == "float16"


def test_adapter_identity_rejects_non_frozen_hashes(tmp_path):
    adapter = write_adapter(tmp_path / "wrong-adapter")

    with pytest.raises(StudentKDTextOnlyInferenceError, match="adapter mismatch"):
        frozen_text_only_adapter_identity(adapter)


class CountingTokenizer:
    name_or_path = "Qwen/Qwen3-1.7B"
    chat_template = "fixed fake Qwen chat template"
    init_kwargs = {"_commit_hash": "tokenizer-revision"}

    def __len__(self):
        return 1000


class CountingEngine:
    max_new_tokens = 1536
    runtime_dtype = "float16"

    def __init__(self, *, fail_on=None, revision="model-revision", statuses=None):
        self.fail_on = fail_on
        self.statuses = statuses or {}
        self.calls = []
        self.model = SimpleNamespace(config=SimpleNamespace(_commit_hash=revision))
        self.tokenizer = CountingTokenizer()

    def predict(self, sample):
        self.calls.append(sample.id)
        if sample.id == self.fail_on:
            raise RuntimeError("simulated interruption")
        status = self.statuses.get(sample.id, StudentPredictionStatus.GENERATION_ERROR)
        return StudentPrediction(
            sample_id=sample.id,
            status=status,
            raw_response="[]" if status is StudentPredictionStatus.PARSE_ERROR else None,
            latency_ms=1,
            error="parse failed" if status is StudentPredictionStatus.PARSE_ERROR else "failed",
        )


def validation_samples(count):
    return [validation_sample(f"sample-{index}") for index in range(1, count + 1)]


def run_inference(tmp_path, monkeypatch, samples, engine, *, resume=False):
    dataset = tmp_path / "validation.jsonl"
    adapter = tmp_path / "adapter"
    if not dataset.exists():
        dataset.write_text("fixed validation identity\n", encoding="utf-8")
    if not adapter.exists():
        freeze_test_adapter(monkeypatch, adapter)
    return run_student_kd_text_only_validation_inference(
        samples,
        engine=engine,
        output_path=tmp_path / "predictions.jsonl",
        manifest_path=tmp_path / "manifest.json",
        dataset_path=dataset,
        adapter_path=adapter,
        limit=len(samples),
        resume=resume,
        timestamp=lambda: FIXED_TIME,
    )


def test_interrupted_run_resumes_remaining_and_skips_completed_parse_error(
    tmp_path,
    monkeypatch,
):
    samples = validation_samples(4)
    initial = CountingEngine(
        fail_on="sample-3",
        statuses={"sample-2": StudentPredictionStatus.PARSE_ERROR},
    )
    with pytest.raises(RuntimeError, match="interruption"):
        run_inference(tmp_path, monkeypatch, samples, initial)
    resumed = CountingEngine()

    predictions, manifest = run_inference(
        tmp_path,
        monkeypatch,
        samples,
        resumed,
        resume=True,
    )

    assert initial.calls == ["sample-1", "sample-2", "sample-3"]
    assert resumed.calls == ["sample-3", "sample-4"]
    assert [item.sample_id for item in predictions] == [item.id for item in samples]
    assert predictions[1].status is StudentPredictionStatus.PARSE_ERROR
    assert manifest.skipped_existing_count == 2
    assert manifest.completed_count == 4


def test_resume_rejects_duplicate_and_unknown_persisted_ids(tmp_path, monkeypatch):
    samples = validation_samples(1)
    prediction = StudentPrediction(
        sample_id="sample-1",
        status=StudentPredictionStatus.GENERATION_ERROR,
        latency_ms=1,
        error="failed",
    )
    atomic_write_bytes(tmp_path / "predictions.jsonl", jsonl_bytes([prediction, prediction]))
    with pytest.raises(StudentPredictionCheckpointError, match="Duplicate sample_id"):
        run_inference(tmp_path, monkeypatch, samples, CountingEngine(), resume=True)

    unknown = prediction.model_copy(update={"sample_id": "unknown"})
    atomic_write_bytes(tmp_path / "predictions.jsonl", jsonl_bytes([unknown]))
    with pytest.raises(StudentPredictionCheckpointError, match="Unknown sample_id"):
        run_inference(tmp_path, monkeypatch, samples, CountingEngine(), resume=True)


def test_manifest_and_resume_identity_are_strict_and_exclude_retrieval(tmp_path, monkeypatch):
    samples = validation_samples(1)
    _predictions, manifest = run_inference(tmp_path, monkeypatch, samples, CountingEngine())

    dumped = manifest.model_dump()
    assert manifest.prompt_version == "student_kd_text_only_v1"
    assert manifest.formatter_version == "student_kd_text_only_formatter_v1"
    assert manifest.tokenizer.chat_template_sha256 is not None
    assert manifest.generation_settings == {
        "do_sample": False,
        "max_new_tokens": 1536,
        "enable_thinking": False,
    }
    assert "ontology_index" not in dumped
    assert "retrieval_config" not in dumped

    for field, changed in (
        ("experiment_id", "different-experiment"),
        ("model_revision", "different-model-revision"),
        (
            "tokenizer",
            manifest.tokenizer.model_copy(update={"chat_template_sha256": "a" * 64}),
        ),
        (
            "adapter",
            manifest.adapter.model_copy(update={"adapter_model_sha256": "b" * 64}),
        ),
        ("runtime_dtype", "bfloat16"),
        ("selected_sample_ids_sha256", "c" * 64),
        ("dataset_hashes", {"validation": "d" * 64}),
    ):
        requested = manifest.model_copy(update={field: changed})
        with pytest.raises(StudentKDTextOnlyInferenceError, match=field):
            validate_student_kd_text_only_resume_compatibility(manifest, requested)


def test_cli_is_validation_only_and_exposes_model_b_contract():
    args = parse_args(
        [
            "--adapter",
            "/kaggle/working/r2_08_text_only_kd/full1588/adapter",
            "--limit",
            "5",
            "--max-new-tokens",
            "1536",
            "--resume",
        ]
    )

    assert args.model == "Qwen/Qwen3-1.7B"
    assert args.split == "validation"
    assert args.limit == 5
    assert args.max_new_tokens == 1536
    assert args.resume is True
    with pytest.raises(SystemExit):
        parse_args(["--adapter", "adapter", "--split", "test"])
    sealed_path = Path("never-opened") / "test.jsonl"
    with pytest.raises(ValueError, match="sealed test"):
        require_validation_input_path(sealed_path)
    assert not sealed_path.exists()


def test_inference_rejects_non_validation_split_and_generation_length():
    sealed = validation_sample().model_copy(update={"split": "test"})
    with pytest.raises(StudentKDTextOnlyInferenceError, match="validation"):
        build_student_kd_text_only_inference_messages(sealed)
    with pytest.raises(ValueError, match="frozen at 1536"):
        StudentKDTextOnlyInferenceEngine(
            model=FakeModel(),
            tokenizer=FakeTokenizer("{}"),
            max_new_tokens=768,
        )


def test_r2_06_r2_07_and_evaluator_regressions_remain_unchanged():
    sample = validation_sample()
    r2_06 = build_student_messages(sample.text)
    retriever = RecordingRetriever()
    r2_07 = build_student_kd_inference_messages(sample, retriever)

    assert r2_06[1].content == sample.text
    assert r2_06[0].content.startswith("Prompt version: student_sft_v1")
    assert r2_07[0].content.startswith("Prompt version: student_kd_v1")
    assert "Ontology schema context" in r2_07[1].content
    assert retriever.received_texts == [sample.text]

    predicted = medical_graph(document_id=None)
    gold = medical_graph(document_id=sample.id)
    validation = OntologyValidator(load_ontology()).validate(predicted)
    exact_prediction = StudentPrediction(
        sample_id=sample.id,
        status=StudentPredictionStatus.VALID,
        raw_response=predicted.model_dump_json(),
        graph=predicted,
        validation=validation,
        latency_ms=1,
    )
    metrics = evaluate_validation_predictions(
        [exact_prediction],
        [sample.model_copy(update={"gold_graph": gold})],
    )
    assert metrics.semantic_exact_match_count == 1
    assert metrics.entity_exact_match_count == 1
    assert metrics.relation_exact_match_count == 1


def test_final_protocol_records_frozen_model_a_and_b_adapter_hashes():
    protocol = load_final_evaluation_protocol()

    assert protocol.models[0].adapter.adapter_config_sha256 == (
        "65c4b1da6cec6cf8645a52abe2aefe4c8cc3394e003f6d15dd065cc2c56ec0eb"
    )
    assert protocol.models[1].adapter.adapter_model_sha256 == (
        "099041fbd77bc5c42289991f4117483750743e9738f4aacb54b6465159b9117b"
    )
    assert protocol.models[1].adapter.status == "frozen"
