"""Network-free tests for R2-07 ontology-aware validation inference."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.student.io import atomic_write_bytes, jsonl_bytes
from medtext2kg.student.kd_inference import (
    EXPECTED_ONTOLOGY_INDEX_SHA256,
    StudentKDInferenceEngine,
    StudentKDInferenceError,
    audit_student_kd_inference_inputs,
    build_frozen_ontology_index_reference,
    build_student_kd_inference_messages,
    run_student_kd_validation_inference,
    validate_student_kd_resume_compatibility,
    write_validation_subset,
)
from medtext2kg.student.kd_models import OntologyIndexReference
from medtext2kg.student.models import (
    StudentMessage,
    StudentPrediction,
    StudentPredictionStatus,
)
from medtext2kg.student.prediction_storage import StudentPredictionCheckpointError
from scripts.run_student_kd_inference import parse_args
from tests.distillation_fakes import RecordingRetriever
from tests.filtering_fakes import medical_graph

FIXED_TIME = datetime(2026, 10, 8, tzinfo=timezone.utc)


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
        self.template_kwargs = None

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
        source="fixture",
        text="The patient reports cough.",
        source_metadata={
            "original_patient_id": "SOURCE_METADATA_ONLY_SENTINEL",
            "semantic_diff": "SEMANTIC_DIFF_ONLY_SENTINEL",
            "teacher_target": "TEACHER_TARGET_ONLY_SENTINEL",
        },
        gold_graph=medical_graph(
            target_name="GOLD_GRAPH_ONLY_SENTINEL",
            document_id=sample_id,
        ),
        teacher_output=medical_graph(
            target_name="TEACHER_OUTPUT_ONLY_SENTINEL",
            document_id=sample_id,
        ),
        split="validation",
    )


def test_input_contract_retrieves_exact_text_and_reuses_prompt_builder(monkeypatch):
    import medtext2kg.student.kd_inference as kd_module

    sample = validation_sample()
    retriever = RecordingRetriever()
    received = []

    def recording_builder(text, context):
        received.append((text, context))
        return [
            StudentMessage(role="system", content="system"),
            StudentMessage(role="user", content=f"Medical text:\n{text}\nOntology schema context"),
        ]

    monkeypatch.setattr(kd_module, "build_student_kd_messages", recording_builder)

    messages = build_student_kd_inference_messages(sample, retriever)

    assert retriever.received_texts == [sample.text]
    assert received == [(sample.text, retriever.outcome)]
    rendered = json.dumps([message.model_dump() for message in messages])
    assert sample.text in rendered
    assert "Ontology schema context" in rendered
    for forbidden in (
        sample.id,
        "SOURCE_METADATA_ONLY_SENTINEL",
        "SEMANTIC_DIFF_ONLY_SENTINEL",
        "TEACHER_TARGET_ONLY_SENTINEL",
        "GOLD_GRAPH_ONLY_SENTINEL",
        "TEACHER_OUTPUT_ONLY_SENTINEL",
    ):
        assert forbidden not in rendered


def test_real_kd_prompt_is_versioned_and_contains_only_text_plus_schema_context():
    sample = validation_sample()
    messages = build_student_kd_inference_messages(sample, RecordingRetriever())
    rendered = json.dumps([message.model_dump() for message in messages])

    assert messages[0].role == "system"
    assert "Prompt version: student_kd_v1" in messages[0].content
    assert messages[1].role == "user"
    assert sample.text in rendered
    assert "schema guidance only; not factual evidence" in rendered
    assert "similarity_score" not in rendered
    assert sample.id not in rendered
    assert "GOLD_GRAPH_ONLY_SENTINEL" not in rendered


def test_generation_contract_is_deterministic_non_thinking_and_has_token_count():
    graph = medical_graph(document_id=None)
    tokenizer = FakeTokenizer(graph.model_dump_json(exclude_none=False))
    model = FakeModel()
    engine = StudentKDInferenceEngine(
        model=model,
        tokenizer=tokenizer,
        retriever=RecordingRetriever(),
    )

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


@pytest.mark.parametrize(
    "response",
    [
        '[{"document_id":null,"entities":[],"relations":[],"metadata":{}}]',
        '```json\n{"document_id":null,"entities":[],"relations":[],"metadata":{}}\n```',
        'Here is the JSON:\n{"document_id":null,"entities":[],"relations":[],"metadata":{}}',
        '{"document_id":null,"entities":[],"relations":[],"metadata":{}} trailing prose',
    ],
)
def test_existing_strict_parser_rejects_noisy_outputs_without_repair(response):
    engine = StudentKDInferenceEngine(
        model=FakeModel(),
        tokenizer=FakeTokenizer(response),
        retriever=RecordingRetriever(),
    )

    prediction = engine.predict(validation_sample())

    assert prediction.status is StudentPredictionStatus.PARSE_ERROR
    assert prediction.raw_response == response
    assert prediction.graph is None


def test_valid_single_graphir_object_uses_existing_parser():
    graph = medical_graph(document_id=None)
    engine = StudentKDInferenceEngine(
        model=FakeModel(),
        tokenizer=FakeTokenizer(graph.model_dump_json(exclude_none=False)),
        retriever=RecordingRetriever(),
    )

    prediction = engine.predict(validation_sample())

    assert prediction.status is StudentPredictionStatus.VALID
    assert prediction.graph == graph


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


def test_loader_uses_t4_fp16_one_device_and_required_adapter(tmp_path, monkeypatch):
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
    adapter = write_adapter(tmp_path / "adapter")

    engine = StudentKDInferenceEngine.load(
        retriever=RecordingRetriever(),
        adapter_path=adapter,
    )

    model_name, kwargs = captured["model"]
    assert model_name == "Qwen/Qwen3-1.7B"
    assert kwargs["dtype"] is fake_torch.float16
    assert kwargs["device_map"] == {"": 0}
    assert "torch_dtype" not in kwargs
    assert kwargs["device_map"] != "auto"
    assert captured["adapter"] == str(adapter)
    assert loaded_model.eval_called
    assert engine.runtime_dtype == "float16"


def index_reference(tmp_path) -> OntologyIndexReference:
    return OntologyIndexReference(
        path=str((tmp_path / "index").resolve()),
        metadata_sha256=EXPECTED_ONTOLOGY_INDEX_SHA256["metadata_sha256"],
        entities_index_sha256=EXPECTED_ONTOLOGY_INDEX_SHA256["entities_index_sha256"],
        entities_document_sha256=EXPECTED_ONTOLOGY_INDEX_SHA256["entities_document_sha256"],
        relations_index_sha256=EXPECTED_ONTOLOGY_INDEX_SHA256["relations_index_sha256"],
        relations_document_sha256=EXPECTED_ONTOLOGY_INDEX_SHA256["relations_document_sha256"],
        embedding_model="fake-medical-embedder",
        embedding_dimension=8,
    )


class CountingEngine:
    max_new_tokens = 1536
    runtime_dtype = "float16"

    def __init__(self, statuses=None, revision="model-revision"):
        self.statuses = statuses or {}
        self.calls = []
        self.model = SimpleNamespace(config=SimpleNamespace(_commit_hash=revision))
        self.tokenizer = SimpleNamespace(init_kwargs={"_commit_hash": "tokenizer-revision"})

    def predict(self, sample):
        self.calls.append(sample.id)
        status = self.statuses.get(sample.id, StudentPredictionStatus.GENERATION_ERROR)
        return StudentPrediction(
            sample_id=sample.id,
            status=status,
            raw_response="[]" if status is StudentPredictionStatus.PARSE_ERROR else None,
            latency_ms=1,
            error=("parse failed" if status is StudentPredictionStatus.PARSE_ERROR else "failed"),
            output_token_count=2 if status is StudentPredictionStatus.PARSE_ERROR else None,
        )


def run_inference(tmp_path, samples, engine, *, resume=False, ontology_index=None):
    dataset = tmp_path / "validation.jsonl"
    config = tmp_path / "ontology_retrieval.yaml"
    adapter = tmp_path / "adapter"
    if not dataset.exists():
        dataset.write_text("fixed validation identity\n", encoding="utf-8")
    if not config.exists():
        config.write_text("fixed retrieval config\n", encoding="utf-8")
    if not adapter.exists():
        write_adapter(adapter)
    return run_student_kd_validation_inference(
        samples,
        engine=engine,
        output_path=tmp_path / "predictions.jsonl",
        manifest_path=tmp_path / "manifest.json",
        dataset_path=dataset,
        retrieval_config_path=config,
        ontology_index=ontology_index or index_reference(tmp_path),
        adapter_path=adapter,
        limit=len(samples),
        resume=resume,
        timestamp=lambda: FIXED_TIME,
    )


def test_resume_skips_completed_parse_error_and_preserves_source_order(tmp_path):
    samples = [validation_sample(f"sample-{index}") for index in range(1, 4)]
    initial = CountingEngine(statuses={"sample-2": StudentPredictionStatus.PARSE_ERROR})
    predictions, _manifest = run_inference(tmp_path, samples, initial)
    resumed = CountingEngine()

    resumed_predictions, manifest = run_inference(tmp_path, samples, resumed, resume=True)

    assert initial.calls == ["sample-1", "sample-2", "sample-3"]
    assert resumed.calls == []
    assert [item.sample_id for item in predictions] == [item.id for item in samples]
    assert [item.sample_id for item in resumed_predictions] == [item.id for item in samples]
    assert resumed_predictions[1].status is StudentPredictionStatus.PARSE_ERROR
    assert manifest.skipped_existing_count == 3


def test_resume_rejects_duplicate_and_unknown_prediction_ids(tmp_path):
    samples = [validation_sample("sample-1")]
    duplicate = StudentPrediction(
        sample_id="sample-1",
        status=StudentPredictionStatus.GENERATION_ERROR,
        latency_ms=1,
        error="failed",
    )
    atomic_write_bytes(tmp_path / "predictions.jsonl", jsonl_bytes([duplicate, duplicate]))
    with pytest.raises(StudentPredictionCheckpointError, match="Duplicate sample_id"):
        run_inference(tmp_path, samples, CountingEngine(), resume=True)

    unknown = duplicate.model_copy(update={"sample_id": "unknown"})
    atomic_write_bytes(tmp_path / "predictions.jsonl", jsonl_bytes([unknown]))
    with pytest.raises(StudentPredictionCheckpointError, match="Unknown sample_id"):
        run_inference(tmp_path, samples, CountingEngine(), resume=True)


def test_resume_identity_rejects_prompt_retrieval_index_adapter_and_model_changes(tmp_path):
    samples = [validation_sample("sample-1")]
    _predictions, existing = run_inference(tmp_path, samples, CountingEngine())

    for field, changed in (
        ("prompt_version", "different_prompt"),
        ("retrieval_config_sha256", "a" * 64),
        (
            "ontology_index",
            existing.ontology_index.model_copy(update={"metadata_sha256": "b" * 64}),
        ),
        (
            "adapter",
            existing.adapter.model_copy(update={"adapter_model_sha256": "c" * 64}),
        ),
        ("model_revision", "different-revision"),
    ):
        requested = existing.model_copy(update={field: changed})
        with pytest.raises(StudentKDInferenceError, match=field):
            validate_student_kd_resume_compatibility(existing, requested)


def test_missing_output_with_resume_behaves_as_fresh_run(tmp_path):
    samples = [validation_sample("sample-1"), validation_sample("sample-2")]
    engine = CountingEngine()

    predictions, manifest = run_inference(tmp_path, samples, engine, resume=True)

    assert engine.calls == ["sample-1", "sample-2"]
    assert len(predictions) == 2
    assert manifest.resumed is True
    assert manifest.skipped_existing_count == 0


def test_input_audit_reports_only_safe_ids_and_counts():
    samples = [validation_sample(f"validation-{index}") for index in range(1, 6)]
    retriever = RecordingRetriever()

    audit = audit_student_kd_inference_inputs(samples, retriever=retriever)

    assert audit.sample_count == 5
    assert audit.unique_sample_id_count == 5
    assert audit.retrieval_success_count == 5
    assert retriever.received_texts == [sample.text for sample in samples]
    rendered = audit.model_dump_json()
    assert "GOLD_GRAPH_ONLY_SENTINEL" not in rendered
    assert "SOURCE_METADATA_ONLY_SENTINEL" not in rendered


def test_validation_subset_preserves_exact_source_lines_and_order(tmp_path):
    source = tmp_path / "validation.jsonl"
    records = [validation_sample(f"sample-{index}") for index in range(1, 7)]
    source_lines = [
        (record.model_dump_json(exclude_none=False) + ("\n" if index != 2 else "\r\n")).encode()
        for index, record in enumerate(records)
    ]
    source.write_bytes(b"".join(source_lines))
    output = tmp_path / "validation5.jsonl"

    ids = write_validation_subset(source, output, limit=5)

    assert ids == [f"sample-{index}" for index in range(1, 6)]
    assert output.read_bytes() == b"".join(source_lines[:5])


@pytest.mark.artifact
def test_real_frozen_index_identity_and_missing_files_fail_closed(tmp_path):
    retriever = SimpleNamespace(
        config=SimpleNamespace(embedding_model="sentence-transformers/all-MiniLM-L6-v2"),
        embedding_dimension=384,
    )
    reference = build_frozen_ontology_index_reference(
        "data/processed/ontology_index",
        retriever=retriever,
    )

    assert reference.metadata_sha256 == EXPECTED_ONTOLOGY_INDEX_SHA256["metadata_sha256"]
    assert Path(reference.path).is_absolute()
    with pytest.raises(StudentKDInferenceError, match="missing required files"):
        build_frozen_ontology_index_reference(tmp_path / "missing", retriever=retriever)


def test_cli_is_validation_only_and_exposes_exact_kd_flags():
    args = parse_args(
        [
            "--adapter",
            "adapter",
            "--limit",
            "5",
            "--max-new-tokens",
            "1536",
            "--resume",
        ]
    )

    assert args.split == "validation"
    assert args.limit == 5
    assert args.max_new_tokens == 1536
    assert args.resume is True
    with pytest.raises(SystemExit):
        parse_args(["--adapter", "adapter", "--split", "test"])


def test_inference_rejects_test_split_and_non_frozen_generation_length():
    test_sample = validation_sample().model_copy(update={"split": "test"})
    with pytest.raises(StudentKDInferenceError, match="validation"):
        build_student_kd_inference_messages(test_sample, RecordingRetriever())
    with pytest.raises(ValueError, match="frozen at 1536"):
        StudentKDInferenceEngine(
            model=FakeModel(),
            tokenizer=FakeTokenizer("{}"),
            retriever=RecordingRetriever(),
            max_new_tokens=768,
        )
