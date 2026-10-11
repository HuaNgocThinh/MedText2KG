"""Synthetic-only tests for sealed R2-08 final orchestration and statistics."""

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from medtext2kg.datasets.loader import write_dataset_jsonl
from medtext2kg.datasets.models import DatasetSample
from medtext2kg.evaluation.comparison import (
    SampleMetricOutcome,
    compare_paired_outcomes,
    exact_mcnemar_p_value,
)
from medtext2kg.evaluation.final_test import (
    FinalTestError,
    FinalTestRuntimeContract,
    analyze_final_test,
    final_test_artifact_paths,
    load_final_test_context,
    run_final_test_model,
    validate_paired_prediction_orders,
    validate_prediction_alignment,
    verify_final_model_contract,
    verify_frozen_adapter_identity,
    write_final_test_integrity_manifest,
)
from medtext2kg.evaluation.protocol import (
    FINAL_EVALUATION_PROTOCOL_ID,
    SealedTestAccessError,
    load_final_evaluation_protocol,
)
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.student.inference import StudentInferenceEngine, StudentInferenceError
from medtext2kg.student.io import file_sha256
from medtext2kg.student.kd_inference import (
    StudentKDInferenceEngine,
    StudentKDInferenceError,
)
from medtext2kg.student.kd_models import OntologyIndexReference
from medtext2kg.student.kd_text_only_inference import (
    StudentKDTextOnlyInferenceEngine,
    StudentKDTextOnlyInferenceError,
)
from medtext2kg.student.models import StudentPrediction, StudentPredictionStatus
from medtext2kg.validation.ontology_validator import OntologyValidator
from scripts.run_r2_08_final_test import main as final_test_main
from tests.filtering_fakes import medical_graph

PROTOCOL_PATH = Path("configs/experiments/r2_08_final_evaluation_v1.yaml")
FIXED_TIME = datetime(2026, 10, 9, tzinfo=timezone.utc)


class FakeTokenizer:
    name_or_path = "Qwen/Qwen3-1.7B"
    chat_template = "synthetic fixed chat template"
    init_kwargs = {"_commit_hash": "tokenizer-revision"}

    def __len__(self):
        return 1000


class RecordingEngine:
    max_new_tokens = 1536
    runtime_dtype = "float16"

    def __init__(self, *, label="A", fail_on=None, predictions=None):
        self.model = SimpleNamespace(config=SimpleNamespace(_commit_hash="model-revision"))
        self.tokenizer = FakeTokenizer()
        self.fail_on = fail_on
        self.predictions = predictions or {}
        self.calls = []
        self.received = []
        self.final_prompt_version = {
            "A": "student_sft_v1",
            "B": "student_kd_text_only_v1",
            "C": "student_kd_v1",
        }[label]
        self.final_input_contract = (
            "medical_text_plus_ontology_context" if label == "C" else "medical_text_only"
        )
        self.final_uses_ontology_retrieval = label == "C"
        self.final_parser = "strict_graph_ir"
        self.final_repair = False
        if label == "C":
            self.retriever = object()

    def predict(self, sample):
        self.calls.append(sample.id)
        self.received.append(sample)
        if sample.id == self.fail_on:
            raise RuntimeError("synthetic interruption")
        if sample.id in self.predictions:
            return self.predictions[sample.id]
        graph = medical_graph(document_id=None)
        validation = OntologyValidator(load_ontology()).validate(graph)
        return StudentPrediction(
            sample_id=sample.id,
            status=StudentPredictionStatus.VALID,
            raw_response=graph.model_dump_json(),
            graph=graph,
            validation=validation,
            latency_ms=1,
        )


def synthetic_sample(sample_id: str) -> DatasetSample:
    return DatasetSample(
        id=sample_id,
        source="synthetic_fixture",
        text="The patient has flu.",
        source_metadata={"hidden": "MUST_NOT_REACH_ENGINE"},
        gold_graph=medical_graph(document_id=sample_id),
        split="test",
    )


def prediction(sample_id: str) -> StudentPrediction:
    graph = medical_graph(document_id=None)
    validation = OntologyValidator(load_ontology()).validate(graph)
    return StudentPrediction(
        sample_id=sample_id,
        status=StudentPredictionStatus.VALID,
        raw_response=graph.model_dump_json(),
        graph=graph,
        validation=validation,
        latency_ms=1,
    )


def outcome(sample_id: str, correct: bool) -> SampleMetricOutcome:
    return SampleMetricOutcome(
        sample_id=sample_id,
        generation_success=True,
        parse_success=True,
        ontology_valid=True,
        entity_exact_match=correct,
        relation_exact_match=correct,
        semantic_exact_match=correct,
    )


def write_adapter(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text('{"peft_type":"LORA"}', encoding="utf-8")
    (path / "adapter_model.safetensors").write_bytes(b"synthetic safetensors")
    return path


def frozen_synthetic_context(tmp_path, *, sample_count=3):
    dataset = tmp_path / "synthetic_final_fixture.jsonl"
    write_dataset_jsonl(
        [synthetic_sample(f"sample-{index}") for index in range(1, sample_count + 1)],
        dataset,
    )
    context = load_final_test_context(
        dataset,
        allow_test=True,
        protocol_id=FINAL_EVALUATION_PROTOCOL_ID,
        protocol_path=PROTOCOL_PATH,
    )
    adapter = write_adapter(tmp_path / "adapter")
    config_hash = file_sha256(adapter / "adapter_config.json")
    model_hash = file_sha256(adapter / "adapter_model.safetensors")
    models = []
    for model in context.protocol.models:
        identity = model.adapter.model_copy(
            update={
                "adapter_config_sha256": config_hash,
                "adapter_model_sha256": model_hash,
            }
        )
        models.append(model.model_copy(update={"adapter": identity}))
    protocol = context.protocol.model_copy(update={"models": models})
    return replace(context, protocol=protocol), adapter


def runtime(label="A") -> FinalTestRuntimeContract:
    prompt = {
        "A": "student_sft_v1",
        "B": "student_kd_text_only_v1",
        "C": "student_kd_v1",
    }[label]
    input_contract = "medical_text_plus_ontology_context" if label == "C" else "medical_text_only"
    return FinalTestRuntimeContract(
        prompt_version=prompt,
        input_contract=input_contract,
    )


def fake_index() -> OntologyIndexReference:
    return OntologyIndexReference(
        path="/synthetic/index",
        metadata_sha256="5451a5e739672755127e940274fd4d16591d0b87aa63dd2a97be473b7b3ead59",
        entities_index_sha256="5854b3630b34d4cb36e5df56f3175ab479c2d9b90ed07ce3c61a3414778169fb",
        entities_document_sha256=(
            "52c3fb96a4fbb287c61e1d007bb79de3d19269396aef3bd95ffa2d266c26c244"
        ),
        relations_index_sha256="cdd2b8e67aadd9f0586f4024a9f44b336718e4ccb9c9235aa2767909ce10b073",
        relations_document_sha256=(
            "7ac0482da03f0d7594d3cf23b39805c40b86ffddf4ad002a76acdcdd7282b550"
        ),
        embedding_model="synthetic-embedder",
        embedding_dimension=8,
    )


def run_model(tmp_path, context, adapter, engine, *, resume=False):
    return run_final_test_model(
        context,
        model_label="A",
        engine=engine,
        runtime_contract=runtime("A"),
        adapter_path=adapter,
        output_path=tmp_path / "model_a_predictions.jsonl",
        manifest_path=tmp_path / "model_a_manifest.json",
        metrics_path=tmp_path / "model_a_metrics.json",
        resume=resume,
        timestamp=lambda: FIXED_TIME,
    )


def test_final_test_guard_fails_before_touching_dataset_without_allow(tmp_path):
    unopened = tmp_path / "must_remain_unopened.jsonl"

    with pytest.raises(SealedTestAccessError, match="allow_test"):
        load_final_test_context(
            unopened,
            protocol_id=FINAL_EVALUATION_PROTOCOL_ID,
            protocol_path=PROTOCOL_PATH,
        )

    assert not unopened.exists()


def test_final_test_cli_fails_closed_without_allow_test(tmp_path):
    unopened = tmp_path / "cli_must_remain_unopened.jsonl"

    result = final_test_main(
        [
            "run",
            "--protocol-id",
            FINAL_EVALUATION_PROTOCOL_ID,
            "--test-input",
            str(unopened),
            "--model-label",
            "A",
            "--adapter",
            str(tmp_path / "adapter"),
        ]
    )

    assert result == 1
    assert not unopened.exists()


def test_final_test_guard_rejects_wrong_protocol_before_touching_dataset(tmp_path):
    unopened = tmp_path / "wrong_protocol_never_opened.jsonl"

    with pytest.raises(SealedTestAccessError, match="protocol_id"):
        load_final_test_context(
            unopened,
            allow_test=True,
            protocol_id="wrong_protocol",
            protocol_path=PROTOCOL_PATH,
        )

    assert not unopened.exists()


def test_frozen_adapter_sha_mismatch_fails_closed(tmp_path):
    protocol = load_final_evaluation_protocol(PROTOCOL_PATH)
    adapter = write_adapter(tmp_path / "wrong_adapter")

    with pytest.raises(FinalTestError, match="SHA-256 mismatch"):
        verify_frozen_adapter_identity(protocol.models[0], adapter)


def test_prompt_and_input_contract_mismatch_fails_closed():
    model = load_final_evaluation_protocol(PROTOCOL_PATH).models[0]
    wrong = FinalTestRuntimeContract(
        prompt_version="student_kd_text_only_v1",
        input_contract="medical_text_only",
    )

    with pytest.raises(FinalTestError, match="contract mismatch"):
        verify_final_model_contract(model, wrong, has_retrieval=False)
    with pytest.raises(FinalTestError, match="retrieval presence"):
        verify_final_model_contract(model, runtime("A"), has_retrieval=True)


def test_runner_rejects_engine_prompt_miswiring(tmp_path):
    context, adapter = frozen_synthetic_context(tmp_path, sample_count=1)

    with pytest.raises(FinalTestError, match="Inference engine"):
        run_model(tmp_path, context, adapter, RecordingEngine(label="B"))


def test_prediction_alignment_rejects_duplicate_missing_and_unknown_ids():
    samples = [synthetic_sample("s1"), synthetic_sample("s2")]
    with pytest.raises(FinalTestError, match="duplicate prediction IDs"):
        validate_prediction_alignment(
            [prediction("s1"), prediction("s1")],
            samples,
            model_label="A",
        )
    with pytest.raises(FinalTestError, match="missing prediction IDs"):
        validate_prediction_alignment([prediction("s1")], samples, model_label="A")
    with pytest.raises(FinalTestError, match="unknown prediction IDs"):
        validate_prediction_alignment(
            [prediction("s1"), prediction("unknown")],
            samples,
            model_label="A",
        )


def test_prediction_alignment_and_abc_order_mismatch_fail_closed():
    samples = [synthetic_sample("s1"), synthetic_sample("s2")]
    reordered = [prediction("s2"), prediction("s1")]
    with pytest.raises(FinalTestError, match="order differs"):
        validate_prediction_alignment(reordered, samples, model_label="B")
    with pytest.raises(FinalTestError, match="A/B/C prediction ID order mismatch"):
        validate_paired_prediction_orders(
            {
                "A": [prediction("s1"), prediction("s2")],
                "B": reordered,
                "C": [prediction("s1"), prediction("s2")],
            }
        )


def test_paired_contingency_and_exact_mcnemar_are_correct():
    left = [outcome("s1", True), outcome("s2", True), outcome("s3", False), outcome("s4", False)]
    right = [outcome("s1", True), outcome("s2", False), outcome("s3", True), outcome("s4", False)]

    result = compare_paired_outcomes(
        left,
        right,
        first_model="A",
        second_model="B",
    )

    assert result.both_correct == 1
    assert result.first_correct_second_wrong == 1
    assert result.first_wrong_second_correct == 1
    assert result.both_wrong == 1
    assert result.exact_mcnemar_p_value == 1.0
    assert exact_mcnemar_p_value(n01=1, n10=3) == 0.625


def test_zero_discordant_and_all_perfect_predictions_are_clean():
    perfect = [outcome("s1", True), outcome("s2", True)]
    result = compare_paired_outcomes(
        perfect,
        perfect,
        first_model="A",
        second_model="C",
    )

    assert result.both_correct == 2
    assert result.n01 + result.n10 == 0
    assert result.absolute_accuracy_difference == 0
    assert result.exact_mcnemar_p_value == 1.0


def test_resume_preserves_completed_predictions_and_isolates_model_input(tmp_path):
    context, adapter = frozen_synthetic_context(tmp_path)
    interrupted = RecordingEngine(fail_on="sample-2")
    with pytest.raises(RuntimeError, match="interruption"):
        run_model(tmp_path, context, adapter, interrupted)
    resumed = RecordingEngine()

    predictions, manifest, metrics = run_model(
        tmp_path,
        context,
        adapter,
        resumed,
        resume=True,
    )

    assert interrupted.calls == ["sample-1", "sample-2"]
    assert resumed.calls == ["sample-2", "sample-3"]
    assert [item.sample_id for item in predictions] == ["sample-1", "sample-2", "sample-3"]
    assert manifest.skipped_existing_count == 1
    assert manifest.completed_count == 3
    assert metrics.semantic_exact_match_count == 3
    for isolated in interrupted.received + resumed.received:
        assert isolated.split == "validation"
        assert isolated.gold_graph is None
        assert isolated.source_metadata == {}
        assert isolated.text == "The patient has flu."


def test_existing_final_artifacts_require_resume_and_never_regenerate(tmp_path):
    context, adapter = frozen_synthetic_context(tmp_path, sample_count=1)
    initial = RecordingEngine()
    run_model(tmp_path, context, adapter, initial)
    replacement = RecordingEngine()

    with pytest.raises(FinalTestError, match="use --resume"):
        run_model(tmp_path, context, adapter, replacement)

    assert initial.calls == ["sample-1"]
    assert replacement.calls == []


def test_parse_failure_is_checkpointed_once_without_output_repair(tmp_path):
    context, adapter = frozen_synthetic_context(tmp_path, sample_count=1)
    parse_failure = StudentPrediction(
        sample_id="sample-1",
        status=StudentPredictionStatus.PARSE_ERROR,
        raw_response="```json\n{}\n```",
        latency_ms=1,
        error="strict parser rejected output",
    )
    engine = RecordingEngine(predictions={"sample-1": parse_failure})

    predictions, _manifest, metrics = run_model(tmp_path, context, adapter, engine)

    assert engine.calls == ["sample-1"]
    assert predictions == [parse_failure]
    assert metrics.parse_success_count == 0
    assert metrics.semantic_exact_match_count == 0


def test_existing_a_b_c_engines_remain_validation_only():
    sealed = synthetic_sample("synthetic-test")
    with pytest.raises(StudentInferenceError, match="validation"):
        StudentInferenceEngine(model=object(), tokenizer=object()).predict(sealed)
    with pytest.raises(StudentKDTextOnlyInferenceError, match="validation"):
        StudentKDTextOnlyInferenceEngine(model=object(), tokenizer=object()).predict(sealed)
    with pytest.raises(StudentKDInferenceError, match="validation"):
        StudentKDInferenceEngine(
            model=object(),
            tokenizer=object(),
            retriever=object(),
        ).predict(sealed)


def test_model_c_runtime_requires_frozen_ontology_index(tmp_path):
    context, adapter = frozen_synthetic_context(tmp_path, sample_count=1)
    engine = RecordingEngine(label="C")

    predictions, manifest, metrics = run_final_test_model(
        context,
        model_label="C",
        engine=engine,
        runtime_contract=runtime("C"),
        adapter_path=adapter,
        output_path=tmp_path / "model_c_predictions.jsonl",
        manifest_path=tmp_path / "model_c_manifest.json",
        metrics_path=tmp_path / "model_c_metrics.json",
        ontology_index=fake_index(),
        timestamp=lambda: FIXED_TIME,
    )

    assert len(predictions) == 1
    assert manifest.ontology_index == fake_index()
    assert metrics.semantic_exact_match_count == 1


def test_all_perfect_abc_analysis_writes_typed_summary_and_integrity(tmp_path):
    context, adapter = frozen_synthetic_context(tmp_path, sample_count=2)
    output_dir = tmp_path / "final_test"
    for label in ("A", "B", "C"):
        output, manifest, metrics = final_test_artifact_paths(output_dir, label)
        run_final_test_model(
            context,
            model_label=label,
            engine=RecordingEngine(label=label),
            runtime_contract=runtime(label),
            adapter_path=adapter,
            output_path=output,
            manifest_path=manifest,
            metrics_path=metrics,
            ontology_index=fake_index() if label == "C" else None,
            timestamp=lambda: FIXED_TIME,
        )

    summary = analyze_final_test(
        context,
        output_dir=output_dir,
        timestamp=lambda: FIXED_TIME,
    )
    integrity = write_final_test_integrity_manifest(output_dir)

    assert (output_dir / "final_comparison.json").is_file()
    assert (output_dir / "artifact_integrity.json").is_file()
    assert set(summary.per_model_metrics) == {"A", "B", "C"}
    assert all(
        metrics.semantic_exact_match_count == 2 for metrics in summary.per_model_metrics.values()
    )
    semantic_rows = [row.metrics[-1] for row in summary.paired_comparisons]
    assert all(row.metric == "semantic_exact_match" for row in semantic_rows)
    assert all(row.both_correct == 2 for row in semantic_rows)
    assert all(row.discordant_pair_count == 0 for row in semantic_rows)
    assert all(row.exact_two_sided_mcnemar_p_value == 1.0 for row in semantic_rows)
    assert all(row.absolute_accuracy_delta == 0 for row in semantic_rows)
    assert len(integrity["artifacts"]) == 10
