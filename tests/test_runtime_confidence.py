"""Deterministic runtime-confidence collection and evidence integrity tests."""

import json
import math
import zipfile
from types import SimpleNamespace

import pytest

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.evaluation.calibration import SignalStatus
from medtext2kg.student.inference import StudentInferenceEngine
from medtext2kg.student.io import bytes_sha256, stable_json
from medtext2kg.student.kd_inference import StudentKDInferenceEngine
from medtext2kg.student.kd_text_only_inference import StudentKDTextOnlyInferenceEngine
from medtext2kg.student.runtime_confidence import (
    RuntimeConfidenceConfig,
    RuntimeConfidenceContext,
    RuntimeConfidenceError,
    RuntimeScoreSource,
    attach_instrumentation_equivalence,
    collect_generation_confidence,
    export_confidence_bundle,
    generate_with_confidence,
    verify_confidence_archive,
    verify_confidence_bundle,
)
from tests.distillation_fakes import RecordingRetriever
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

    def __init__(self, response):
        self.response = response

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return {"input_ids": FakeTensor([10, 11]), "attention_mask": FakeTensor([1, 1])}

    def decode(self, output_ids, *, skip_special_tokens):
        assert output_ids == [5, 6]
        assert skip_special_tokens is True
        return self.response


class FakeGenerationModel:
    device = "cpu"

    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        assert kwargs["do_sample"] is False
        assert kwargs["max_new_tokens"] == 1536
        if kwargs.get("output_scores"):
            return SimpleNamespace(
                sequences=[[10, 11, 5, 6]],
                scores=(
                    (0.0, -1.0, -math.inf, -math.inf, -math.inf, 2.0, -2.0),
                    (1.0, -math.inf, 0.0, -math.inf, -math.inf, -math.inf, 3.0),
                ),
            )
        return [[10, 11, 5, 6]]


def context(sample_id="sample-1"):
    prediction = {"sample_id": sample_id, "status": "VALID"}
    return RuntimeConfidenceContext(
        sample_id=sample_id,
        condition_id="A",
        run_id="run-1",
        model_identity="Qwen/Qwen3-1.7B@revision",
        tokenizer_identity="tokenizer@revision",
        adapter_identity="adapter-sha256",
        prompt_version="prompt-v1",
        prediction_unit_id=f"{sample_id}:graph",
        prediction_sha256=bytes_sha256((stable_json(prediction) + "\n").encode()),
        inference_config_identity="generation-v1",
    )


def prediction_row(record, *, baseline=None, prediction=None):
    prediction = prediction or {"sample_id": record.context.sample_id, "status": "VALID"}
    baseline = list(record.generated_token_ids if baseline is None else baseline)
    return {
        "condition_id": record.context.condition_id,
        "sample_id": record.context.sample_id,
        "run_id": record.context.run_id,
        "prediction_sha256": bytes_sha256((stable_json(prediction) + "\n").encode()),
        "prediction": prediction,
        "model_identity": record.context.model_identity,
        "tokenizer_identity": record.context.tokenizer_identity,
        "adapter_identity": record.context.adapter_identity,
        "prompt_version": record.context.prompt_version,
        "retrieval_identity": record.context.retrieval_identity,
        "inference_config_identity": record.context.inference_config_identity,
        "score_source": record.score_source.value,
        "score_definition": record.score_definition,
        "instrumented_generated_token_ids": list(record.generated_token_ids),
        "baseline_generated_token_ids": baseline,
        "instrumentation_equivalence": baseline == list(record.generated_token_ids),
    }


def test_selected_token_scores_are_stable_and_masked_entries_are_allowed():
    config = RuntimeConfidenceConfig(enabled=True, collect_entropy=True)
    record = collect_generation_confidence(
        context=context(),
        prompt_token_count=2,
        generated_token_ids=[5, 6],
        score_vectors=[
            [0.0, -1.0, -math.inf, -math.inf, -math.inf, 2.0, -2.0],
            [1.0, -math.inf, 0.0, -math.inf, -math.inf, -math.inf, 3.0],
        ],
        config=config,
    )

    def expected(selected, values):
        finite = [value for value in values if value != -math.inf]
        normalizer = max(finite) + math.log(sum(math.exp(value - max(finite)) for value in finite))
        return values[selected] - normalizer

    expected_scores = (
        expected(5, [0.0, -1.0, -math.inf, -math.inf, -math.inf, 2.0, -2.0]),
        expected(6, [1.0, -math.inf, 0.0, -math.inf, -math.inf, -math.inf, 3.0]),
    )
    assert record.status is SignalStatus.AVAILABLE
    assert [score.log_probability for score in record.token_scores] == pytest.approx(
        expected_scores
    )
    assert record.sequence_log_probability == pytest.approx(sum(expected_scores))
    assert record.mean_token_negative_log_likelihood == pytest.approx(-sum(expected_scores) / 2)
    assert record.mean_entropy is not None and record.mean_entropy > 0
    token_evidence = record.to_token_score_evidence()
    assert token_evidence.decoding_processed_distribution is True
    assert token_evidence.generated_token_count == 2
    assert record.to_observation().raw_score == pytest.approx(sum(expected_scores) / 2)


def test_generation_confidence_separates_prompt_and_eos_and_preserves_disabled_behavior():
    response = medical_graph(document_id=None).model_dump_json(exclude_none=False)
    tokenizer = FakeTokenizer(response)
    model = FakeGenerationModel()
    encoded = {"input_ids": FakeTensor([10, 11]), "attention_mask": FakeTensor([1, 1])}

    disabled_ids, disabled_text, disabled_record = generate_with_confidence(
        model,
        encoded_inputs=encoded,
        tokenizer=tokenizer,
        max_new_tokens=1536,
        config=RuntimeConfidenceConfig(),
        context=None,
    )
    enabled_ids, enabled_text, enabled_record = generate_with_confidence(
        model,
        encoded_inputs=encoded,
        tokenizer=tokenizer,
        max_new_tokens=1536,
        config=RuntimeConfidenceConfig(enabled=True),
        context=context(),
    )

    assert disabled_ids == enabled_ids == [5, 6]
    assert disabled_text == enabled_text == response
    assert disabled_record is None
    assert enabled_record is not None
    assert enabled_record.prompt_token_count == 2
    assert enabled_record.generated_token_ids == (5, 6)
    assert enabled_record.eligible_token_count == 2
    assert "output_scores" not in model.calls[0]
    assert model.calls[1]["output_scores"] is True
    assert model.calls[1]["return_dict_in_generate"] is True


def test_generated_token_sink_exposes_baseline_ids_without_changing_prediction_serialization():
    model = FakeGenerationModel()
    tokenizer = FakeTokenizer("{}")
    baseline_ids: list[int] = []
    generated_ids, _, record = generate_with_confidence(
        model,
        encoded_inputs={"input_ids": FakeTensor([10, 11])},
        tokenizer=tokenizer,
        max_new_tokens=1536,
        config=RuntimeConfidenceConfig(),
        context=None,
        generated_token_sink=lambda ids: baseline_ids.extend(ids),
    )
    assert generated_ids == baseline_ids == [5, 6]
    assert record is None


def test_student_engine_opt_in_sidecar_keeps_prediction_content_unchanged():
    graph = medical_graph(document_id=None)
    sample = DatasetSample(
        id="validation-1",
        source="fixture",
        text="The patient has flu.",
        source_metadata={},
        gold_graph=graph,
        split="validation",
    )
    response = graph.model_dump_json(exclude_none=False)
    disabled_model = FakeGenerationModel()
    enabled_model = FakeGenerationModel()
    disabled = StudentInferenceEngine(
        model=disabled_model,
        tokenizer=FakeTokenizer(response),
    ).predict(sample)
    enabled = StudentInferenceEngine(
        model=enabled_model,
        tokenizer=FakeTokenizer(response),
    ).predict_with_confidence(
        sample,
        confidence_config=RuntimeConfidenceConfig(enabled=True),
        confidence_context=context(),
    )

    assert enabled[0].model_dump(exclude={"latency_ms"}) == disabled.model_dump(
        exclude={"latency_ms"}
    )
    assert enabled[1] is not None
    assert enabled[1].status is SignalStatus.AVAILABLE
    assert enabled[1].parsing_outcome == "parsed"
    assert enabled[1].ontology_outcome == "valid"


@pytest.mark.parametrize("engine_kind", ["text_only_kd", "ontology_aware_kd"])
def test_kd_student_engines_share_the_opt_in_confidence_boundary(engine_kind):
    graph = medical_graph(document_id=None)
    sample = DatasetSample(
        id="validation-kd",
        source="fixture",
        text="The patient has flu.",
        source_metadata={},
        gold_graph=graph,
        split="validation",
    )
    tokenizer = FakeTokenizer(graph.model_dump_json(exclude_none=False))
    kwargs = {"model": FakeGenerationModel(), "tokenizer": tokenizer}
    if engine_kind == "text_only_kd":
        engine = StudentKDTextOnlyInferenceEngine(**kwargs)
    else:
        engine = StudentKDInferenceEngine(
            **kwargs,
            retriever=RecordingRetriever(),
        )

    prediction, evidence = engine.predict_with_confidence(
        sample,
        confidence_config=RuntimeConfidenceConfig(enabled=True),
        confidence_context=context("validation-kd"),
    )

    assert prediction.sample_id == "validation-kd"
    assert evidence is not None
    assert evidence.status is SignalStatus.AVAILABLE
    assert evidence.generated_token_count == 2


def test_unavailable_and_unsupported_runtime_evidence_are_explicit():
    unavailable = collect_generation_confidence(
        context=context(),
        prompt_token_count=2,
        generated_token_ids=[5, 6],
        score_vectors=None,
        config=RuntimeConfidenceConfig(enabled=True),
    )
    assert unavailable.status is SignalStatus.UNAVAILABLE
    assert unavailable.generated_token_ids == (5, 6)
    assert unavailable.unavailable_reason == "generation_runtime_did_not_emit_score_distributions"

    with pytest.raises(RuntimeConfidenceError, match="raw-logit"):
        generate_with_confidence(
            FakeGenerationModel(),
            encoded_inputs={"input_ids": FakeTensor([10, 11])},
            tokenizer=FakeTokenizer("{}"),
            max_new_tokens=1536,
            config=RuntimeConfidenceConfig(
                enabled=True, score_source=RuntimeScoreSource.RAW_MODEL_LOGITS
            ),
            context=context(),
        )
    with pytest.raises(Exception, match="only greedy"):
        RuntimeConfidenceConfig(enabled=True, generation_mode="sampling")


def test_eos_and_special_token_policy_and_empty_generation():
    record = collect_generation_confidence(
        context=context(),
        prompt_token_count=2,
        generated_token_ids=[2],
        score_vectors=[[0.0, -1.0, 2.0]],
        config=RuntimeConfidenceConfig(enabled=True),
        eos_token_id=2,
        special_token_ids=(2, 0),
    )
    assert record.status is SignalStatus.UNAVAILABLE
    assert record.unavailable_reason == "no_eligible_generated_tokens"
    assert record.generated_token_ids == (2,)

    with pytest.raises(RuntimeConfidenceError, match="selected generated token"):
        collect_generation_confidence(
            context=context(),
            prompt_token_count=2,
            generated_token_ids=[5],
            score_vectors=[[0.0, 1.0, -math.inf, -math.inf, -math.inf, -math.inf]],
            config=RuntimeConfidenceConfig(enabled=True),
        )


def test_confidence_bundle_round_trip_and_archive_tamper_detection(tmp_path):
    record = collect_generation_confidence(
        context=context(),
        prompt_token_count=2,
        generated_token_ids=[5],
        score_vectors=[[0.0, 1.0, -math.inf, -math.inf, -math.inf, 2.0]],
        config=RuntimeConfidenceConfig(enabled=True),
    )
    record = attach_instrumentation_equivalence(record, [5])
    prediction = {"sample_id": record.context.sample_id, "status": "VALID"}
    prediction_bytes = (stable_json(prediction_row(record, prediction=prediction)) + "\n").encode()
    bundle = tmp_path / "bundle"
    manifest = export_confidence_bundle(
        bundle,
        run_id="run-1",
        source_commit="a" * 40,
        records=[record],
        runtime_manifest={"synthetic_evidence_only": True, "score_source": "processed"},
        predictions_bytes=prediction_bytes,
    )
    assert verify_confidence_bundle(bundle).model_dump() == manifest.model_dump()

    archive = tmp_path / "confidence.zip"
    with zipfile.ZipFile(archive, "w") as output:
        for path in bundle.iterdir():
            output.write(path, path.name)
    extracted = tmp_path / "extracted"
    assert verify_confidence_archive(archive, extracted).run_id == "run-1"

    (bundle / "confidence_records.jsonl").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(RuntimeConfidenceError, match="checksum"):
        verify_confidence_bundle(bundle)


def test_confidence_archive_rejects_unsafe_members(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("../escape", "not allowed")
    with pytest.raises(RuntimeConfidenceError, match="unsafe"):
        verify_confidence_archive(archive, tmp_path / "out")


def test_confidence_archive_rejects_duplicate_members(tmp_path):
    archive = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("confidence_manifest.json", "{}")
        output.writestr("confidence_records.jsonl", "")
        output.writestr("confidence_records.jsonl", "duplicate")
    with pytest.raises(RuntimeConfidenceError, match="duplicate"):
        verify_confidence_archive(archive, tmp_path / "out")


def test_confidence_archive_does_not_follow_existing_output_links(tmp_path):
    archive = tmp_path / "link.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("confidence_manifest.json", "{}")
    destination = tmp_path / "out"
    linked = tmp_path / "linked"
    linked.mkdir()
    destination.symlink_to(linked, target_is_directory=True)
    with pytest.raises(RuntimeConfidenceError, match="symlink"):
        verify_confidence_archive(archive, destination)


def test_prediction_binding_recomputes_aggregates_and_rejects_tampering(tmp_path):
    record = collect_generation_confidence(
        context=context(),
        prompt_token_count=2,
        generated_token_ids=[5, 6],
        score_vectors=[
            [0.0, -1.0, -math.inf, -math.inf, -math.inf, 2.0, -2.0],
            [1.0, -math.inf, 0.0, -math.inf, -math.inf, -math.inf, 3.0],
        ],
        config=RuntimeConfidenceConfig(enabled=True),
    )
    record = attach_instrumentation_equivalence(record, [5, 6])
    row = prediction_row(record)
    prediction_bytes = (stable_json(row) + "\n").encode()
    bundle = tmp_path / "bundle"
    export_confidence_bundle(
        bundle,
        run_id="run-1",
        source_commit="a" * 40,
        records=[record],
        runtime_manifest={"synthetic_evidence_only": True},
        predictions_bytes=prediction_bytes,
    )
    assert verify_confidence_bundle(bundle).prediction_binding is True
    tampered = record.model_copy(update={"sequence_log_probability": 0.0})
    records_bytes = (stable_json(tampered) + "\n").encode()
    (bundle / "confidence_records.jsonl").write_bytes(records_bytes)
    manifest = json.loads((bundle / "confidence_manifest.json").read_text())
    manifest["files"][0]["sha256"] = bytes_sha256(records_bytes)
    manifest["files"][0]["size_bytes"] = len(records_bytes)
    (bundle / "confidence_manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
    )
    with pytest.raises(RuntimeConfidenceError, match="aggregate mismatch"):
        verify_confidence_bundle(bundle)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("prediction_sha256", "prediction content identity mismatch"),
        ("adapter_identity", "prediction adapter_identity mismatch"),
        ("score_source", "prediction score source mismatch"),
        ("score_definition", "prediction score definition mismatch"),
        ("instrumented_generated_token_ids", "instrumented token identity mismatch"),
        ("instrumentation_equivalence", "instrumentation equivalence mismatch"),
    ],
)
def test_prediction_bound_rows_reject_identity_and_equivalence_substitution(
    tmp_path, mutation, message
):
    record = collect_generation_confidence(
        context=context(),
        prompt_token_count=2,
        generated_token_ids=[5],
        score_vectors=[[0.0, 1.0, -math.inf, -math.inf, -math.inf, 2.0]],
        config=RuntimeConfidenceConfig(enabled=True),
    )
    record = attach_instrumentation_equivalence(record, [5])
    row = prediction_row(record)
    if mutation == "prediction_sha256":
        row[mutation] = "f" * 64
    elif mutation == "adapter_identity":
        row[mutation] = "substituted-adapter"
    elif mutation == "instrumented_generated_token_ids":
        row[mutation] = [999]
    elif mutation == "score_source":
        row[mutation] = "raw_model_logits"
    elif mutation == "score_definition":
        row[mutation] = "incorrect-definition"
    else:
        row[mutation] = False
    bundle = tmp_path / "bundle"
    export_confidence_bundle(
        bundle,
        run_id="run-1",
        source_commit="a" * 40,
        records=[record],
        runtime_manifest={"synthetic_evidence_only": True},
        predictions_bytes=(stable_json(row) + "\n").encode(),
    )
    with pytest.raises(RuntimeConfidenceError, match=message):
        verify_confidence_bundle(bundle)


def test_expected_execution_identity_and_missing_sample_are_rejected(tmp_path):
    record = collect_generation_confidence(
        context=context(),
        prompt_token_count=2,
        generated_token_ids=[5],
        score_vectors=[[0.0, 1.0, -math.inf, -math.inf, -math.inf, 2.0]],
        config=RuntimeConfidenceConfig(enabled=True),
    )
    record = attach_instrumentation_equivalence(record, [5])
    row = prediction_row(record)
    bundle = tmp_path / "bundle"
    export_confidence_bundle(
        bundle,
        run_id="run-1",
        source_commit="a" * 40,
        records=[record],
        runtime_manifest={"synthetic_evidence_only": True, "model_revision": "expected"},
        predictions_bytes=(stable_json(row) + "\n").encode(),
    )
    from medtext2kg.student.runtime_confidence import ConfidenceExpectedIdentity

    expected = ConfidenceExpectedIdentity(
        source_commit="a" * 40,
        conditions=("A",),
        sample_ids=("sample-1",),
        model_revision="expected",
        adapter_identities={"A": record.context.adapter_identity},
    )
    assert verify_confidence_bundle(bundle, expected=expected).run_id == "run-1"
    with pytest.raises(RuntimeConfidenceError, match="source commit"):
        verify_confidence_bundle(
            bundle, expected=expected.model_copy(update={"source_commit": "b" * 40})
        )
    (bundle / "predictions.jsonl").write_text("", encoding="utf-8")
    manifest = json.loads((bundle / "confidence_manifest.json").read_text())
    manifest["files"][2]["sha256"] = bytes_sha256(b"")
    manifest["files"][2]["size_bytes"] = 0
    (bundle / "confidence_manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
    )
    with pytest.raises(RuntimeConfidenceError, match="coverage"):
        verify_confidence_bundle(bundle)


def test_recomputed_manifest_cannot_hide_token_count_or_score_source_errors(tmp_path):
    record = collect_generation_confidence(
        context=context(),
        prompt_token_count=2,
        generated_token_ids=[5],
        score_vectors=[[0.0, 1.0, -math.inf, -math.inf, -math.inf, 2.0]],
        config=RuntimeConfidenceConfig(enabled=True),
    )
    record = attach_instrumentation_equivalence(record, [5])
    row = prediction_row(record)
    bundle = tmp_path / "bundle"
    export_confidence_bundle(
        bundle,
        run_id="run-1",
        source_commit="a" * 40,
        records=[record],
        runtime_manifest={"synthetic_evidence_only": True},
        predictions_bytes=(stable_json(row) + "\n").encode(),
    )
    malformed = record.model_copy(update={"generated_token_count": 2})
    malformed_bytes = (stable_json(malformed) + "\n").encode()
    (bundle / "confidence_records.jsonl").write_bytes(malformed_bytes)
    manifest = json.loads((bundle / "confidence_manifest.json").read_text())
    manifest["files"][0]["sha256"] = bytes_sha256(malformed_bytes)
    manifest["files"][0]["size_bytes"] = len(malformed_bytes)
    (bundle / "confidence_manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
    )
    with pytest.raises(Exception, match="generated token count"):
        verify_confidence_bundle(bundle)

    raw_misclassified = record.model_copy(update={"raw_logits_available": True})
    export_confidence_bundle(
        bundle,
        run_id="run-1",
        source_commit="a" * 40,
        records=[raw_misclassified],
        runtime_manifest={"synthetic_evidence_only": True},
        predictions_bytes=(stable_json(row) + "\n").encode(),
    )
    with pytest.raises(RuntimeConfidenceError, match="processed score evidence"):
        verify_confidence_bundle(bundle)
