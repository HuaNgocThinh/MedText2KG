"""Sealed-test safeguards and deterministic R2-08 comparison tests."""

from pathlib import Path

import pytest

from medtext2kg.datasets.loader import write_dataset_jsonl
from medtext2kg.datasets.models import DatasetSample
from medtext2kg.evaluation.comparison import (
    ErrorCategory,
    SampleMetricOutcome,
    analyze_prediction_error,
    build_sample_metric_outcomes,
    compare_paired_outcomes,
    exact_mcnemar_p_value,
    summarize_sample_metric_outcomes,
)
from medtext2kg.evaluation.protocol import (
    FINAL_EVALUATION_PROTOCOL_ID,
    SealedTestAccessError,
    authorize_test_access,
    load_authorized_test_samples,
    load_final_evaluation_protocol,
)
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.student.models import StudentPrediction, StudentPredictionStatus
from medtext2kg.validation.ontology_validator import OntologyValidator
from tests.filtering_fakes import medical_graph

PROTOCOL_PATH = Path("configs/experiments/r2_08_final_evaluation_v1.yaml")


def prediction(sample_id: str, graph=None) -> StudentPrediction:
    graph = graph or medical_graph(document_id=None)
    validation = OntologyValidator(load_ontology()).validate(graph)
    status = (
        StudentPredictionStatus.VALID
        if validation.is_valid
        else StudentPredictionStatus.ONTOLOGY_INVALID
    )
    return StudentPrediction(
        sample_id=sample_id,
        status=status,
        raw_response=graph.model_dump_json(),
        graph=graph,
        validation=validation,
        latency_ms=1,
        error=None if validation.is_valid else "Ontology invalid",
    )


def sample(sample_id: str, graph=None, *, split="test") -> DatasetSample:
    return DatasetSample(
        id=sample_id,
        source="fixture",
        text="The patient has flu.",
        gold_graph=graph or medical_graph(document_id=sample_id),
        split=split,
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


def test_final_protocol_schema_and_frozen_model_contracts():
    protocol = load_final_evaluation_protocol(PROTOCOL_PATH)

    assert protocol.protocol_id == FINAL_EVALUATION_PROTOCOL_ID
    assert protocol.status == "frozen"
    assert [model.label for model in protocol.models] == ["A", "B", "C"]
    assert [model.terminology for model in protocol.models] == [
        "Direct SFT",
        "Text-only response-level KD",
        "Ontology-aware response-level KD",
    ]
    assert all(model.generation.do_sample is False for model in protocol.models)
    assert all(model.generation.max_new_tokens == 1536 for model in protocol.models)
    assert protocol.models[1].training_dataset_sha256 == (
        "8a9d110fb63044fa54cfb34349e20001c6a07c6909dcac7d0d2740bb6cee0560"
    )
    assert protocol.models[2].adapter.adapter_model_sha256 == (
        "a0f32bccd240eb1e0ba45087ec19dffaa2ed5e7048bd06d32e4a308d8f136ded"
    )


def test_test_guard_defaults_closed_before_touching_requested_path(tmp_path):
    nonexistent = tmp_path / "does-not-exist.jsonl"

    with pytest.raises(SealedTestAccessError, match="allow_test"):
        load_authorized_test_samples(nonexistent)
    with pytest.raises(SealedTestAccessError, match="protocol_id"):
        load_authorized_test_samples(nonexistent, allow_test=True)
    assert not nonexistent.exists()


def test_test_guard_requires_matching_frozen_protocol_and_explicit_flag(tmp_path):
    fixture_path = tmp_path / "synthetic-final-evaluation-fixture.jsonl"
    write_dataset_jsonl([sample("fixture-1")], fixture_path)

    authorization = authorize_test_access(
        allow_test=True,
        protocol_id=FINAL_EVALUATION_PROTOCOL_ID,
        protocol_path=PROTOCOL_PATH,
    )
    loaded = load_authorized_test_samples(
        fixture_path,
        allow_test=True,
        protocol_id=FINAL_EVALUATION_PROTOCOL_ID,
        protocol_path=PROTOCOL_PATH,
    )

    assert authorization.protocol_id == FINAL_EVALUATION_PROTOCOL_ID
    assert [item.id for item in loaded] == ["fixture-1"]


def test_outcomes_reuse_exact_semantic_comparison():
    outcomes = build_sample_metric_outcomes(
        [prediction("sample-1")],
        [sample("sample-1")],
    )

    assert outcomes == [
        SampleMetricOutcome(
            sample_id="sample-1",
            generation_success=True,
            parse_success=True,
            ontology_valid=True,
            entity_exact_match=True,
            relation_exact_match=True,
            semantic_exact_match=True,
        )
    ]
    metrics = summarize_sample_metric_outcomes(outcomes)
    assert metrics.total_samples == 1
    assert metrics.semantic_exact_match_rate == 1


def test_paired_categories_and_mcnemar_counts_are_correct():
    first = [outcome("s1", True), outcome("s2", False), outcome("s3", True), outcome("s4", False)]
    second = [outcome("s1", True), outcome("s2", True), outcome("s3", False), outcome("s4", False)]

    comparison = compare_paired_outcomes(
        first,
        second,
        first_model="A",
        second_model="B",
    )

    assert comparison.both_correct == 1
    assert comparison.first_wrong_second_correct == 1
    assert comparison.first_correct_second_wrong == 1
    assert comparison.both_wrong == 1
    assert comparison.n01 == 1
    assert comparison.n10 == 1
    assert comparison.absolute_accuracy_difference == 0
    assert comparison.exact_mcnemar_p_value == 1
    assert exact_mcnemar_p_value(n01=3, n10=1) == 0.625


def test_error_analysis_uses_semantic_diffs_and_structural_categories():
    wrong_graph = medical_graph(
        target_type="Symptom",
        target_name="Flu",
        relation="HAS_DISEASE",
        document_id=None,
    )

    analysis = analyze_prediction_error(
        prediction("sample-1", wrong_graph),
        sample("sample-1"),
    )

    assert ErrorCategory.MISSING_ENTITY in analysis.categories
    assert ErrorCategory.EXTRA_ENTITY in analysis.categories
    assert ErrorCategory.WRONG_ENTITY_TYPE in analysis.categories
    assert ErrorCategory.MISSING_RELATION in analysis.categories
    assert ErrorCategory.EXTRA_RELATION in analysis.categories
    assert ErrorCategory.WRONG_ENDPOINT in analysis.categories
    assert ErrorCategory.ONTOLOGY_INVALID in analysis.categories
    assert ErrorCategory.SEMANTIC_MISMATCH in analysis.categories


def test_parse_failure_is_categorized_without_semantic_comparison():
    failed = StudentPrediction(
        sample_id="sample-1",
        status=StudentPredictionStatus.PARSE_ERROR,
        raw_response="not-json",
        latency_ms=1,
        error="Malformed JSON",
    )

    analysis = analyze_prediction_error(failed, sample("sample-1"))

    assert analysis.categories == [ErrorCategory.PARSE_FAILURE]
    assert analysis.semantic_comparison is None
