"""R3-07 deterministic taxonomy and sealed-split integrity tests."""

from pathlib import Path

import pytest

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.evaluation.r3_error_analysis import (
    R3_CANONICAL_STRATA,
    R3FailureMode,
    R3SealedTestAccessError,
    aggregate_failure_records,
    analyze_predictions,
    build_error_analysis_report,
    classify_failure,
    require_validation_analysis_path,
)
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from medtext2kg.student.models import StudentPrediction, StudentPredictionStatus
from medtext2kg.validation.ontology_validator import OntologyValidator
from tests.dataset_sample_factory import make_dataset_sample


def validation_sample(sample_id: str = "r3-validation-1") -> DatasetSample:
    return make_dataset_sample(sample_id).model_copy(update={"split": "validation"})


def student_prediction(sample: DatasetSample, graph: GraphIR | None = None) -> StudentPrediction:
    graph = graph or sample.gold_graph
    assert graph is not None
    validation = OntologyValidator(load_ontology()).validate(graph)
    status = (
        StudentPredictionStatus.VALID
        if validation.is_valid
        else StudentPredictionStatus.ONTOLOGY_INVALID
    )
    return StudentPrediction(
        sample_id=sample.id,
        status=status,
        raw_response=graph.model_dump_json(),
        graph=graph,
        validation=validation,
        latency_ms=1,
        error="ontology violation" if not validation.is_valid else None,
    )


def test_taxonomy_classifies_missing_graph_and_ontology_violation():
    sample = validation_sample()
    parse_error = StudentPrediction(
        sample_id=sample.id,
        status=StudentPredictionStatus.PARSE_ERROR,
        latency_ms=1,
        error="malformed JSON",
    )
    assert classify_failure(parse_error, sample) == (R3FailureMode.ENTITY_EXTRACTION_FAILURE,)

    assert sample.gold_graph is not None
    invalid_graph = sample.gold_graph.model_copy(
        update={
            "relations": [
                MedicalRelation(
                    source=sample.gold_graph.relations[0].source,
                    relation="TREATS",
                    target=sample.gold_graph.relations[0].target,
                ),
                *sample.gold_graph.relations[1:],
            ]
        }
    )
    modes = classify_failure(student_prediction(sample, invalid_graph), sample)
    assert R3FailureMode.ONTOLOGY_VIOLATION in modes


def test_taxonomy_classifies_extraction_grounding_relation_negation_and_hallucination():
    sample = validation_sample("taxonomy")
    assert sample.gold_graph is not None

    missing_graph = sample.gold_graph.model_copy(
        update={"entities": sample.gold_graph.entities[:1], "relations": []}
    )
    assert R3FailureMode.ENTITY_EXTRACTION_FAILURE in classify_failure(
        student_prediction(sample, missing_graph), sample
    )

    renamed = sample.gold_graph.entities[1].model_copy(
        update={"canonical_name": "Different symptom", "surface_form": "Different symptom"}
    )
    grounded_graph = sample.gold_graph.model_copy(
        update={
            "entities": [sample.gold_graph.entities[0], renamed, *sample.gold_graph.entities[2:]]
        }
    )
    assert R3FailureMode.ENTITY_GROUNDING_FAILURE in classify_failure(
        student_prediction(sample, grounded_graph), sample
    )

    negated_relation = sample.gold_graph.relations[0].model_copy(update={"negated": True})
    negated_graph = sample.gold_graph.model_copy(
        update={"relations": [negated_relation, *sample.gold_graph.relations[1:]]}
    )
    assert R3FailureMode.NEGATION_FAILURE in classify_failure(
        student_prediction(sample, negated_graph), sample
    )

    extra_entity = sample.gold_graph.entities[1].model_copy(
        update={"id": "symptom:hallucinated", "canonical_name": "Hallucinated"}
    )
    hallucinated_graph = sample.gold_graph.model_copy(
        update={
            "entities": [*sample.gold_graph.entities, extra_entity],
            "relations": [
                *sample.gold_graph.relations,
                MedicalRelation(
                    source=sample.gold_graph.entities[0].id,
                    relation="HAS_SYMPTOM",
                    target=extra_entity.id,
                ),
            ],
        }
    )
    assert R3FailureMode.HALLUCINATION in classify_failure(
        student_prediction(sample, hallucinated_graph), sample
    )


def test_aggregation_has_schema_and_all_canonical_strata():
    first = validation_sample("first").model_copy(
        update={"source_metadata": {"source_family": "hard_noisy"}}
    )
    second = validation_sample("second")
    report = build_error_analysis_report(
        analyze_predictions(
            [student_prediction(first), student_prediction(second)],
            [first, second],
            run_id="r3-06-fixture",
        )
    )
    assert report.test_split_accessed is False
    assert report.schema_version == 1
    assert [summary.stratum for summary in report.strata[:4]] == list(R3_CANONICAL_STRATA)
    assert report.strata[0].sample_count == 1
    assert set(report.strata[0].failure_counts) == {mode.value for mode in R3FailureMode}
    assert aggregate_failure_records(report.observations) == report.strata


def test_analysis_rejects_non_validation_samples_before_analysis():
    sample = validation_sample("sealed").model_copy(update={"split": "test"})
    with pytest.raises(ValueError, match="validation"):
        analyze_predictions([], [sample], run_id="should-fail")


def test_sealed_test_path_is_rejected_without_opening(tmp_path: Path):
    sealed = tmp_path / "r3_hard_benchmark_v1" / "test.jsonl"
    with pytest.raises(R3SealedTestAccessError):
        require_validation_analysis_path(sealed)
