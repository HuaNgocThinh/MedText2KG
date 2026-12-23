"""Hermetic R6 checks for full-schema GraphIR evaluation semantics."""

from __future__ import annotations

import pytest

from medtext2kg.evaluation.full_schema import (
    FULL_SCHEMA_ENTITY_TYPES,
    FULL_SCHEMA_RELATION_ENDPOINTS,
    FULL_SCHEMA_RELATION_TYPES,
    validate_full_schema_graph,
)
from medtext2kg.evaluation.scoring import (
    MetricStatus,
    PredictionOutcome,
    ScoringError,
    score_graph_pair,
)
from medtext2kg.schemas.graph import GraphIR

pytestmark = pytest.mark.hermetic


def _full_graph(*, relation_override: str | None = None) -> GraphIR:
    entities = [
        {"id": "patient-1", "type": "Patient", "canonical_name": "Patient"},
        {"id": "disease-1", "type": "Disease", "canonical_name": "Hypertension"},
        {"id": "drug-1", "type": "Drug", "canonical_name": "Amlodipine"},
        {"id": "symptom-1", "type": "Symptom", "canonical_name": "Chest pain"},
        {"id": "test-1", "type": "Test", "canonical_name": "Blood pressure test"},
    ]
    relations = [
        {
            "id": "r-disease",
            "source": "patient-1",
            "relation": "HAS_DISEASE",
            "target": "disease-1",
        },
        {
            "id": "r-symptom",
            "source": "patient-1",
            "relation": "HAS_SYMPTOM",
            "target": "symptom-1",
        },
        {"id": "r-takes", "source": "patient-1", "relation": "TAKES", "target": "drug-1"},
        {"id": "r-treats", "source": "drug-1", "relation": "TREATS", "target": "disease-1"},
        {
            "id": "r-underwent",
            "source": "patient-1",
            "relation": "UNDERWENT_TEST",
            "target": "test-1",
        },
        {
            "id": "r-indicates",
            "source": "test-1",
            "relation": relation_override or "INDICATES",
            "target": "disease-1",
        },
    ]
    return GraphIR(document_id="r6-full-schema-fixture", entities=entities, relations=relations)


def test_full_schema_constants_are_the_frozen_five_by_six_contract():
    assert FULL_SCHEMA_ENTITY_TYPES == ("Patient", "Disease", "Drug", "Symptom", "Test")
    assert tuple(item[0] for item in FULL_SCHEMA_RELATION_ENDPOINTS) == (
        "HAS_DISEASE",
        "HAS_SYMPTOM",
        "TAKES",
        "TREATS",
        "UNDERWENT_TEST",
        "INDICATES",
    )
    assert FULL_SCHEMA_RELATION_TYPES == tuple(item[0] for item in FULL_SCHEMA_RELATION_ENDPOINTS)


def test_full_schema_graph_validates_all_entity_types_and_directed_relations():
    result = validate_full_schema_graph(_full_graph())

    assert result.is_valid
    assert result.errors == []


def test_full_schema_scoring_aggregates_test_and_new_relation_categories():
    score = score_graph_pair(_full_graph(), _full_graph())

    assert score.outcome is PredictionOutcome.SUCCESS
    assert score.entity_metrics["entity_full_f1_v1"].f1 == pytest.approx(1.0)
    assert score.relation_metrics["relation_full_f1_v1"].f1 == pytest.approx(1.0)
    assert score.entity_category_metrics["Test"].f1 == pytest.approx(1.0)
    assert score.relation_category_metrics["UNDERWENT_TEST"].f1 == pytest.approx(1.0)
    assert score.relation_category_metrics["INDICATES"].f1 == pytest.approx(1.0)


def test_full_schema_relation_direction_is_not_silently_reversed():
    reversed_relation = _full_graph(relation_override="UNDERWENT_TEST")
    score = score_graph_pair(_full_graph(), reversed_relation)

    assert score.outcome is PredictionOutcome.ONTOLOGY_INVALID
    assert score.relation_metrics["relation_full_f1_v1"].counts.model_dump() == {
        "tp": 5,
        "fp": 1,
        "fn": 1,
    }
    assert score.relation_metrics["relation_full_f1_v1"].f1 == pytest.approx(5 / 6)


def test_unknown_full_schema_type_is_rejected_and_reported():
    unknown = GraphIR(
        document_id="unknown-type",
        entities=[{"id": "x", "type": "LaboratoryFinding"}],
    )

    result = validate_full_schema_graph(unknown)
    assert not result.is_valid
    assert result.errors[0].code == "ENTITY_TYPE_NOT_ALLOWED"

    score = score_graph_pair(GraphIR(document_id="unknown-type"), unknown)
    assert score.outcome is PredictionOutcome.ONTOLOGY_INVALID


def test_zero_support_category_is_not_reported_as_perfect():
    patient_only = GraphIR(
        document_id="zero-support",
        entities=[{"id": "patient-1", "type": "Patient", "canonical_name": "Patient"}],
    )
    score = score_graph_pair(patient_only, patient_only)

    assert score.entity_category_metrics["Test"].status is MetricStatus.NOT_APPLICABLE
    assert score.relation_category_metrics["INDICATES"].status is MetricStatus.NOT_APPLICABLE
    assert score.entity_category_metrics["Test"].f1 is None
    assert score.relation_category_metrics["INDICATES"].f1 is None


def test_invalid_gold_graph_is_rejected_before_scoring():
    invalid_gold = GraphIR(
        document_id="invalid-gold",
        entities=[{"id": "patient-1", "type": "Patient"}],
        relations=[
            {
                "source": "patient-1",
                "relation": "INDICATES",
                "target": "patient-1",
            }
        ],
    )

    with pytest.raises(ScoringError, match="full R3 schema"):
        score_graph_pair(invalid_gold, GraphIR(document_id="invalid-gold"))
