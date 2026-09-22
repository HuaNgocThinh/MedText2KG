"""Graph IR parsing, serialization and identity invariants."""

import json

import pytest
from pydantic import ValidationError

from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation


def test_examples_round_trip(graph_example):
    graph = GraphIR.model_validate(graph_example)
    assert GraphIR.model_validate_json(graph.model_dump_json()) == graph
    payload = json.loads(graph.model_dump_json())
    assert payload["document_id"] == "doc_1"
    relation = graph.relations[0]
    assert relation.source == graph.entities[0].id
    assert relation.target == graph.entities[1].id
    assert isinstance(relation.source, str)
    assert relation.negated is False


@pytest.mark.parametrize("value", [0, 0.5, 1, None])
def test_confidence_valid(value):
    assert MedicalEntity(id="e1", type="Drug", confidence=value).confidence == value
    assert (
        MedicalRelation(source="e1", relation="TREATS", target="e2", confidence=value).confidence
        == value
    )


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan"), float("inf"), True, "0.5"])
def test_confidence_invalid(value):
    with pytest.raises(ValidationError):
        MedicalEntity(id="e1", type="Drug", confidence=value)
    with pytest.raises(ValidationError):
        MedicalRelation(source="e1", relation="TREATS", target="e2", confidence=value)


@pytest.mark.parametrize("endpoint", [123, {"id": "patient_1"}, "Hypertension", "missing", ""])
def test_relation_endpoints_must_be_string_ids(graph_example, endpoint):
    graph_example["relations"][0]["target"] = endpoint
    if isinstance(endpoint, str) and endpoint:
        graph = GraphIR.model_validate(graph_example)
        assert graph.relations[0].target == endpoint
    else:
        with pytest.raises(ValidationError):
            GraphIR.model_validate(graph_example)


def test_cross_record_constraints_are_deferred_to_ontology_validator(graph_example):
    graph_example["entities"].append(graph_example["entities"][0])
    graph_example["relations"][0]["target"] = "missing"
    graph = GraphIR.model_validate(graph_example)
    assert graph.entities[0].id == graph.entities[-1].id
    assert graph.relations[0].target == "missing"


def test_provenance_and_takes_properties():
    relation = MedicalRelation(
        source="patient_1",
        relation="TAKES",
        target="drug_1",
        properties={"dose": 5, "unit": "mg", "frequency": "daily"},
        confidence=0.9,
        temporal="current",
        provenance={
            "document_id": "doc_1",
            "sentence_id": "sentence_1",
            "text_span": [0, 7],
            "source_text": "Patient takes amlodipine.",
        },
    )
    assert relation.provenance.text_span == (0, 7)
    assert MedicalRelation.model_validate_json(relation.model_dump_json()) == relation
    assert MedicalEntity(id="e1", type="Patient", provenance={}).provenance.document_id is None


def test_mutable_defaults_are_independent():
    first, second = GraphIR(), GraphIR()
    first.metadata["test"] = True
    first.entities.append(MedicalEntity(id="p", type="Patient"))
    assert second.metadata == {}
    assert second.entities == []
