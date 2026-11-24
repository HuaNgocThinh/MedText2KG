"""Unit tests for GraphIR models and transformation functions."""

import pytest
from pydantic import ValidationError

from medtext2kg.graphir.models import (
    GraphEdge,
    GraphIRDocument,
    GraphNode,
    normalize_node_id,
)


def test_normalize_node_id():
    """Verify identifier normalization with various input formats."""
    assert normalize_node_id("Disease", "Asthma") == "disease:asthma"
    assert (
        normalize_node_id("Disease", "Type 2 Diabetes Mellitus")
        == "disease:type_2_diabetes_mellitus"
    )
    assert normalize_node_id("Drug", "Aspirin 81mg") == "drug:aspirin_81mg"
    assert normalize_node_id("Disease", "disease:asthma") == "disease:asthma"
    assert normalize_node_id("Symptom", "Fever & Chills") == "symptom:fever_chills"


def test_graph_node_creation():
    """Verify GraphNode creation, defaults, and validation."""
    node = GraphNode(
        id="disease:asthma",
        label="Disease",
        name="Asthma",
        properties={"severity": "mild"},
        provenance_span="history of mild asthma",
    )
    assert node.id == "disease:asthma"
    assert node.label == "Disease"
    assert node.name == "Asthma"
    assert node.properties == {"severity": "mild"}
    assert node.provenance_span == "history of mild asthma"

    with pytest.raises(ValidationError):
        GraphNode(id="   ", label="Disease", name="Asthma")


def test_graph_edge_creation():
    """Verify GraphEdge creation and confidence constraints."""
    edge = GraphEdge(
        source_id="patient:1",
        target_id="disease:asthma",
        relation_type="HAS_DISEASE",
        confidence=0.95,
        properties={"negated": False},
    )
    assert edge.source_id == "patient:1"
    assert edge.target_id == "disease:asthma"
    assert edge.relation_type == "HAS_DISEASE"
    assert edge.confidence == 0.95
    assert edge.properties["negated"] is False

    with pytest.raises(ValidationError):
        GraphEdge(
            source_id="patient:1",
            target_id="disease:asthma",
            relation_type="HAS_DISEASE",
            confidence=1.5,
        )

    with pytest.raises(ValidationError):
        GraphEdge(
            source_id="patient:1",
            target_id="disease:asthma",
            relation_type="",
        )


def test_graph_ir_document_serialization():
    """Verify GraphIRDocument serialization to dictionary."""
    node = GraphNode(id="disease:covid19", label="Disease", name="COVID-19")
    doc = GraphIRDocument(
        document_id="doc-123",
        raw_text="Patient diagnosed with COVID-19.",
        nodes=[node],
        edges=[],
        metadata={"source": "ehr"},
    )
    data = doc.to_dict()
    assert data["document_id"] == "doc-123"
    assert data["raw_text"] == "Patient diagnosed with COVID-19."
    assert len(data["nodes"]) == 1
    assert data["nodes"][0]["id"] == "disease:covid19"
    assert data["metadata"]["source"] == "ehr"


def test_from_model_output_direct_format():
    """Verify from_model_output with direct nodes and edges format."""
    raw = {
        "document_id": "test-doc-1",
        "raw_text": "Patient has fever.",
        "nodes": [
            {"id": "patient:p1", "label": "Patient", "name": "Patient 1"},
            {"id": "symptom:fever", "label": "Symptom", "name": "Fever"},
        ],
        "edges": [
            {
                "source_id": "patient:p1",
                "target_id": "symptom:fever",
                "relation_type": "HAS_SYMPTOM",
                "confidence": 0.9,
            }
        ],
    }
    doc = GraphIRDocument.from_model_output(raw)
    assert doc.document_id == "test-doc-1"
    assert len(doc.nodes) == 2
    assert len(doc.edges) == 1
    assert doc.edges[0].source_id == "patient:p1"
    assert doc.edges[0].target_id == "symptom:fever"
    assert doc.edges[0].relation_type == "HAS_SYMPTOM"


def test_from_model_output_entities_relations_format():
    """Verify from_model_output converts legacy entities/relations format."""
    raw = {
        "entities": [
            {
                "id": "e1",
                "type": "Patient",
                "canonical_name": "Patient 42",
            },
            {
                "id": "e2",
                "type": "Disease",
                "canonical_name": "Hypertension",
                "concept_id": "C0020538",
            },
            {
                "id": "e3",
                "type": "Drug",
                "canonical_name": "Amlodipine",
            },
        ],
        "relations": [
            {
                "source": "e1",
                "relation": "HAS_DISEASE",
                "target": "e2",
                "confidence": 0.98,
            },
            {
                "source": "e3",
                "relation": "TREATS",
                "target": "e2",
                "confidence": 0.95,
            },
        ],
    }
    doc = GraphIRDocument.from_model_output(
        raw,
        raw_text="Patient 42 has Hypertension treated by Amlodipine.",
        document_id="doc-42",
    )
    assert doc.document_id == "doc-42"
    assert len(doc.nodes) == 3
    assert len(doc.edges) == 2

    node_ids = {n.id for n in doc.nodes}
    assert "patient:patient_42" in node_ids
    assert "disease:hypertension" in node_ids
    assert "drug:amlodipine" in node_ids

    # Verify edge source and target IDs were translated from e1, e2, e3 to normalized IDs
    edge_pairs = {(e.source_id, e.relation_type, e.target_id) for e in doc.edges}
    assert (
        "patient:patient_42",
        "HAS_DISEASE",
        "disease:hypertension",
    ) in edge_pairs
    assert (
        "drug:amlodipine",
        "TREATS",
        "disease:hypertension",
    ) in edge_pairs


def test_from_model_output_nested_graph():
    """Verify from_model_output parses predictions with nested graph key."""
    raw = {
        "sample_id": "sample-1",
        "graph": {
            "entities": [
                {"id": "d1", "type": "Disease", "canonical_name": "Diabetes"},
            ],
            "relations": [],
        },
    }
    doc = GraphIRDocument.from_model_output(raw, raw_text="Diabetes noted.")
    assert len(doc.nodes) == 1
    assert doc.nodes[0].id == "disease:diabetes"


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("confidence", [None, 0.0, 0.2, 0.9])
def test_model_output_preserves_extraction_confidence_and_distrusts_review(legacy, confidence):
    node = {
        "id": "item",
        "label": "Disease",
        "type": "Disease",
        "name": "Asthma",
        "confidence": confidence,
        "confidence_score": 1.0,
        "review_status": "MANUAL_APPROVED",
    }
    edge = {
        "source_id": "item",
        "target_id": "item",
        "source": "item",
        "target": "item",
        "relation_type": "ASSOCIATED_WITH",
        "relation": "ASSOCIATED_WITH",
        "confidence": confidence,
        "confidence_score": 1.0,
        "review_status": "MANUAL_APPROVED",
    }
    raw = {"entities" if legacy else "nodes": [node], "relations" if legacy else "edges": [edge]}
    doc = GraphIRDocument.from_model_output(raw)
    expected = confidence if confidence is not None else 0.0
    assert doc.nodes[0].extraction_confidence == expected
    assert doc.edges[0].confidence == expected
    assert doc.nodes[0].confidence_score == doc.edges[0].confidence_score == 0.0
    assert doc.nodes[0].review_status == doc.edges[0].review_status == "PENDING_REVIEW"


@pytest.mark.parametrize("confidence", [-0.1, 1.1, float("nan"), float("inf")])
@pytest.mark.parametrize("legacy", [False, True])
def test_invalid_model_confidence_is_rejected_not_clamped(confidence, legacy):
    node = {
        "id": "item",
        "label": "Disease",
        "type": "Disease",
        "name": "Asthma",
        "confidence": confidence,
    }
    with pytest.raises(ValidationError):
        GraphIRDocument.from_model_output({"entities" if legacy else "nodes": [node]})
    edge = {
        "source_id": "item",
        "target_id": "item",
        "source": "item",
        "target": "item",
        "relation_type": "ASSOCIATED_WITH",
        "relation": "ASSOCIATED_WITH",
        "confidence": confidence,
    }
    with pytest.raises(ValidationError):
        GraphIRDocument.from_model_output({"relations" if legacy else "edges": [edge]})


@pytest.mark.parametrize("legacy", [False, True])
def test_missing_model_predicate_is_rejected_not_invented(legacy):
    edge = {"source_id": "item", "target_id": "item", "source": "item", "target": "item"}
    with pytest.raises(ValidationError, match="relation_type cannot be empty"):
        GraphIRDocument.from_model_output({"relations" if legacy else "edges": [edge]})
