"""Unit tests for ConfidenceScorer multi-dimensional scoring (R4-04)."""

import pytest

from medtext2kg.graphir.models import GraphEdge, GraphIRDocument, GraphNode
from medtext2kg.safety.confidence import ConfidenceScorer, ConfidenceWeights


def test_confidence_weights_validation():
    # Valid default weights sum to 1.0
    w = ConfidenceWeights(
        w_extraction=0.4,
        w_res_source=0.2,
        w_res_target=0.2,
        w_ontology_prior=0.2,
    )
    assert w.w_extraction == 0.4

    # Invalid weights not summing to 1.0 must fail
    with pytest.raises(ValueError, match="must sum to 1.0"):
        ConfidenceWeights(
            w_extraction=0.5,
            w_res_source=0.3,
            w_res_target=0.3,
            w_ontology_prior=0.3,
        )


def test_tier_classification_thresholds():
    scorer = ConfidenceScorer(high_threshold=0.85, medium_threshold=0.65)

    assert scorer.classify_tier(0.95) == ("HIGH", "AUTO_APPROVED")
    assert scorer.classify_tier(0.85) == ("HIGH", "AUTO_APPROVED")
    assert scorer.classify_tier(0.84) == ("MEDIUM", "VERIFIED_WITH_WARNING")
    assert scorer.classify_tier(0.65) == ("MEDIUM", "VERIFIED_WITH_WARNING")
    assert scorer.classify_tier(0.64) == ("LOW", "PENDING_REVIEW")
    assert scorer.classify_tier(0.20) == ("LOW", "PENDING_REVIEW")


def test_compute_edge_score_exact_formula():
    scorer = ConfidenceScorer()

    # 0.4*1.0 + 0.2*1.0 + 0.2*1.0 + 0.2*1.0 = 1.0
    perfect_score = scorer.compute_edge_score(
        extraction_conf=1.0,
        res_source_conf=1.0,
        res_target_conf=1.0,
        ontology_prior=1.0,
    )
    assert perfect_score == 1.0

    # 0.4*0.5 + 0.2*0.0 + 0.2*0.0 + 0.2*0.5 = 0.2 + 0.1 = 0.3
    low_score = scorer.compute_edge_score(
        extraction_conf=0.5,
        res_source_conf=0.0,
        res_target_conf=0.0,
        ontology_prior=0.5,
    )
    assert low_score == 0.3


def test_score_node_resolved_vs_unresolved():
    scorer = ConfidenceScorer()

    resolved_node = GraphNode(
        id="disease:asthma",
        label="Disease",
        name="Bronchial Asthma",
        canonical_id="SNOMED:195967001",
        resolution_confidence=1.0,
        extraction_confidence=1.0,
    )
    scorer.score_node(resolved_node)
    assert resolved_node.confidence_level == "HIGH"
    assert resolved_node.review_status == "AUTO_APPROVED"
    assert resolved_node.confidence_score == 1.0

    unresolved_node = GraphNode(
        id="symptom:unknown_weird_ache",
        label="Symptom",
        name="Unknown Weird Ache",
        canonical_id=None,
        resolution_confidence=0.0,
        extraction_confidence=1.0,
    )
    scorer.score_node(unresolved_node)
    assert unresolved_node.confidence_level == "LOW"
    assert unresolved_node.review_status == "PENDING_REVIEW"
    assert unresolved_node.confidence_score == 0.5


def test_score_document_attaches_quarantine_metrics():
    scorer = ConfidenceScorer()

    high_doc = GraphIRDocument(
        document_id="doc-high",
        raw_text="Patient has asthma.",
        nodes=[
            GraphNode(
                id="patient:p1",
                label="Patient",
                name="Patient 1",
                extraction_confidence=1.0,
            ),
            GraphNode(
                id="disease:asthma",
                label="Disease",
                name="Asthma",
                canonical_id="SNOMED:195967001",
                resolution_confidence=1.0,
                extraction_confidence=1.0,
            ),
        ],
        edges=[
            GraphEdge(
                source_id="patient:p1",
                target_id="disease:asthma",
                relation_type="HAS_DISEASE",
                confidence=1.0,
            )
        ],
    )
    scorer.score_document(high_doc)
    assert high_doc.metadata["confidence_summary"]["quarantine_required"] is False
    assert high_doc.metadata["confidence_summary"]["low_count"] == 0

    low_doc = GraphIRDocument(
        document_id="doc-low",
        raw_text="Patient may have vague ailment.",
        nodes=[
            GraphNode(
                id="patient:p1",
                label="Patient",
                name="Patient 1",
                extraction_confidence=1.0,
            ),
            GraphNode(
                id="disease:vague_thing",
                label="Disease",
                name="Vague Thing",
                canonical_id=None,
                resolution_confidence=0.0,
            ),
        ],
        edges=[
            GraphEdge(
                source_id="patient:p1",
                target_id="disease:vague_thing",
                relation_type="UNKNOWN_REL",
                confidence=0.4,
            )
        ],
    )
    scorer.score_document(low_doc)
    assert low_doc.metadata["confidence_summary"]["quarantine_required"] is True
    assert low_doc.metadata["confidence_summary"]["low_count"] >= 1


@pytest.mark.parametrize("label", ["Patient", "Disease", "Symptom"])
@pytest.mark.parametrize("confidence", [None, 0.0, 0.1])
def test_low_or_missing_extraction_confidence_cannot_be_auto_approved(label, confidence):
    payload = {
        "id": "item",
        "label": label,
        "name": "Synthetic item",
        "canonical_id": "SNOMED:12345",
        "resolution_confidence": 1.0,
        "confidence_score": 1.0,
        "confidence_level": "HIGH",
        "review_status": "MANUAL_APPROVED",
    }
    if confidence is not None:
        payload["confidence"] = confidence
    doc = GraphIRDocument.from_model_output({"nodes": [payload], "edges": []})
    scorer = ConfidenceScorer()
    scorer.score_document(doc)
    node = doc.nodes[0]
    assert node.extraction_confidence == (confidence if confidence is not None else 0.0)
    assert node.confidence_level == "LOW"
    assert node.review_status == "PENDING_REVIEW"
    assert doc.metadata["confidence_summary"]["quarantine_required"] is True
    score = node.confidence_score
    scorer.score_document(doc)
    assert node.confidence_score == score


def test_empty_document_has_no_perfect_confidence():
    doc = GraphIRDocument(document_id="empty", raw_text="No clinical entities.")
    ConfidenceScorer().score_document(doc)
    assert doc.metadata["confidence_summary"]["mean_confidence"] == 0.0
    assert doc.metadata["confidence_summary"]["high_count"] == 0


def test_canonical_identity_without_resolution_does_not_imply_certainty():
    node = GraphNode(
        id="item",
        label="Disease",
        name="Synthetic item",
        canonical_id="SNOMED:12345",
        extraction_confidence=1.0,
    )
    ConfidenceScorer().score_node(node)
    assert node.confidence_score == 0.5
    assert node.review_status == "PENDING_REVIEW"


def test_low_extraction_endpoint_cannot_inflate_edge_confidence():
    source = GraphNode(
        id="source",
        label="Disease",
        name="Disease",
        extraction_confidence=0.0,
        resolution_confidence=1.0,
    )
    target = GraphNode(
        id="target",
        label="Symptom",
        name="Symptom",
        extraction_confidence=1.0,
        resolution_confidence=1.0,
    )
    edge = GraphEdge(
        source_id="source", target_id="target", relation_type="HAS_SYMPTOM", confidence=1.0
    )
    ConfidenceScorer().score_edge(edge, {"source": source, "target": target})
    assert edge.confidence_score == 0.8
    assert edge.review_status != "AUTO_APPROVED"
