"""Unit tests for SchemaValidator and dead-letter routing."""

from medtext2kg.graphir.models import GraphEdge, GraphIRDocument, GraphNode
from medtext2kg.validator.schema_validator import SchemaValidator


def test_validator_node_deduplication():
    validator = SchemaValidator(enforce_ontology_catalog=False)
    doc = GraphIRDocument(
        document_id="doc-dup",
        raw_text="Test",
        nodes=[
            GraphNode(id="disease:asthma", label="Disease", name="Asthma", properties={"p1": 1}),
            GraphNode(
                id="disease:asthma",
                label="Disease",
                name="Asthma Duplicate",
                properties={"p2": 2},
            ),
        ],
        edges=[],
    )

    clean_doc, report = validator.validate_document(doc)
    assert len(clean_doc.nodes) == 1
    assert clean_doc.nodes[0].id == "disease:asthma"
    assert clean_doc.nodes[0].properties == {"p1": 1, "p2": 2}
    assert report.dropped_nodes_count == 1
    assert len(report.warnings) == 1


def test_validator_edge_deduplication():
    validator = SchemaValidator(enforce_ontology_catalog=False)
    doc = GraphIRDocument(
        document_id="doc-edge-dup",
        raw_text="Test",
        nodes=[
            GraphNode(id="patient:p1", label="Patient", name="Patient 1"),
            GraphNode(id="disease:asthma", label="Disease", name="Asthma"),
        ],
        edges=[
            GraphEdge(
                source_id="patient:p1",
                target_id="disease:asthma",
                relation_type="HAS_DISEASE",
                confidence=0.8,
            ),
            GraphEdge(
                source_id="patient:p1",
                target_id="disease:asthma",
                relation_type="HAS_DISEASE",
                confidence=0.95,
            ),
        ],
    )

    clean_doc, report = validator.validate_document(doc)
    assert len(clean_doc.edges) == 1
    assert clean_doc.edges[0].confidence == 0.95


def test_validator_missing_endpoint_dead_letter():
    validator = SchemaValidator(enforce_ontology_catalog=False)
    doc = GraphIRDocument(
        document_id="doc-dead-letter",
        raw_text="Test",
        nodes=[
            GraphNode(id="patient:p1", label="Patient", name="Patient 1"),
        ],
        edges=[
            GraphEdge(
                source_id="patient:p1",
                target_id="disease:missing_disease",
                relation_type="HAS_DISEASE",
                confidence=0.9,
            ),
            GraphEdge(
                source_id="nonexistent:patient",
                target_id="patient:p1",
                relation_type="RELATED_TO",
                confidence=0.5,
            ),
        ],
    )

    clean_doc, report = validator.validate_document(doc)
    assert len(clean_doc.edges) == 0  # Both invalid edges were dropped
    assert len(report.dead_letter_edges) == 2
    assert not report.is_valid
    assert clean_doc.metadata["dead_letter_count"] == 2


def test_validator_ontology_catalog_violation():
    validator = SchemaValidator(enforce_ontology_catalog=True)
    doc = GraphIRDocument(
        document_id="doc-onto-fail",
        raw_text="Test",
        nodes=[
            GraphNode(id="patient:p1", label="Patient", name="Patient 1"),
            GraphNode(id="symptom:fever", label="Symptom", name="Fever"),
            GraphNode(id="disease:flu", label="Disease", name="Flu"),
        ],
        edges=[
            # Valid edge
            GraphEdge(
                source_id="patient:p1",
                target_id="symptom:fever",
                relation_type="HAS_SYMPTOM",
                confidence=0.9,
            ),
            # Invalid relation type not in catalog
            GraphEdge(
                source_id="patient:p1",
                target_id="disease:flu",
                relation_type="COMPLETELY_FAKE_RELATION",
                confidence=0.9,
            ),
        ],
    )

    clean_doc, report = validator.validate_document(doc)
    # The valid edge is preserved, the invalid edge is routed to dead-letter log
    assert len(clean_doc.edges) == 1
    assert clean_doc.edges[0].relation_type == "HAS_SYMPTOM"
    assert len(report.dead_letter_edges) == 1
    assert report.dead_letter_edges[0].edge.relation_type == "COMPLETELY_FAKE_RELATION"
