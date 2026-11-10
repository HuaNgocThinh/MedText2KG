"""Tests for Neo4jSink constraint creation, query generation, and idempotency."""

from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from medtext2kg.graphir.models import GraphEdge, GraphIRDocument, GraphNode
from medtext2kg.storage.neo4j_sink import (
    Neo4jSink,
    sanitize_label,
    sanitize_relation_type,
    serialize_properties,
)


def test_sanitize_label():
    assert sanitize_label("Disease") == "Disease"
    assert sanitize_label("Type-2-Diabetes") == "Type_2_Diabetes"
    assert sanitize_label("123Number") == "E_123Number"
    assert sanitize_label("") == "Entity"


def test_sanitize_relation_type():
    assert sanitize_relation_type("has_symptom") == "HAS_SYMPTOM"
    assert sanitize_relation_type("TREATED-BY") == "TREATED_BY"
    assert sanitize_relation_type("123Rel") == "REL_123REL"
    assert sanitize_relation_type("") == "RELATED_TO"


def test_serialize_properties():
    props = {
        "str_val": "hello",
        "int_val": 42,
        "float_val": 3.14,
        "bool_val": True,
        "list_val": ["a", "b"],
        "dict_val": {"nested": "value"},
        "none_val": None,
    }
    serialized = serialize_properties(props)
    assert serialized["str_val"] == "hello"
    assert serialized["int_val"] == 42
    assert serialized["float_val"] == 3.14
    assert serialized["bool_val"] is True
    assert serialized["list_val"] == ["a", "b"]
    assert '{"nested": "value"}' in serialized["dict_val"]
    assert "none_val" not in serialized


def test_neo4j_sink_init_constraints_mock():
    mock_driver = MagicMock()
    mock_session = MagicMock()
    mock_driver.session.return_value.__enter__.return_value = mock_session

    sink = Neo4jSink(driver=mock_driver)
    sink.init_constraints()

    # 1 DROP legacy constraint + 2 CREATE constraints (Entity single, Document composite)
    assert mock_session.run.call_count == 3
    executed_queries = [call.args[0] for call in mock_session.run.call_args_list]
    assert any("FOR (n:Entity) REQUIRE n.id IS UNIQUE" in q for q in executed_queries)
    assert any("FOR (d:Document) REQUIRE (d.tenant_id, d.id) IS UNIQUE" in q for q in executed_queries)
    assert any("DROP CONSTRAINT document_id_unique IF EXISTS" in q for q in executed_queries)


def test_neo4j_sink_ingest_document_mock():
    mock_driver = MagicMock()
    mock_session = MagicMock()
    mock_driver.session.return_value.__enter__.return_value = mock_session

    # execute_write invokes the callback with mock transaction
    mock_tx = MagicMock()
    mock_session.execute_write.side_effect = lambda fn, *args: fn(mock_tx, *args)

    doc = GraphIRDocument(
        document_id="doc-test-1",
        raw_text="Patient has asthma treated with albuterol.",
        nodes=[
            GraphNode(id="patient:p1", label="Patient", name="Patient 1"),
            GraphNode(id="disease:asthma", label="Disease", name="Asthma"),
            GraphNode(id="drug:albuterol", label="Drug", name="Albuterol"),
        ],
        edges=[
            GraphEdge(
                source_id="patient:p1",
                target_id="disease:asthma",
                relation_type="HAS_DISEASE",
                confidence=0.98,
            ),
            GraphEdge(
                source_id="drug:albuterol",
                target_id="disease:asthma",
                relation_type="TREATS",
                confidence=0.95,
            ),
        ],
    )

    sink = Neo4jSink(driver=mock_driver)
    result = sink.ingest_document(doc)

    assert result["document_id"] == "doc-test-1"
    assert result["nodes_ingested"] == 3
    assert result["edges_ingested"] == 2
    assert result["status"] == "success"

    # Verify tx.run calls
    tx_calls = mock_tx.run.call_args_list
    assert len(tx_calls) >= 1 + 3 * 2 + 2  # Doc + 3*(Entity+Mentions) + 2*Relations


def test_neo4j_sink_context_manager():
    mock_driver = MagicMock()
    with Neo4jSink(driver=mock_driver) as sink:
        assert not sink._closed
    # Doesn't close unowned driver
    mock_driver.close.assert_not_called()


@pytest.mark.integration
def test_neo4j_sink_live_idempotency(neo4j_client):
    """Test against a real Neo4j instance: ensure repeated ingestion is idempotent."""
    sink = Neo4jSink(driver=neo4j_client.driver)
    sink.init_constraints()

    suffix = uuid4().hex[:8]
    doc_id = f"int-doc-{suffix}"
    d_id = f"disease:int_diabetes_{suffix}"
    dr_id = f"drug:int_metformin_{suffix}"

    doc = GraphIRDocument(
        document_id=doc_id,
        raw_text="Patient has diabetes managed with metformin.",
        nodes=[
            GraphNode(id=d_id, label="Disease", name=f"Diabetes {suffix}"),
            GraphNode(id=dr_id, label="Drug", name=f"Metformin {suffix}"),
        ],
        edges=[
            GraphEdge(
                source_id=dr_id,
                target_id=d_id,
                relation_type="TREATS",
                confidence=0.99,
            )
        ],
    )

    try:
        # First ingestion
        res1 = sink.ingest_document(doc)
        assert res1["status"] == "success"

        # Count nodes in Neo4j
        records = neo4j_client.execute_read(
            "MATCH (e:Entity) WHERE e.id IN [$d_id, $dr_id] RETURN count(e) AS count",
            {"d_id": d_id, "dr_id": dr_id},
        )
        assert records[0]["count"] == 2

        # Second ingestion of the EXACT same document
        res2 = sink.ingest_document(doc)
        assert res2["status"] == "success"

        # Count must remain exactly 2 (NO duplicates)
        records_after = neo4j_client.execute_read(
            "MATCH (e:Entity) WHERE e.id IN [$d_id, $dr_id] RETURN count(e) AS count",
            {"d_id": d_id, "dr_id": dr_id},
        )
        assert records_after[0]["count"] == 2

        # Relationship count must also remain exactly 1
        rel_query = (
            "MATCH (s:Entity {id: $dr_id})-[r:TREATS]->(t:Entity {id: $d_id}) "
            "RETURN count(r) AS count"
        )
        rel_records = neo4j_client.execute_read(rel_query, {"d_id": d_id, "dr_id": dr_id})
        assert rel_records[0]["count"] == 1

    finally:
        # Cleanup
        cleanup_query = (
            "MATCH (d:Document {id: $doc_id}) DETACH DELETE d\n"
            "WITH 1 AS dummy\n"
            "MATCH (e:Entity) WHERE e.id IN [$d_id, $dr_id] DETACH DELETE e"
        )
        neo4j_client.execute_write(
            cleanup_query,
            {"doc_id": doc_id, "d_id": d_id, "dr_id": dr_id},
        )
