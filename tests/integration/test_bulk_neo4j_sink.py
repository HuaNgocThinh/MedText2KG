"""Integration tests for Neo4jSink.bulk_ingest_documents using Cypher UNWIND."""

import time
from uuid import uuid4

import pytest

from medtext2kg.graphir.models import GraphEdge, GraphIRDocument, GraphNode
from medtext2kg.storage.neo4j_sink import Neo4jSink


def test_bulk_ingest_empty_batch():
    sink = Neo4jSink()
    result = sink.bulk_ingest_documents([])
    assert result["documents_ingested"] == 0
    assert result["nodes_ingested"] == 0
    assert result["edges_ingested"] == 0
    assert result["status"] == "success"


@pytest.mark.integration
def test_bulk_ingest_live_neo4j_and_idempotency(neo4j_client):
    """Test bulk ingestion of multiple documents, canonical entity merging, and idempotency."""
    sink = Neo4jSink(driver=neo4j_client.driver)
    sink.init_constraints()

    run_suffix = uuid4().hex[:8]
    doc1_id = f"bulk-doc-1-{run_suffix}"
    doc2_id = f"bulk-doc-2-{run_suffix}"
    canonical_headache = f"SNOMED:TEST_HEADACHE_{run_suffix}"
    drug_id = f"drug:aspirin_{run_suffix}"

    doc1 = GraphIRDocument(
        document_id=doc1_id,
        raw_text="Patient reports severe headache.",
        nodes=[
            GraphNode(
                id=f"symptom:headache_{run_suffix}",
                label="Symptom",
                name="Headache",
                canonical_id=canonical_headache,
                raw_mention="headache",
                resolution_confidence=0.98,
            )
        ],
        edges=[],
    )

    doc2 = GraphIRDocument(
        document_id=doc2_id,
        raw_text="Patient has persistent cephalalgia treated with aspirin.",
        nodes=[
            GraphNode(
                id=f"symptom:cephalalgia_{run_suffix}",
                label="Symptom",
                name="Headache",
                canonical_id=canonical_headache,
                raw_mention="cephalalgia",
                resolution_confidence=0.98,
            ),
            GraphNode(
                id=drug_id,
                label="Drug",
                name="Aspirin",
                canonical_id=f"SNOMED:TEST_ASPIRIN_{run_suffix}",
                raw_mention="aspirin",
                resolution_confidence=0.99,
            ),
        ],
        edges=[
            GraphEdge(
                source_id=drug_id,
                target_id=f"symptom:cephalalgia_{run_suffix}",
                relation_type="TREATS",
                confidence=0.95,
            )
        ],
    )

    try:
        # 1. First bulk ingestion
        start_time = time.perf_counter()
        res1 = sink.bulk_ingest_documents([doc1, doc2])
        duration = time.perf_counter() - start_time

        assert res1["status"] == "success"
        assert res1["documents_ingested"] == 2
        assert res1["nodes_ingested"] == 2  # 1 Headache + 1 Aspirin
        assert res1["edges_ingested"] == 1
        assert duration < 5.0

        # Query Neo4j to verify canonical entity merging
        headache_records = neo4j_client.execute_read(
            "MATCH (e:Entity {id: $cid}) RETURN e.aliases_observed AS aliases, count(e) AS cnt",
            {"cid": canonical_headache},
        )
        assert len(headache_records) == 1
        assert headache_records[0]["cnt"] == 1
        observed = headache_records[0]["aliases"]
        assert "headache" in observed
        assert "cephalalgia" in observed

        # Check document MENTIONS links
        mentions_records = neo4j_client.execute_read(
            "MATCH (d:Document)-[r:MENTIONS]->(e:Entity {id: $cid}) "
            "RETURN d.id AS doc_id, r.raw_mention AS raw_mention ORDER BY d.id",
            {"cid": canonical_headache},
        )
        assert len(mentions_records) == 2
        assert mentions_records[0]["doc_id"] == doc1_id
        assert mentions_records[0]["raw_mention"] == "headache"
        assert mentions_records[1]["doc_id"] == doc2_id
        assert mentions_records[1]["raw_mention"] == "cephalalgia"

        # Check edge
        rel_records = neo4j_client.execute_read(
            "MATCH (s:Entity)-[r:TREATS]->(t:Entity {id: $cid}) "
            "RETURN count(r) AS cnt",
            {"cid": canonical_headache},
        )
        assert rel_records[0]["cnt"] == 1

        # 2. Second bulk ingestion of identical documents (idempotency check)
        res2 = sink.bulk_ingest_documents([doc1, doc2])
        assert res2["status"] == "success"

        # Verify no duplicate entity or edge nodes
        headache_after = neo4j_client.execute_read(
            "MATCH (e:Entity {id: $cid}) RETURN count(e) AS cnt",
            {"cid": canonical_headache},
        )
        assert headache_after[0]["cnt"] == 1

        rel_after = neo4j_client.execute_read(
            "MATCH (s:Entity)-[r:TREATS]->(t:Entity {id: $cid}) RETURN count(r) AS cnt",
            {"cid": canonical_headache},
        )
        assert rel_after[0]["cnt"] == 1

    finally:
        # Cleanup test artifacts
        cleanup_query = (
            "MATCH (d:Document) WHERE d.id IN [$doc1, $doc2] DETACH DELETE d\n"
            "WITH 1 AS dummy\n"
            "MATCH (e:Entity) WHERE e.id IN [$cid, $drug_id] DETACH DELETE e"
        )
        neo4j_client.execute_write(
            cleanup_query,
            {"doc1": doc1_id, "doc2": doc2_id, "cid": canonical_headache, "drug_id": drug_id},
        )
