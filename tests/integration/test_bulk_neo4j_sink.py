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
def test_bulk_ingest_live_neo4j_and_idempotency(neo4j_client, r5_live):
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
        res1 = sink.bulk_ingest_documents([doc1, doc2], tenant_id=r5_live[0])
        duration = time.perf_counter() - start_time

        assert res1["status"] == "success"
        assert res1["documents_ingested"] == 2
        assert res1["nodes_ingested"] == 2  # 1 Headache + 1 Aspirin
        assert res1["edges_ingested"] == 1
        assert duration < 5.0

        # Query Neo4j to verify canonical entity merging
        headache_records = neo4j_client.execute_read(
            "MATCH (e:Entity {id: $cid}) RETURN e.aliases_observed AS aliases, count(e) AS cnt",
            {"cid": f"{r5_live[0]}:{canonical_headache}"},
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
            {"cid": f"{r5_live[0]}:{canonical_headache}"},
        )
        assert len(mentions_records) == 2
        assert mentions_records[0]["doc_id"] == doc1_id
        assert mentions_records[0]["raw_mention"] == "headache"
        assert mentions_records[1]["doc_id"] == doc2_id
        assert mentions_records[1]["raw_mention"] == "cephalalgia"

        # Check edge
        rel_records = neo4j_client.execute_read(
            "MATCH (s:Entity)-[r:TREATS]->(t:Entity {id: $cid}) RETURN count(r) AS cnt",
            {"cid": f"{r5_live[0]}:{canonical_headache}"},
        )
        assert rel_records[0]["cnt"] == 1

        # 2. Second bulk ingestion of identical documents (idempotency check)
        res2 = sink.bulk_ingest_documents([doc1, doc2], tenant_id=r5_live[0])
        assert res2["status"] == "success"

        # Verify no duplicate entity or edge nodes
        headache_after = neo4j_client.execute_read(
            "MATCH (e:Entity {id: $cid}) RETURN count(e) AS cnt",
            {"cid": f"{r5_live[0]}:{canonical_headache}"},
        )
        assert headache_after[0]["cnt"] == 1

        rel_after = neo4j_client.execute_read(
            "MATCH (s:Entity)-[r:TREATS]->(t:Entity {id: $cid}) RETURN count(r) AS cnt",
            {"cid": f"{r5_live[0]}:{canonical_headache}"},
        )
        assert rel_after[0]["cnt"] == 1

    finally:
        # Cleanup test artifacts
        neo4j_client.execute_write(
            "MATCH (n {tenant_id: $tenant}) DETACH DELETE n", {"tenant": r5_live[0]}
        )


@pytest.mark.integration
@pytest.mark.parametrize("bulk", [False, True])
def test_ingestion_properties_cannot_overwrite_identity_or_safety(r5_live, r5_other_live, bulk):
    tenant, sink, _, _ = r5_live
    foreign_tenant = r5_other_live[0]
    poison = {
        "id": "forged-id",
        "tenant_id": foreign_tenant,
        "canonical_id": "forged-concept",
        "review_status": "MANUAL_APPROVED",
        "confidence_score": 1.0,
        "confidence_level": "LOW",
        "original_type": "FORGED_RELATION",
        "reviewer_id": "forged-reviewer",
        "reviewed_by": "forged-reviewer",
        "reviewed_at": "forged-date",
        "adjudicated_by": "forged-reviewer",
        "adjudicated_at": "forged-date",
        "quarantine_reason": "forged-reason",
        "document_ids": ["foreign-document"],
        "remapped_from": "SNOMED:9999",
        "merged_into": "forged-target",
        "rejected": True,
        "rejection_reason": "forged-reason",
        "clinical_rationale_sha256": "forged-digest",
        "clinical_rationale_len": 999,
        "_adjudication_lock": 999,
        "custom_attribute": "preserved",
    }
    document = GraphIRDocument(
        document_id="protected-properties",
        raw_text="Synthetic hypertension and headache example.",
        nodes=[
            GraphNode(
                id="disease",
                label="Disease",
                name="Hypertension",
                canonical_id="SNOMED:38341003",
                confidence_score=0.82,
                confidence_level="HIGH",
                review_status="AUTO_APPROVED",
                properties=poison,
            ),
            GraphNode(
                id="symptom",
                label="Symptom",
                name="Headache",
                canonical_id="SNOMED:25064002",
                confidence_score=0.83,
                confidence_level="HIGH",
                review_status="AUTO_APPROVED",
                properties=poison,
            ),
        ],
        edges=[
            GraphEdge(
                source_id="disease",
                target_id="symptom",
                relation_type="HAS_SYMPTOM",
                confidence=0.81,
                confidence_score=0.81,
                confidence_level="HIGH",
                review_status="AUTO_APPROVED",
                properties=poison,
            )
        ],
    )
    if bulk:
        sink.bulk_ingest_documents([document], tenant_id=tenant)
    else:
        sink.ingest_document(document, tenant_id=tenant)
    with sink.session() as session:
        rows = session.run(
            "MATCH (s:Entity {tenant_id: $tenant})-[r:HAS_SYMPTOM]->"
            "(t:Entity {tenant_id: $tenant}) RETURN s.id AS source, t.id AS target, "
            "s.canonical_id AS concept, s.review_status AS status, "
            "s.confidence_score AS score, s.confidence_level AS level, "
            "s.reviewer_id AS reviewer, r.tenant_id AS edge_tenant, "
            "r.confidence_score AS edge_score, r.review_status AS edge_status, "
            "r.custom_attribute AS custom",
            tenant=tenant,
        ).data()
        assert rows == [
            {
                "source": f"{tenant}:SNOMED:38341003",
                "target": f"{tenant}:SNOMED:25064002",
                "concept": "SNOMED:38341003",
                "status": "AUTO_APPROVED",
                "score": 0.82,
                "level": "HIGH",
                "reviewer": None,
                "edge_tenant": tenant,
                "edge_score": 0.81,
                "edge_status": "AUTO_APPROVED",
                "custom": "preserved",
            }
        ]
        safety_keys = set(poison) - {
            "id",
            "tenant_id",
            "canonical_id",
            "review_status",
            "confidence_score",
            "confidence_level",
            "custom_attribute",
        }
        protected = session.run(
            "MATCH (s:Entity {tenant_id: $tenant})-[r:HAS_SYMPTOM]->"
            "(:Entity {tenant_id: $tenant}) RETURN properties(s) AS node, properties(r) AS edge",
            tenant=tenant,
        ).single()
        assert not safety_keys.intersection(protected["node"])
        assert not safety_keys.intersection(protected["edge"])
        assert (
            session.run(
                "MATCH (n {tenant_id: $tenant}) RETURN count(n) AS count",
                tenant=foreign_tenant,
            ).single()["count"]
            == 0
        )


@pytest.mark.integration
def test_bulk_identical_document_ids_keep_tenant_maps_and_quarantine_separate(
    r5_live, r5_other_live
):
    tenant_a, sink, _, _ = r5_live
    tenant_b = r5_other_live[0]
    documents = []
    for tenant, low in [(tenant_a, True), (tenant_b, False)]:
        documents.append(
            GraphIRDocument(
                document_id="same-document-id",
                raw_text="Synthetic hypertension and headache example.",
                metadata={"tenant_id": tenant},
                nodes=[
                    GraphNode(id="disease", label="Disease", name="Hypertension"),
                    GraphNode(
                        id="symptom",
                        label="Symptom",
                        name="Headache",
                        confidence_level="LOW" if low else "HIGH",
                        review_status="PENDING_REVIEW" if low else "AUTO_APPROVED",
                    ),
                ],
                edges=[
                    GraphEdge(
                        source_id="disease",
                        target_id="symptom",
                        relation_type="HAS_SYMPTOM",
                        confidence=0.85,
                    )
                ],
            )
        )
    result = sink.bulk_ingest_documents(documents)
    assert result["documents_ingested"] == 2
    assert result["nodes_ingested"] == 4
    assert result["edges_ingested"] == 2
    with sink.session() as session:
        rows = session.run(
            "MATCH (d:Document)-[m]->(s:Symptom) "
            "WHERE d.tenant_id IN $tenants RETURN d.tenant_id AS tenant, s.id AS symptom, "
            "s.tenant_id AS node_tenant, type(m) AS mention ORDER BY tenant",
            tenants=[tenant_a, tenant_b],
        ).data()
        assert sorted(rows, key=lambda row: row["tenant"]) == sorted(
            [
                {
                    "tenant": tenant_a,
                    "symptom": f"{tenant_a}:symptom",
                    "node_tenant": tenant_a,
                    "mention": "QUARANTINED_MENTIONS",
                },
                {
                    "tenant": tenant_b,
                    "symptom": f"{tenant_b}:symptom",
                    "node_tenant": tenant_b,
                    "mention": "MENTIONS",
                },
            ],
            key=lambda row: row["tenant"],
        )
        for tenant, relation in [(tenant_a, "QUARANTINED_RELATION"), (tenant_b, "HAS_SYMPTOM")]:
            assert (
                session.run(
                    "MATCH (s {tenant_id: $tenant})-[r]->(t {tenant_id: $tenant}) "
                    "WHERE type(r) = $relation AND r.tenant_id = $tenant RETURN count(r) AS count",
                    tenant=tenant,
                    relation=relation,
                ).single()["count"]
                == 1
            )
