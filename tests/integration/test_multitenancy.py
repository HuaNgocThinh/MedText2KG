"""Integration tests for Enterprise Multi-Tenancy and Data Isolation (R5-01).

Verifies strict tenant partitioning across:
1. Neo4j Schema & Sink (node/edge segregation, composite unique constraints).
2. Cypher Query Guard (mandatory tenant boundaries on all graph reads).
3. API Endpoints with JWT Tokens (Graph queries, Quarantine review, and Audit trail).
"""

from uuid import uuid4

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from medtext2kg.api.main import app
from medtext2kg.auth.jwt_validator import get_jwt_validator
from medtext2kg.auth.models import AuthenticatedUser, UserRole
from medtext2kg.graphir.models import GraphIRDocument, GraphNode
from medtext2kg.storage.neo4j_sink import Neo4jSink
from medtext2kg.storage.query_guard import CypherQueryGuard


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def test_tokens():
    validator = get_jwt_validator()

    user_clinician_a = AuthenticatedUser(
        user_id="usr-clinician-hosp-a",
        username="clinician_a",
        roles=[UserRole.CLINICIAN],
        tenant_id="tenant_hospital_a",
    )
    user_clinician_b = AuthenticatedUser(
        user_id="usr-clinician-hosp-b",
        username="clinician_b",
        roles=[UserRole.CLINICIAN],
        tenant_id="tenant_hospital_b",
    )
    user_reviewer_a = AuthenticatedUser(
        user_id="usr-reviewer-hosp-a",
        username="reviewer_a",
        roles=[UserRole.REVIEWER],
        tenant_id="tenant_hospital_a",
    )
    user_reviewer_b = AuthenticatedUser(
        user_id="usr-reviewer-hosp-b",
        username="reviewer_b",
        roles=[UserRole.REVIEWER],
        tenant_id="tenant_hospital_b",
    )
    user_auditor_a = AuthenticatedUser(
        user_id="usr-auditor-hosp-a",
        username="auditor_a",
        roles=[UserRole.AUDITOR],
        tenant_id="tenant_hospital_a",
    )
    user_admin = AuthenticatedUser(
        user_id="usr-admin-system",
        username="sysadmin",
        roles=[UserRole.SYSTEM_ADMIN],
        tenant_id="system",
    )

    return {
        "clinician_a": validator.create_access_token(user_clinician_a),
        "clinician_b": validator.create_access_token(user_clinician_b),
        "reviewer_a": validator.create_access_token(user_reviewer_a),
        "reviewer_b": validator.create_access_token(user_reviewer_b),
        "auditor_a": validator.create_access_token(user_auditor_a),
        "admin": validator.create_access_token(user_admin),
    }


def test_neo4j_multitenant_entity_segregation(neo4j_client):
    """Ensure identical canonical medical concepts coexist independently across tenants."""
    sink = Neo4jSink(driver=neo4j_client.driver)
    sink.init_schema()

    suffix = uuid4().hex[:8]
    doc_a_id = f"doc-hosp-a-{suffix}"
    doc_b_id = f"doc-hosp-b-{suffix}"
    canonical_concept = f"SNOMED:233604007-{suffix}"

    doc_a = GraphIRDocument(
        document_id=doc_a_id,
        raw_text="Hospital A patient diagnosed with pneumonia.",
        nodes=[
            GraphNode(
                id=f"pneumonia-a-{suffix}",
                canonical_id=canonical_concept,
                name="Pneumonia Hospital A",
                label="Disease",
                confidence_score=0.95,
            )
        ],
        edges=[],
    )

    doc_b = GraphIRDocument(
        document_id=doc_b_id,
        raw_text="Hospital B patient diagnosed with pneumonia.",
        nodes=[
            GraphNode(
                id=f"pneumonia-b-{suffix}",
                canonical_id=canonical_concept,
                name="Pneumonia Hospital B",
                label="Disease",
                confidence_score=0.91,
            )
        ],
        edges=[],
    )

    try:
        # Ingest for Hospital A
        res_a = sink.ingest_document(doc_a, tenant_id="tenant_hospital_a")
        assert res_a["status"] == "success"

        # Ingest for Hospital B
        res_b = sink.ingest_document(doc_b, tenant_id="tenant_hospital_b")
        assert res_b["status"] == "success"

        # Verify two distinct Entity nodes exist with differing tenant_id
        nodes = neo4j_client.execute_read(
            "MATCH (e:Entity {canonical_id: $canonical_id}) "
            "RETURN e.tenant_id AS tenant_id, e.name AS name",
            {"canonical_id": canonical_concept},
        )
        assert len(nodes) == 2
        tenants = {n["tenant_id"] for n in nodes}
        assert tenants == {"tenant_hospital_a", "tenant_hospital_b"}

        # Document A mentions pneumonia-a with tenant_hospital_a
        edges_a = neo4j_client.execute_read(
            "MATCH (d:Document {id: $doc_id})-[r:MENTIONS]->(e:Entity) "
            "RETURN r.tenant_id AS tenant_id, e.tenant_id AS entity_tenant",
            {"doc_id": doc_a_id},
        )
        assert len(edges_a) == 1
        assert edges_a[0]["tenant_id"] == "tenant_hospital_a"
        assert edges_a[0]["entity_tenant"] == "tenant_hospital_a"

    finally:
        # Cleanup
        neo4j_client.execute_write(
            "MATCH (d:Document) WHERE d.id IN [$doc_a, $doc_b] DETACH DELETE d\n"
            "WITH 1 AS dummy\n"
            "MATCH (e:Entity {canonical_id: $canonical_id}) DETACH DELETE e",
            {"doc_a": doc_a_id, "doc_b": doc_b_id, "canonical_id": canonical_concept},
        )


def test_cypher_query_guard_zero_cross_tenant_leakage(neo4j_client):
    """Verify CypherQueryGuard prevents queries from leaking data across tenant boundaries."""
    sink = Neo4jSink(driver=neo4j_client.driver)
    sink.init_schema()

    suffix = uuid4().hex[:8]
    doc_id = f"doc-guard-{suffix}"

    doc = GraphIRDocument(
        document_id=doc_id,
        raw_text="Hospital A confidential clinical report.",
        nodes=[
            GraphNode(
                id=f"node-guard-{suffix}",
                canonical_id=f"TEST:CONCEPT-{suffix}",
                name="Protected Concept",
                label="Finding",
                confidence_score=0.98,
            )
        ],
        edges=[],
    )

    try:
        sink.ingest_document(doc, tenant_id="tenant_hospital_a")

        # Query with Hospital A tenant
        query_a, params_a = CypherQueryGuard.build_subgraph_query(doc_id, "tenant_hospital_a")
        results_a = neo4j_client.execute_read(query_a, params_a)
        assert len(results_a) > 0

        # Query with Hospital B tenant -> MUST be 0 results (zero leakage)
        query_b, params_b = CypherQueryGuard.build_subgraph_query(doc_id, "tenant_hospital_b")
        results_b = neo4j_client.execute_read(query_b, params_b)
        assert len(results_b) == 0

    finally:
        neo4j_client.execute_write(
            "MATCH (d:Document {id: $doc_id}) DETACH DELETE d\n"
            "WITH 1 AS dummy\n"
            "MATCH (e:Entity {id: $node_id}) DETACH DELETE e",
            {"doc_id": doc_id, "node_id": f"node-guard-{suffix}"},
        )


def test_api_cross_tenant_subgraph_isolation(
    client: TestClient, test_tokens: dict[str, str], neo4j_client
):
    """Test API endpoint /api/v1/graph/subgraph/{doc_id} enforces tenant barrier."""
    suffix = uuid4().hex[:8]
    doc_id = f"doc-api-iso-{suffix}"

    # Ingest document for Hospital A via pipeline/process
    headers_a = {"Authorization": f"Bearer {test_tokens['clinician_a']}"}
    res_ingest = client.post(
        "/api/v1/pipeline/process",
        json={
            "text": "Patient exhibits acute headache and photophobia.",
            "document_id": doc_id,
            "deidentify": False,
            "persist_to_graph": True,
        },
        headers=headers_a,
    )
    assert res_ingest.status_code == status.HTTP_200_OK

    try:
        # Clinician A queries their own document subgraph -> OK 200
        res_a = client.get(f"/api/v1/graph/subgraph/{doc_id}", headers=headers_a)
        assert res_a.status_code == status.HTTP_200_OK
        data_a = res_a.json()
        assert data_a["document_id"] == doc_id
        assert len(data_a["nodes"]) > 0

        # Clinician B from Hospital B queries Hospital A's document -> 404 or empty
        headers_b = {"Authorization": f"Bearer {test_tokens['clinician_b']}"}
        res_b = client.get(f"/api/v1/graph/subgraph/{doc_id}", headers=headers_b)
        assert res_b.status_code == status.HTTP_404_NOT_FOUND

        # System Admin queries document -> OK 200
        headers_admin = {"Authorization": f"Bearer {test_tokens['admin']}"}
        res_admin = client.get(f"/api/v1/graph/subgraph/{doc_id}", headers=headers_admin)
        assert res_admin.status_code == status.HTTP_200_OK
        assert res_admin.json()["document_id"] == doc_id

    finally:
        neo4j_client.execute_write(
            "MATCH (d:Document {id: $doc_id})-[*0..2]-(n) DETACH DELETE d, n",
            {"doc_id": doc_id},
        )


def test_api_cross_tenant_quarantine_isolation(
    client: TestClient, test_tokens: dict[str, str], neo4j_client
):
    """Test reviewer from Hospital B cannot inspect/adjudicate Hospital A's quarantine."""
    sink = Neo4jSink(driver=neo4j_client.driver)
    sink.init_schema()

    suffix = uuid4().hex[:8]
    doc_id = f"doc-quar-{suffix}"
    q_entity_id = f"quar-ent-{suffix}"

    doc = GraphIRDocument(
        document_id=doc_id,
        raw_text="Ambiguous medical statement requiring quarantine.",
        nodes=[
            GraphNode(
                id=q_entity_id,
                name="Ambiguous Symptom",
                label="Symptom",
                confidence_score=0.45,
                confidence_level="LOW",
                review_status="PENDING",
            )
        ],
        edges=[],
    )

    try:
        sink.ingest_document(doc, tenant_id="tenant_hospital_a")

        headers_rev_a = {"Authorization": f"Bearer {test_tokens['reviewer_a']}"}
        headers_rev_b = {"Authorization": f"Bearer {test_tokens['reviewer_b']}"}

        # Hospital A reviewer can see the record
        res_list_a = client.get("/api/v1/quarantine/records", headers=headers_rev_a)
        assert res_list_a.status_code == status.HTTP_200_OK
        matching_records = [r for r in res_list_a.json()["records"] if r["document_id"] == doc_id]
        assert len(matching_records) == 1
        target_record_id = matching_records[0]["record_id"]

        # Hospital B reviewer CANNOT see the record
        res_list_b = client.get("/api/v1/quarantine/records", headers=headers_rev_b)
        assert res_list_b.status_code == status.HTTP_200_OK
        assert not any(r["document_id"] == doc_id for r in res_list_b.json()["records"])
        assert not any(r["record_id"] == target_record_id for r in res_list_b.json()["records"])

        # Hospital B reviewer tries to approve Hospital A's record -> 404 RECORD_NOT_FOUND
        res_review_b = client.post(
            f"/api/v1/quarantine/{target_record_id}/review",
            json={"action": "approve"},
            headers=headers_rev_b,
        )
        assert res_review_b.status_code == status.HTTP_404_NOT_FOUND

        # Hospital A reviewer approves the record -> 200 OK
        res_review_a = client.post(
            f"/api/v1/quarantine/{target_record_id}/review",
            json={"action": "approve"},
            headers=headers_rev_a,
        )
        assert res_review_a.status_code == status.HTTP_200_OK
        assert res_review_a.json()["status"] == "APPROVED"

    finally:
        neo4j_client.execute_write(
            "MATCH (d:Document {id: $doc_id}) DETACH DELETE d\n"
            "WITH 1 AS dummy\n"
            "MATCH (n {id: $q_id}) DETACH DELETE n",
            {"doc_id": doc_id, "q_id": q_entity_id},
        )


def test_api_x_tenant_id_header_isolation(
    client: TestClient, test_tokens: dict[str, str], neo4j_client
):
    """Test that X-Tenant-ID header strictly scopes subgraph and stats queries."""
    suffix = uuid4().hex[:8]
    doc_id = f"doc-xtenant-{suffix}"

    headers_admin_a = {
        "Authorization": f"Bearer {test_tokens['admin']}",
        "X-Tenant-ID": "tenant_hospital_a",
    }
    headers_admin_b = {
        "Authorization": f"Bearer {test_tokens['admin']}",
        "X-Tenant-ID": "tenant_hospital_b",
    }

    # Ingest document for Hospital A
    res_ingest = client.post(
        "/api/v1/pipeline/process",
        json={
            "text": "Patient with acute coronary syndrome.",
            "document_id": doc_id,
            "deidentify": False,
            "persist_to_graph": True,
        },
        headers=headers_admin_a,
    )
    assert res_ingest.status_code == status.HTTP_200_OK

    try:
        # Admin scoped to Hospital A can fetch it
        res_a = client.get(f"/api/v1/graph/subgraph/{doc_id}", headers=headers_admin_a)
        assert res_a.status_code == status.HTTP_200_OK
        assert len(res_a.json()["nodes"]) > 0

        # Admin scoped to Hospital B querying Hospital A's doc -> 404 NOT FOUND
        res_b = client.get(f"/api/v1/graph/subgraph/{doc_id}", headers=headers_admin_b)
        assert res_b.status_code == status.HTTP_404_NOT_FOUND

        # Stats query with X-Tenant-ID returns tenant-isolated metrics
        stats_a = client.get("/api/v1/graph/stats", headers=headers_admin_a)
        assert stats_a.status_code == status.HTTP_200_OK

        # Batch job submission with X-Tenant-ID records correct tenant in audit
        res_batch = client.post(
            "/api/v1/jobs/submit",
            json={"texts": ["Sample batch text for hospital B"], "batch_size": 10},
            headers=headers_admin_b,
        )
        assert res_batch.status_code == status.HTTP_202_ACCEPTED
        job_id = res_batch.json()["job_id"]

        # Audit logs check
        res_audit = client.get(
            f"/api/v1/audit/logs?tenant_id=tenant_hospital_b&action=BATCH_SUBMIT",
            headers={"Authorization": f"Bearer {test_tokens['admin']}"},
        )
        assert res_audit.status_code == status.HTTP_200_OK
        matching_audits = [
            log for log in res_audit.json()["logs"] if log["resource_id"] == job_id
        ]
        assert len(matching_audits) >= 1
        assert matching_audits[0]["tenant_id"] == "tenant_hospital_b"

    finally:
        neo4j_client.execute_write(
            "MATCH (d:Document {id: $doc_id})-[*0..2]-(n) DETACH DELETE d, n",
            {"doc_id": doc_id},
        )
