"""Integration tests for Clinical GraphRAG & Safe Text2Cypher Engine (Milestone R5-03)."""

from uuid import uuid4

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from medtext2kg.api.main import app
from medtext2kg.auth.jwt_validator import get_jwt_validator
from medtext2kg.auth.models import AuthenticatedUser, UserRole
from medtext2kg.graphir.models import GraphEdge, GraphIRDocument, GraphNode
from medtext2kg.storage.neo4j_sink import Neo4jSink


@pytest.fixture
def client(r5_live, monkeypatch) -> TestClient:
    from medtext2kg.api import routes_rag, routes_v4
    from medtext2kg.rag.graphrag_pipeline import ClinicalGraphRAGPipeline

    pipeline = ClinicalGraphRAGPipeline(driver=r5_live[1].driver)
    monkeypatch.setattr(routes_rag, "get_rag_pipeline", lambda: pipeline)
    monkeypatch.setattr(routes_rag, "get_audit_logger", lambda: r5_live[3])
    monkeypatch.setattr(routes_v4, "get_audit_logger", lambda: r5_live[3])
    return TestClient(app)


@pytest.fixture
def test_tokens(r5_live):
    validator = get_jwt_validator()

    user_clinician_a = AuthenticatedUser(
        user_id="usr-clinician-rag-a",
        username="clinician_rag_a",
        roles=[UserRole.CLINICIAN],
        tenant_id=r5_live[0],
    )
    user_clinician_b = AuthenticatedUser(
        user_id="usr-clinician-rag-b",
        username="clinician_rag_b",
        roles=[UserRole.CLINICIAN],
        tenant_id="tenant_hospital_b",
    )
    user_auditor = AuthenticatedUser(
        user_id="usr-auditor-rag",
        username="auditor_rag",
        roles=[UserRole.AUDITOR],
        tenant_id=r5_live[0],
    )
    user_admin = AuthenticatedUser(
        user_id="usr-admin-rag",
        username="sysadmin_rag",
        roles=[UserRole.SYSTEM_ADMIN],
        tenant_id="system",
    )

    return {
        "tenant_a": r5_live[0],
        "clinician_a": validator.create_access_token(user_clinician_a),
        "clinician_b": validator.create_access_token(user_clinician_b),
        "auditor": validator.create_access_token(user_auditor),
        "admin": validator.create_access_token(user_admin),
    }


def test_rag_query_endpoint_success(client: TestClient, test_tokens: dict[str, str], neo4j_client):
    """Verify POST /api/v1/rag/query returns answer, cypher_query, citations, and evidence graph."""
    sink = Neo4jSink(driver=neo4j_client.driver)
    sink.init_schema()

    suffix = uuid4().hex[:8]
    doc_id = f"doc-rag-{suffix}"
    disease_id = f"disease:bronchitis_{suffix}"
    drug_id = f"drug:albuterol_{suffix}"

    doc = GraphIRDocument(
        document_id=doc_id,
        raw_text="Patient with acute bronchitis prescribed albuterol.",
        nodes=[
            GraphNode(
                id=disease_id,
                label="Disease",
                name="Acute Bronchitis",
                canonical_id=f"SNOMED:TEST_BRONCHITIS_{suffix}",
            ),
            GraphNode(
                id=drug_id,
                label="Drug",
                name="Albuterol",
                canonical_id=f"RxNorm:TEST_ALBUTEROL_{suffix}",
            ),
        ],
        edges=[
            GraphEdge(
                source_id=disease_id,
                target_id=drug_id,
                relation_type="TREATED_WITH",
                confidence=0.98,
            )
        ],
    )

    try:
        sink.ingest_document(doc, tenant_id=test_tokens["tenant_a"])

        headers = {"Authorization": f"Bearer {test_tokens['clinician_a']}"}
        res = client.post(
            "/api/v1/rag/query",
            json={
                "query": "Which treatments are used for Acute Bronchitis?",
                "max_hops": 1,
                "include_subgraph": True,
            },
            headers=headers,
        )

        assert res.status_code == status.HTTP_200_OK
        data = res.json()
        assert "answer" in data
        assert "cypher_query" in data
        assert "citations" in data
        assert "evidence_graph" in data
        assert "execution_time_ms" in data
        assert len(data["evidence_graph"]["nodes"]) >= 1
        assert any(
            "Albuterol" in n["name"] or "Bronchitis" in n["name"]
            for n in data["evidence_graph"]["nodes"]
        )
        assert any("SNOMED" in c or "RxNorm" in c for c in data["citations"])
    finally:
        neo4j_client.execute_write(
            "MATCH (n {tenant_id: $tenant}) DETACH DELETE n",
            {"tenant": test_tokens["tenant_a"]},
        )


def test_rag_query_strict_multi_tenant_isolation(
    client: TestClient, test_tokens: dict[str, str], neo4j_client
):
    """Verify Tenant B cannot retrieve or see any graph knowledge from Tenant A via GraphRAG."""
    sink = Neo4jSink(driver=neo4j_client.driver)
    sink.init_schema()

    suffix = uuid4().hex[:8]
    doc_id = f"doc-iso-rag-{suffix}"
    disease_id = f"disease:pneumonia_iso_{suffix}"

    doc = GraphIRDocument(
        document_id=doc_id,
        raw_text="Tenant A private record for Bacterial Pneumonia.",
        nodes=[
            GraphNode(
                id=disease_id,
                label="Disease",
                name="Bacterial Pneumonia",
                canonical_id=f"SNOMED:TEST_PNEUMONIA_{suffix}",
            ),
        ],
        edges=[],
    )

    try:
        sink.ingest_document(doc, tenant_id=test_tokens["tenant_a"])

        # 1. Clinician A queries -> finds evidence
        headers_a = {"Authorization": f"Bearer {test_tokens['clinician_a']}"}
        res_a = client.post(
            "/api/v1/rag/query",
            json={"query": "Find Bacterial Pneumonia"},
            headers=headers_a,
        )
        assert res_a.status_code == status.HTTP_200_OK
        data_a = res_a.json()
        assert len(data_a["evidence_graph"]["nodes"]) >= 1

        # Tenant B must not see Tenant A's evidence.
        headers_b = {"Authorization": f"Bearer {test_tokens['clinician_b']}"}
        res_b = client.post(
            "/api/v1/rag/query",
            json={"query": "Find Bacterial Pneumonia"},
            headers=headers_b,
        )
        assert res_b.status_code == status.HTTP_200_OK
        data_b = res_b.json()
        assert len(data_b["evidence_graph"]["nodes"]) == 0
        assert data_b["answer"] == "No clinical relationships were retrieved for this query."

        # 3. Clinician B tries to spoof Tenant A via header -> 403 Forbidden
        headers_spoof = {
            "Authorization": f"Bearer {test_tokens['clinician_b']}",
            "X-Tenant-ID": test_tokens["tenant_a"],
        }
        res_spoof = client.post(
            "/api/v1/rag/query",
            json={"query": "Find Bacterial Pneumonia"},
            headers=headers_spoof,
        )
        assert res_spoof.status_code == status.HTTP_403_FORBIDDEN
    finally:
        neo4j_client.execute_write(
            "MATCH (n {tenant_id: $tenant}) DETACH DELETE n",
            {"tenant": test_tokens["tenant_a"]},
        )


def test_text2cypher_preview_endpoint(client: TestClient, test_tokens: dict[str, str]):
    """Verify the preview returns tenant-bound Cypher."""
    headers = {"Authorization": f"Bearer {test_tokens['clinician_a']}"}

    # Safe translation preview
    res = client.post(
        "/api/v1/rag/text2cypher",
        json={"query": "What medications are contraindicated with Acute Bronchitis?"},
        headers=headers,
    )
    assert res.status_code == status.HTTP_200_OK
    data = res.json()
    assert "cypher_query" in data
    assert "d.tenant_id = $tenant_id" in data["sanitized_query"]
    assert data["parameters"]["tenant_id"] == test_tokens["tenant_a"]


def test_rag_rbac_authorization(client: TestClient, test_tokens: dict[str, str]):
    """Verify RBAC permissions: Auditor role cannot access clinical RAG queries."""
    headers_auditor = {"Authorization": f"Bearer {test_tokens['auditor']}"}
    res = client.post(
        "/api/v1/rag/query",
        json={"query": "Show diseases"},
        headers=headers_auditor,
    )
    assert res.status_code == status.HTTP_403_FORBIDDEN


def test_rag_audit_logging_zero_phi(client: TestClient, test_tokens: dict[str, str]):
    """Verify RAG query operations are recorded in the audit log with Zero PHI."""
    headers = {"Authorization": f"Bearer {test_tokens['clinician_a']}"}
    private_patient_note = (
        "Patient John Doe with confidential SSN 123-45-6789 diagnosed with Asthma"
    )

    res = client.post(
        "/api/v1/rag/query",
        json={"query": private_patient_note},
        headers=headers,
    )
    assert res.status_code == status.HTTP_200_OK

    # Inspect audit log
    res_audit = client.get(
        f"/api/v1/audit/logs?action=RAG_QUERY&tenant_id={test_tokens['tenant_a']}",
        headers={"Authorization": f"Bearer {test_tokens['admin']}"},
    )
    assert res_audit.status_code == status.HTTP_200_OK
    logs = res_audit.json()["logs"]
    assert len(logs) >= 1

    latest_log = logs[0]
    assert latest_log["action"] == "RAG_QUERY"
    assert latest_log["tenant_id"] == test_tokens["tenant_a"]
    # Zero PHI verification: Ensure sensitive patient text is not directly logged
    assert "John Doe" not in str(latest_log["details"])
    assert "123-45-6789" not in str(latest_log["details"])
    assert "query_length" in latest_log["details"]
