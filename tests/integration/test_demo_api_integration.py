"""Live Integration Tests for MedText2KG Demo & Deployment (Milestone R4-06).

Validates end-to-end functionality across real running Neo4j and Redis services:
- Liveness and readiness probes
- Synchronous clinical narrative ingestion with HIPAA Safe Harbor de-identification
- Real Neo4j persistence and subgraph topology retrieval
- Quarantine review and audit trail logging
- Asynchronous batch job submission and polling
- Backward compatibility for legacy V1 endpoints
"""

from uuid import uuid4

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from medtext2kg.api.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def auth_physician(r5_live) -> dict[str, str]:
    return {"Authorization": "Bearer test_token_physician", "X-Tenant-ID": r5_live[0]}


@pytest.fixture
def auth_researcher(r5_live) -> dict[str, str]:
    return {"Authorization": "Bearer test_token_researcher", "X-Tenant-ID": r5_live[0]}


def test_live_health_readiness(client: TestClient):
    """Verify live readiness probe checks real Neo4j and Redis connectivity."""
    # Liveness probe
    live_res = client.get("/health/live")
    assert live_res.status_code == status.HTTP_200_OK
    assert live_res.json()["status"] == "live"

    # Readiness probe
    ready_res = client.get("/health/ready")
    assert ready_res.status_code == status.HTTP_200_OK
    data = ready_res.json()
    assert data["status"] == "ready"
    assert "components" in data
    assert data["components"]["neo4j"]["status"] == "ok"
    assert data["components"]["neo4j"]["latency_ms"] >= 0.0
    assert data["components"]["redis"]["status"] == "ok"
    assert data["components"]["redis"]["latency_ms"] >= 0.0


def test_live_pipeline_e2e_persistence(client: TestClient, auth_researcher: dict[str, str]):
    """Execute end-to-end clinical narrative processing with real Neo4j persistence."""
    doc_id = f"integ-doc-{uuid4().hex[:8]}"
    raw_narrative = (
        "Patient Jonathan Davis (DOB: 1974-06-12, SSN: 000-44-5555) presented with "
        "high fever, body ache, and persistent cough. Diagnosed with Acute Bronchitis."
    )

    payload = {
        "text": raw_narrative,
        "document_id": doc_id,
        "deidentify": True,
        "persist": True,
    }

    response = client.post("/api/v1/pipeline/process", json=payload, headers=auth_researcher)
    assert response.status_code == status.HTTP_200_OK
    data = response.json()

    assert data["document_id"] == doc_id
    assert data["neo4j_status"] == "SUCCESS"
    assert data["duration_ms"] > 0.0

    # Verify Safe Harbor de-identification masked direct identifiers
    assert "000-44-5555" not in data["deidentified_text"]
    assert "1974-06-12" not in data["deidentified_text"]

    # Verify extracted entities and confidence summary
    assert len(data["entities"]) > 0
    assert data["confidence_summary"]["mean_confidence"] > 0.0


def test_live_subgraph_topology_query(client: TestClient, auth_researcher: dict[str, str]):
    """Retrieve and verify persisted subgraph from live Neo4j database."""
    doc_id = f"integ-subgraph-{uuid4().hex[:8]}"
    narrative = "Patient reports severe chest pain and fatigue. Diagnosed with pneumonia."

    # 1. Ingest to Neo4j
    ingest_res = client.post(
        "/api/v1/pipeline/process",
        json={"text": narrative, "document_id": doc_id, "deidentify": False, "persist": True},
        headers=auth_researcher,
    )
    assert ingest_res.status_code == status.HTTP_200_OK

    # 2. Query subgraph
    subgraph_res = client.get(f"/api/v1/graph/subgraph/{doc_id}", headers=auth_researcher)
    assert subgraph_res.status_code == status.HTTP_200_OK
    subgraph = subgraph_res.json()

    assert subgraph["document_id"] == doc_id
    assert len(subgraph["nodes"]) >= 1  # Document node and entity nodes
    assert any(n["label"] == "Document" for n in subgraph["nodes"])


def test_live_quarantine_listing(client: TestClient, auth_physician: dict[str, str]):
    """Query live quarantine store for physician HITL review."""
    response = client.get("/api/v1/quarantine/", headers=auth_physician)
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert "records" in data
    assert isinstance(data["records"], list)
    assert "total_records" in data


def test_live_batch_job_submission_and_status(client: TestClient, auth_researcher: dict[str, str]):
    """Submit asynchronous batch ingestion job and poll progress."""
    job_payload = {
        "items": [
            {"document_id": f"batch-integ-1-{uuid4().hex[:6]}", "text": "Patient has flu."},
            {"document_id": f"batch-integ-2-{uuid4().hex[:6]}", "text": "Patient has bronchitis."},
        ],
        "priority": "normal",
    }

    submit_res = client.post("/api/v1/jobs/submit", json=job_payload, headers=auth_researcher)
    assert submit_res.status_code == status.HTTP_202_ACCEPTED
    job_data = submit_res.json()
    job_id = job_data["job_id"]
    assert job_id.startswith("job-")

    # Poll job status
    poll_res = client.get(f"/api/v1/jobs/{job_id}", headers=auth_researcher)
    assert poll_res.status_code == status.HTTP_200_OK
    status_data = poll_res.json()
    assert status_data["job_id"] == job_id
    assert status_data["status"] in ("PENDING", "RUNNING", "COMPLETED")


def test_live_audit_trail_recording(client: TestClient, auth_physician: dict[str, str]):
    """Query immutable audit log for historical events."""
    response = client.get("/api/v1/audit/records?limit=20", headers=auth_physician)
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert "records" in data
    assert isinstance(data["records"], list)


def test_legacy_endpoints_backward_compatibility(client: TestClient):
    """Ensure Release 1 legacy endpoints /health, /api/v1/extract remain functional."""
    # Legacy health
    h_res = client.get("/health")
    assert h_res.status_code == status.HTTP_200_OK
    assert h_res.json() == {"status": "ok", "service": "medtext2kg", "demo_mode": True}

    # Legacy extract (accepts 200 or 502/503/504 when live external LLM API key is unconfigured)
    ext_payload = {"text": "Patient has hypertension and takes amlodipine."}
    ext_res = client.post("/api/v1/extract", json=ext_payload)
    assert ext_res.status_code in (
        status.HTTP_200_OK,
        status.HTTP_502_BAD_GATEWAY,
        status.HTTP_503_SERVICE_UNAVAILABLE,
        status.HTTP_504_GATEWAY_TIMEOUT,
    )
    if ext_res.status_code == status.HTTP_200_OK:
        data = ext_res.json()
        assert "graph" in data
        assert "entities" in data["graph"]
    else:
        data = ext_res.json()
        assert "detail" in data
        assert isinstance(data["detail"], dict)
        assert "code" in data["detail"]
        assert "message" in data["detail"]
