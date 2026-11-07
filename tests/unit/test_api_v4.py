"""Unit tests for Release 4 REST API routes and business logic endpoints (R4-06)."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from medtext2kg.api.main import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def auth_headers_researcher() -> dict[str, str]:
    return {"Authorization": "Bearer test_token_researcher"}


@pytest.fixture
def auth_headers_physician() -> dict[str, str]:
    return {"Authorization": "Bearer test_token_physician"}


# 1. Pipeline Process Endpoint
def test_pipeline_process_valid_text(client: TestClient, auth_headers_researcher: dict[str, str]):
    payload = {
        "text": "The patient was diagnosed with bronchitis and fatigue.",
        "document_id": "doc-unit-01",
        "deidentify": True,
        "persist": False,
    }
    response = client.post(
        "/api/v1/pipeline/process", json=payload, headers=auth_headers_researcher
    )
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["document_id"] == "doc-unit-01"
    assert "entities" in data
    assert "relations" in data
    assert data["deidentified_text"] is not None


def test_pipeline_process_oversized_text_rejected(
    client: TestClient, auth_headers_researcher: dict[str, str]
):
    oversized_text = "A" * 15000  # Exceeds max 10,000 chars limit
    payload = {
        "text": oversized_text,
        "document_id": "doc-oversize",
        "deidentify": False,
        "persist": False,
    }
    response = client.post(
        "/api/v1/pipeline/process", json=payload, headers=auth_headers_researcher
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


# 2. Deidentify Endpoint
def test_deidentify_endpoint(client: TestClient):
    payload = {"text": "Patient Robert Paulsen (SSN: 000-11-2222) evaluated on 2026-03-01."}
    response = client.post("/api/v1/deidentify", json=payload)
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["phi_detected"] is True
    assert "000-11-2222" not in data["masked_text"]
    assert data["direct_identifiers_count"] > 0


# 3. Entity Resolution Endpoint
def test_resolve_endpoint(client: TestClient):
    payload = {"surface_form": "shortness of breath", "entity_type": "Symptom"}
    response = client.post("/api/v1/resolve", json=payload)
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["surface_form"] == "shortness of breath"
    assert data["canonical_id"] is not None
    assert 0.0 <= data["confidence_score"] <= 1.0


# 4. Quarantine List Endpoint
def test_quarantine_list_authenticated(client: TestClient, auth_headers_physician: dict[str, str]):
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_sink.get_quarantine_records.return_value = [
            {
                "record_id": "rec-1",
                "document_id": "doc-1",
                "quarantined_at": "2026-11-03T00:00:00Z",
                "status": "PENDING",
                "confidence_score": 0.45,
                "entity_count": 1,
                "relationship_count": 0,
                "reason": "Low confidence",
            }
        ]
        mock_sink_fn.return_value = mock_sink

        response = client.get("/api/v1/quarantine/", headers=auth_headers_physician)
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "records" in data
        assert "total_records" in data
        assert len(data["records"]) == 1


# 5. Quarantine Review Endpoint
def test_quarantine_review_flow(client: TestClient, auth_headers_physician: dict[str, str]):
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_sink.approve_quarantined_record.return_value = True
        mock_sink_fn.return_value = mock_sink

        review_payload = {
            "action": "approve",
            "notes": "Verified by attending physician",
        }
        response = client.post(
            "/api/v1/quarantine/rec-test-123/review",
            json=review_payload,
            headers=auth_headers_physician,
        )
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["record_id"] == "rec-test-123"
        assert data["status"] == "APPROVED"
        assert data["reviewer_id"] == "dr_physician_01"


def test_quarantine_review_not_found(client: TestClient, auth_headers_physician: dict[str, str]):
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_sink.approve_quarantined_record.return_value = False
        mock_sink_fn.return_value = mock_sink

        response = client.post(
            "/api/v1/quarantine/non_existent_rec_9999/review",
            json={"action": "approve"},
            headers=auth_headers_physician,
        )
        assert response.status_code == status.HTTP_404_NOT_FOUND


# 6. Audit List Endpoint
def test_audit_list(client: TestClient, auth_headers_researcher: dict[str, str]):
    response = client.get("/api/v1/audit/records?limit=10", headers=auth_headers_researcher)
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert "records" in data
    assert "total_records" in data


# 7. Asynchronous Batch Job Submit Endpoint
def test_job_submit_endpoint(client: TestClient, auth_headers_researcher: dict[str, str]):
    payload = {
        "items": [
            {"document_id": "BATCH-01", "text": "Patient has acute bronchitis."},
            {"document_id": "BATCH-02", "text": "Patient reports severe fever and chills."},
        ],
        "priority": "normal",
    }
    response = client.post("/api/v1/jobs/submit", json=payload, headers=auth_headers_researcher)
    assert response.status_code == status.HTTP_202_ACCEPTED
    data = response.json()
    assert data["job_id"].startswith("job-")
    assert data["total_items"] == 2
    assert data["status"] in ("QUEUED", "PROCESSING", "PENDING")


# 8. Job Status Polling Endpoint
def test_job_status_poll_and_404(client: TestClient, auth_headers_researcher: dict[str, str]):
    # Non-existent job
    response = client.get("/api/v1/jobs/non_existent_job_12345", headers=auth_headers_researcher)
    assert response.status_code == status.HTTP_404_NOT_FOUND


# 9. Graph Stats Endpoint
def test_graph_stats_mocked(client: TestClient):
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_sink.client = MagicMock()
        mock_run = mock_sink.client.driver.session.return_value.__enter__.return_value.run
        mock_run.return_value.single.return_value = {
            "node_count": 42,
            "edge_count": 84,
        }
        mock_sink_fn.return_value = mock_sink

        response = client.get("/api/v1/graph/stats")
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["node_count"] >= 0
        assert data["edge_count"] >= 0


# 10. Subgraph Endpoint
def test_graph_subgraph_mocked(client: TestClient):
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_sink.client = MagicMock()
        mock_sink.client.driver.session.return_value.__enter__.return_value.run.return_value = []
        mock_sink_fn.return_value = mock_sink

        response = client.get("/api/v1/graph/subgraph?depth=1&max_nodes=25")
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "nodes" in data
        assert "edges" in data
