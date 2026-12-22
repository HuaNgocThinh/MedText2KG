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
@pytest.mark.integration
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


def test_schema_initialization_failure_closes_sink_and_fails_closed(monkeypatch, caplog):
    from fastapi import HTTPException

    from medtext2kg.api import routes_v4

    secret = "SYNTHETIC_GRAPH_CREDENTIAL_91231"

    class FailingSchemaSink:
        closed = False

        def verify_required_schema_on_driver(self):
            raise RuntimeError(secret)

        def close(self):
            self.closed = True

    sink = FailingSchemaSink()
    monkeypatch.setattr(routes_v4, "_neo4j_sink", None)
    monkeypatch.setattr(routes_v4, "_pipeline", None)
    monkeypatch.setattr(routes_v4, "Neo4jSink", lambda: sink)
    with pytest.raises(HTTPException) as failure:
        routes_v4.get_neo4j_sink()
    assert failure.value.status_code == 503
    assert failure.value.detail["code"] == "NEO4J_UNAVAILABLE"
    assert sink.closed
    assert routes_v4._neo4j_sink is None
    assert routes_v4._pipeline is None
    assert secret not in caplog.text
    assert secret not in str(failure.value.detail)


def test_business_sink_verifies_schema_without_mutating_it(monkeypatch):
    from medtext2kg.api import routes_v4

    class VerifyOnlySink:
        closed = False
        verified = False

        def verify_required_schema_on_driver(self):
            self.verified = True

        def init_schema(self):
            raise AssertionError("business requests must not initialize schema")

        def close(self):
            self.closed = True

    sink = VerifyOnlySink()
    monkeypatch.setattr(routes_v4, "_neo4j_sink", None)
    monkeypatch.setattr(routes_v4, "Neo4jSink", lambda: sink)

    assert routes_v4.get_neo4j_sink() is sink
    assert sink.verified
    assert not sink.closed


def test_readiness_rejects_connected_but_unvalidated_schema(client):
    with (
        patch("medtext2kg.api.main.Neo4jClient.from_settings") as neo_factory,
        patch("medtext2kg.api.main.redis.Redis.from_url") as redis_factory,
    ):
        neo_client = MagicMock()
        neo_client.verify_required_schema.side_effect = RuntimeError("missing constraint")
        neo_factory.return_value.__enter__.return_value = neo_client
        redis_factory.return_value.ping.return_value = True

        response = client.get("/health/ready")

    neo_client.verify_required_schema.assert_called_once_with(include_indexes=True)
    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    data = response.json()
    assert data["status"] == "not_ready"
    assert data["components"]["neo4j"]["schema_validated"] is False


def test_pipeline_api_failure_does_not_expose_input_or_exception(
    client, auth_headers_researcher, monkeypatch, caplog
):
    from medtext2kg.api import routes_v4

    secret = "SYNTHETIC_PATIENT_IDENTIFIER_90129"

    class FailingPipeline:
        def process_text(self, *args, **kwargs):
            raise RuntimeError(secret)

    monkeypatch.setattr(routes_v4, "get_pipeline", lambda: FailingPipeline())
    response = client.post(
        "/api/v1/pipeline/process",
        json={"text": secret, "document_id": secret, "persist": False},
        headers=auth_headers_researcher,
    )
    assert response.status_code == 500
    assert response.json()["detail"]["code"] == "PIPELINE_EXECUTION_ERROR"
    assert secret not in response.text
    assert secret not in caplog.text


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
def test_quarantine_list_authenticated(client, auth_headers_physician, r5_live):
    tenant, sink, _, _ = r5_live
    with sink.session() as session:
        session.run(
            "CREATE (:QuarantineEntity {id: 'rec-1', tenant_id: $tenant, "
            "review_status: 'PENDING', confidence_score: 0.45})",
            tenant=tenant,
        ).consume()
    response = client.get(
        "/api/v1/quarantine/",
        headers={**auth_headers_physician, "X-Tenant-ID": tenant},
    )
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["total_records"] == 1
    assert len(data["records"]) == 1
    assert data["records"][0]["record_id"] == "rec-1"
    assert data["records"][0]["status"] == "PENDING_REVIEW"


# 5. Quarantine Review Endpoint
def test_quarantine_review_flow(client, auth_headers_physician, r5_live):
    from medtext2kg.quarantine.adjudicator import QuarantineAdjudicator

    tenant, sink, _, audit = r5_live
    with sink.session() as session:
        session.run(
            "CREATE (:QuarantineEntity {id: 'legacy-item', tenant_id: $tenant, "
            "mention: 'Asthma', canonical_id: 'SNOMED:195967001', "
            "review_status: 'PENDING_REVIEW', confidence_score: 0.4})",
            tenant=tenant,
        ).consume()
    headers = {**auth_headers_physician, "X-Tenant-ID": tenant}
    with patch(
        "medtext2kg.api.routes_quarantine.get_adjudicator",
        return_value=QuarantineAdjudicator(sink, audit),
    ):
        response = client.post(
            "/api/v1/quarantine/legacy-item/review",
            json={"action": "approve", "notes": "Verified clinical context"},
            headers=headers,
        )
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "MANUAL_APPROVED"
        assert response.json()["audit_event_id"] == audit.get_logs()[-1].event_id
        repeated = client.post(
            "/api/v1/quarantine/legacy-item/review", json={"action": "approve"}, headers=headers
        )
        assert repeated.status_code == 409


def test_quarantine_review_not_found(client, auth_headers_physician, r5_live):
    from medtext2kg.quarantine.adjudicator import QuarantineAdjudicator

    tenant, sink, _, audit = r5_live
    with patch(
        "medtext2kg.api.routes_quarantine.get_adjudicator",
        return_value=QuarantineAdjudicator(sink, audit),
    ):
        response = client.post(
            "/api/v1/quarantine/non_existent_rec_9999/review",
            json={"action": "approve"},
            headers={**auth_headers_physician, "X-Tenant-ID": tenant},
        )
        assert response.status_code == 404


# 6. Audit List Endpoint
def test_audit_list(client: TestClient, auth_headers_researcher: dict[str, str]):
    response = client.get("/api/v1/audit/records?limit=10", headers=auth_headers_researcher)
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert "records" in data
    assert "total_records" in data


# 7. Asynchronous Batch Job Submit Endpoint
def test_job_submit_endpoint(client: TestClient, auth_headers_researcher: dict[str, str], r5_live):
    payload = {
        "items": [
            {"document_id": "BATCH-01", "text": "Patient has acute bronchitis."},
            {"document_id": "BATCH-02", "text": "Patient reports severe fever and chills."},
        ],
        "priority": "normal",
    }
    response = client.post(
        "/api/v1/jobs/submit",
        json=payload,
        headers={**auth_headers_researcher, "X-Tenant-ID": r5_live[0]},
    )
    assert response.status_code == status.HTTP_202_ACCEPTED
    data = response.json()
    assert data["job_id"].startswith("job-")
    assert data["total_items"] == 2
    assert data["status"] in ("QUEUED", "PROCESSING", "PENDING")


# 8. Job Status Polling Endpoint
@pytest.mark.integration
def test_job_status_poll_and_404(client: TestClient, auth_headers_researcher: dict[str, str]):
    # Non-existent job
    response = client.get("/api/v1/jobs/non_existent_job_12345", headers=auth_headers_researcher)
    assert response.status_code == status.HTTP_404_NOT_FOUND


# 9. Graph Stats Endpoint
def test_graph_stats_mocked(client: TestClient):
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:

        class Neo4jRecordLike:
            """Model neo4j.Record: keys are available via get(), not ``key in record``."""

            def __init__(self, count: int):
                self.count = count

            def __bool__(self):
                return True

            def __contains__(self, _key):
                return False

            def get(self, key: str, default: int = 0):
                return self.count if key == "c" else default

        class FakeSession:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def run(self, _query, **_parameters):
                return MagicMock(single=lambda: Neo4jRecordLike(7))

        mock_sink = MagicMock()
        mock_sink.driver.session.return_value = FakeSession()
        mock_sink_fn.return_value = mock_sink

        response = client.get("/api/v1/graph/stats")
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["document_nodes"] == 7
        assert data["canonical_entity_nodes"] == 7
        assert data["total_relationships"] == 7
        assert data["quarantined_records_pending"] == 7
        assert data["node_count"] == 14
        assert data["edge_count"] == 7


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
