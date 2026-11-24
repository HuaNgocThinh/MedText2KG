"""Real API upload, telemetry, authentication and review regression checks."""

import json
import time
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from medtext2kg.api import routes_batch, routes_quarantine
from medtext2kg.api.main import create_app
from medtext2kg.auth.jwt_validator import get_jwt_validator
from medtext2kg.auth.models import AuthenticatedUser, UserRole
from medtext2kg.batch.batch_processor import ClinicalBatchProcessor
from medtext2kg.batch.job_store import BatchTelemetry
from medtext2kg.pipeline.e2e import EndToEndPipeline
from medtext2kg.quarantine.adjudicator import QuarantineAdjudicator


def headers(tenant, role=UserRole.REVIEWER):
    user = AuthenticatedUser(
        user_id="r5-reviewer", username="reviewer", roles=[role], tenant_id=tenant
    )
    token = get_jwt_validator().create_access_token(user)
    return {"Authorization": f"Bearer {token}", "X-Tenant-ID": tenant}


@pytest.fixture
def client(r5_live, monkeypatch):
    _, sink, store, audit = r5_live
    processor = ClinicalBatchProcessor(pipeline=EndToEndPipeline(), neo4j_sink=sink, store=store)
    adjudicator = QuarantineAdjudicator(sink, audit)
    monkeypatch.setattr(routes_batch, "get_job_store", lambda: store)
    monkeypatch.setattr(routes_batch, "get_processor", lambda: processor)
    monkeypatch.setattr(routes_quarantine, "get_adjudicator", lambda: adjudicator)
    with TestClient(create_app()) as client:
        yield client


@pytest.mark.parametrize("route", ["query", "text2cypher"])
def test_rag_default_tenant_is_not_a_wildcard(client, r5_live, route):
    tenant, _, _, _ = r5_live
    auth = headers("default_tenant")
    auth["X-Tenant-ID"] = tenant
    response = client.post(
        f"/api/v1/rag/{route}", headers=auth, json={"query": "Tell me about Asthma"}
    )
    assert response.status_code == 403
    admin = headers(tenant, UserRole.SYSTEM_ADMIN)
    admin["X-Tenant-ID"] = "ALL"
    response = client.post(
        f"/api/v1/rag/{route}", headers=admin, json={"query": "Tell me about Asthma"}
    )
    assert response.status_code == 400


def test_sample_requires_authentication(client, r5_live):
    tenant, _, _, _ = r5_live
    assert client.get("/api/v1/batch/sample").status_code == 401
    response = client.get("/api/v1/batch/sample", headers=headers(tenant))
    assert response.status_code == 200
    assert response.json()["demo_mode"] is True
    assert len(response.json()["records"]) == 5
    assert client.get("/health").json()["demo_mode"] is True


def test_upload_reaches_real_graph(client, r5_live):
    tenant, sink, _, _ = r5_live
    content = json.dumps([{"doc_id": "upload-document", "text": "Patient has acute bronchitis."}])
    response = client.post(
        "/api/v1/batch/upload",
        headers=headers(tenant),
        files={"file": ("records.json", content, "application/json")},
    )
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    assert len(job_id) == 36
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        response = client.get("/api/v1/batch/status/" + job_id, headers=headers(tenant))
        assert response.status_code == 200
        job = response.json()
        if job["status"] in {"COMPLETED", "FAILED", "PARTIAL", "UNKNOWN"}:
            break
        time.sleep(0.02)
    assert job["status"] == "COMPLETED", job
    assert job["processed_docs"] == job["total_docs"] == 1
    assert job["progress_percent"] == 100
    with sink.session() as session:
        assert (
            session.run(
                "MATCH (d:Document {tenant_id: $tenant}) RETURN count(d) AS n", tenant=tenant
            ).single()["n"]
            == 1
        )


def test_status_and_sse_cross_tenant_404(client, r5_live):
    tenant, _, store, _ = r5_live
    job_id = uuid4().hex
    store.create(BatchTelemetry(job_id=job_id, tenant_id=tenant, status="COMPLETED", total_docs=7))
    for route in ("status", "stream"):
        assert (
            client.get(
                f"/api/v1/batch/{route}/{job_id}", headers=headers(tenant + "other")
            ).status_code
            == 404
        )
        assert (
            client.get(f"/api/v1/batch/{route}/q-unknown", headers=headers(tenant)).status_code
            == 404
        )
    response = client.get("/api/v1/batch/stream/" + job_id, headers=headers(tenant))
    assert response.status_code == 200
    assert "event: complete" in response.text
    assert '"total_docs": 7' in response.text


def test_upload_limits_and_duplicates(client, r5_live, monkeypatch):
    from medtext2kg.config import Settings

    tenant, _, _, _ = r5_live
    monkeypatch.setattr(
        routes_batch, "get_settings", lambda: Settings(batch_max_upload_bytes=30, demo_mode=True)
    )
    response = client.post(
        "/api/v1/batch/upload",
        headers=headers(tenant),
        files={"file": ("records.json", b"x" * 31, "application/json")},
    )
    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "PAYLOAD_TOO_LARGE"


@pytest.mark.parametrize("route", ["/api/v1/batch/submit", "/api/v1/jobs/submit"])
def test_json_submit_enforces_configured_payload_limit(client, r5_live, monkeypatch, route):
    from medtext2kg.config import Settings

    tenant, _, _, _ = r5_live
    payload = {"texts": ["synthetic narrative"]}
    body = json.dumps(payload, separators=(",", ":")).encode()
    telemetry = BatchTelemetry(
        job_id="json-limit-job",
        tenant_id=tenant,
        status="PENDING",
        total_docs=1,
    )
    monkeypatch.setattr(
        routes_batch,
        "create_job",
        lambda items, *, tenant_id, filename, user: telemetry,
    )
    monkeypatch.setattr(
        routes_batch,
        "get_settings",
        lambda: Settings(batch_max_upload_bytes=len(body), demo_mode=True),
    )
    response = client.post(
        route,
        headers={**headers(tenant), "Content-Type": "application/json"},
        content=body,
    )
    assert response.status_code == 202, response.text

    monkeypatch.setattr(
        routes_batch,
        "get_settings",
        lambda: Settings(batch_max_upload_bytes=len(body) - 1, demo_mode=True),
    )
    response = client.post(
        route,
        headers={**headers(tenant), "Content-Type": "application/json"},
        content=body,
    )
    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "PAYLOAD_TOO_LARGE"


def test_quarantine_canonical_listing_review_history(client, r5_live):
    tenant, sink, _, audit = r5_live
    with sink.session() as session:
        session.run(
            "CREATE (q:QuarantineEntity {id: 'q-api', tenant_id: $tenant, "
            "name: 'Bronchitis', review_status: 'NEEDS_REVIEW'})",
            tenant=tenant,
        ).consume()
    listing = client.get("/api/v1/quarantine/items", headers=headers(tenant)).json()
    assert listing["total_count"] == 1
    assert listing["items"][0]["status"] == "PENDING_REVIEW"
    payload = {"item_id": "q-api", "action": "APPROVE", "rationale": "PRIVATE RATIONALE"}
    response = client.post("/api/v1/quarantine/adjudicate", headers=headers(tenant), json=payload)
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "MANUAL_APPROVED"
    assert (
        client.post(
            "/api/v1/quarantine/adjudicate", headers=headers(tenant), json=payload
        ).status_code
        == 409
    )
    assert (
        client.get("/api/v1/quarantine/history", headers=headers(tenant)).json()["total_count"] == 1
    )
    assert (
        client.get("/api/v1/quarantine/items", headers=headers(tenant)).json()["total_count"] == 0
    )
    assert "PRIVATE RATIONALE" not in audit.log_path.read_text()


def test_unknown_cross_tenant_and_admin_no_wildcard(client, r5_live):
    tenant, sink, _, _ = r5_live
    with sink.session() as session:
        session.run(
            "CREATE (:QuarantineEntity {id: 'q-api', tenant_id: $tenant})", tenant=tenant
        ).consume()
    for item_id, auth in [("mock-missing", headers(tenant)), ("q-api", headers(tenant + "other"))]:
        response = client.post(
            "/api/v1/quarantine/adjudicate",
            headers=auth,
            json={"item_id": item_id, "action": "APPROVE"},
        )
        assert response.status_code == 404
    admin = headers(tenant, UserRole.SYSTEM_ADMIN)
    del admin["X-Tenant-ID"]
    assert (
        client.post(
            "/api/v1/quarantine/adjudicate",
            headers=admin,
            json={"item_id": "q-api", "action": "APPROVE"},
        ).status_code
        == 400
    )


@pytest.mark.parametrize("route", ["/api/v1/batch/submit", "/api/v1/jobs/submit"])
def test_batch_submission_validation_and_unified_state(client, r5_live, route):
    tenant, _, store, _ = r5_live
    for payload in ({"texts": [7]}, {"texts": [""]}, {"texts": []}):
        response = client.post(route, headers=headers(tenant), json=payload)
        assert response.status_code == 400, response.text
    response = client.post(route, headers=headers(tenant), json={"texts": ["Patient has asthma."]})
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    assert store.get(job_id).tenant_id == tenant
    for status_route in ("/api/v1/jobs/", "/api/v1/batch/status/"):
        same = client.get(status_route + job_id, headers=headers(tenant))
        assert same.status_code == 200
        assert same.json()["tenant_id"] == tenant
        assert (
            client.get(status_route + job_id, headers=headers(tenant + "other")).status_code == 404
        )


def test_quarantine_rejects_invalid_action_and_tenant_mismatch(client, r5_live):
    tenant, _, _, audit = r5_live
    payload = {"item_id": "absent", "action": "INVALID"}
    response = client.post("/api/v1/quarantine/adjudicate", headers=headers(tenant), json=payload)
    assert response.status_code == 400
    assert not audit.get_logs()
    for target in (tenant + "other", "ALL", "SYSTEM"):
        response = client.post(
            "/api/v1/quarantine/adjudicate",
            headers=headers(tenant),
            json={"item_id": "absent", "action": "APPROVE", "tenant_id": target},
        )
        assert response.status_code == 400
    assert not audit.get_logs()


def test_batch_capacity_rejected_without_creating_job(client, r5_live):
    tenant, _, store, _ = r5_live
    for _ in range(8):
        assert routes_batch._JOB_SLOTS.acquire(blocking=False)
    try:
        response = client.post(
            "/api/v1/batch/submit",
            headers=headers(tenant),
            json={"texts": ["Patient has asthma."]},
        )
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "BATCH_QUEUE_FULL"
        assert store.list_job_ids(tenant_id=tenant) == []
    finally:
        for _ in range(8):
            routes_batch._JOB_SLOTS.release()


def test_clinical_prediction_without_graph_fails_closed():
    from types import SimpleNamespace

    from medtext2kg.pipeline.engine_factory import ClinicalStudentEngineAdapter

    engine = SimpleNamespace(predict=lambda sample: SimpleNamespace(graph=None, status="FAILED"))
    adapter = ClinicalStudentEngineAdapter(engine)
    with pytest.raises(RuntimeError, match="Clinical inference did not produce a graph"):
        adapter.predict("Synthetic clinical narrative")


def test_clinical_mode_fails_closed_and_disables_mock_auth(monkeypatch):
    import secrets

    from medtext2kg.auth.jwt_validator import reset_jwt_validator
    from medtext2kg.config import get_settings
    from medtext2kg.pipeline.engine_factory import (
        EngineConfigurationError,
        reset_shared_student_model,
    )

    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setenv("JWT_SECRET_KEY", secrets.token_urlsafe(48))
    monkeypatch.delenv("STUDENT_ADAPTER_PATH", raising=False)
    monkeypatch.delenv("STUDENT_TRAINING_CONFIG_PATH", raising=False)
    get_settings.cache_clear()
    reset_jwt_validator()
    reset_shared_student_model()
    with pytest.raises(EngineConfigurationError):
        with TestClient(create_app()):
            pass
    client = TestClient(create_app())
    assert client.get("/api/v1/auth/mock-token").status_code == 404
    assert (
        client.get(
            "/api/v1/batch/sample", headers={"Authorization": "Bearer test_token_admin"}
        ).status_code
        == 401
    )
