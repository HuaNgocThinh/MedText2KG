"""Unit tests for Release 4 security, authentication, RBAC, and reviewer anti-spoofing."""

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from medtext2kg.api.main import app
from medtext2kg.api.security import (
    UserRole,
    validate_token,
)


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_token_validation_known_tokens():
    user_res = validate_token("test_token_researcher")
    assert user_res is not None
    assert user_res.role == UserRole.CLINICAL_RESEARCHER
    assert user_res.username == "researcher_jane"

    user_phys = validate_token("test_token_physician")
    assert user_phys is not None
    assert user_phys.role == UserRole.PHYSICIAN_REVIEWER
    assert user_phys.username == "dr_physician_01"

    user_admin = validate_token("test_token_admin")
    assert user_admin is not None
    assert user_admin.role == UserRole.SYSTEM_ADMIN
    assert user_admin.username == "sysadmin_root"


def test_token_validation_invalid_tokens():
    assert validate_token("invalid_token_123") is None
    assert validate_token("") is None
    assert validate_token("Bearer something") is None


def test_unauthenticated_request_blocked(client: TestClient):
    response = client.get("/api/v1/quarantine/")
    assert response.status_code == status.HTTP_401_UNAUTHORIZED
    data = response.json()
    assert data["detail"]["code"] == "AUTHENTICATION_REQUIRED"


def test_invalid_token_request_blocked(client: TestClient):
    headers = {"Authorization": "Bearer totally_bogus_token"}
    response = client.get("/api/v1/quarantine/", headers=headers)
    assert response.status_code == status.HTTP_401_UNAUTHORIZED
    data = response.json()
    assert data["detail"]["code"] == "INVALID_CREDENTIALS"


def test_rbac_insufficient_privileges_forbidden(client: TestClient):
    headers = {"Authorization": "Bearer test_token_researcher"}
    payload = {"action": "approve"}

    response = client.post("/api/v1/quarantine/test-rec-1/review", json=payload, headers=headers)
    assert response.status_code == status.HTTP_403_FORBIDDEN
    data = response.json()
    assert data["detail"]["code"] == "FORBIDDEN_INSUFFICIENT_PERMISSIONS"


def test_reviewer_anti_spoofing_adjudication(client: TestClient, r5_live, monkeypatch):
    from medtext2kg.api import routes_quarantine
    from medtext2kg.quarantine.adjudicator import QuarantineAdjudicator

    tenant, sink, _, audit = r5_live
    with sink.session() as session:
        session.run(
            "CREATE (:QuarantineEntity {id: 'rec-spoof-123', tenant_id: $tenant, "
            "review_status: 'PENDING_REVIEW'})",
            tenant=tenant,
        ).consume()
    adjudicator = QuarantineAdjudicator(sink, audit)
    monkeypatch.setattr(routes_quarantine, "get_adjudicator", lambda: adjudicator)
    response = client.post(
        "/api/v1/quarantine/rec-spoof-123/review",
        json={
            "action": "reject",
            "notes": "Rejected by physician",
            "reviewer_id": "spoofed_dr_house_external",
        },
        headers={"Authorization": "Bearer test_token_physician", "X-Tenant-ID": tenant},
    )
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["reviewer_id"] == validate_token("test_token_physician").user_id
    assert data["reviewer_id"] != "spoofed_dr_house_external"
    assert data["status"] == "ADJUDICATED_REJECTED"
