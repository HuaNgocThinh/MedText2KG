"""Unit tests for Release 4 security, authentication, RBAC, and reviewer anti-spoofing."""

from unittest.mock import MagicMock, patch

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


def test_reviewer_anti_spoofing_adjudication(client: TestClient):
    """Verify reviewer_id is derived from authenticated principal, ignoring body spoofing."""
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_sink.reject_quarantined_record.return_value = True
        mock_sink_fn.return_value = mock_sink

        headers = {"Authorization": "Bearer test_token_physician"}
        payload = {
            "action": "reject",
            "notes": "Rejected by physician",
            "reviewer_id": "spoofed_dr_house_external",
        }

        response = client.post(
            "/api/v1/quarantine/rec-spoof-123/review",
            json=payload,
            headers=headers,
        )
        assert response.status_code == status.HTTP_200_OK
        data = response.json()

        assert data["reviewer_id"] == "dr_physician_01"
        assert data["reviewer_id"] != "spoofed_dr_house_external"
        assert data["status"] == "REJECTED"
