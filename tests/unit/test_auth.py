"""Unit tests for Enterprise OIDC/OAuth2 JWT Authentication and Fine-Grained RBAC (R5-01)."""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import jwt
import pytest
from fastapi import status
from fastapi.testclient import TestClient

from medtext2kg.api.main import app
from medtext2kg.auth.jwt_validator import (
    JWTAuthError,
    JWTExpiredError,
    JWTInvalidSignatureError,
    JWTValidationError,
    JWTValidator,
    get_jwt_validator,
)
from medtext2kg.auth.models import AuthenticatedUser, UserRole


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def jwt_validator() -> JWTValidator:
    return get_jwt_validator()


# ------------------------------------------------------------------------------
# 1. JWT Validator Core Unit Tests
# ------------------------------------------------------------------------------
def test_hs256_token_generation_and_validation(jwt_validator: JWTValidator):
    user = AuthenticatedUser(
        user_id="usr-hs256-test",
        username="hs256_user",
        roles=[UserRole.CLINICIAN],
        tenant_id="tenant_hospital_a",
    )
    token = jwt_validator.create_access_token(user, algorithm="HS256")
    assert isinstance(token, str)

    decoded = jwt_validator.decode_token(token)
    assert decoded.user_id == user.user_id
    assert decoded.username == user.username
    assert UserRole.CLINICIAN in decoded.roles
    assert decoded.tenant_id == "tenant_hospital_a"


def test_rs256_token_generation_and_validation(jwt_validator: JWTValidator):
    user = AuthenticatedUser(
        user_id="usr-rs256-test",
        username="rs256_user",
        roles=[UserRole.REVIEWER, UserRole.CLINICIAN],
        tenant_id="tenant_hospital_b",
    )
    token = jwt_validator.create_access_token(user, algorithm="RS256")
    assert isinstance(token, str)

    decoded = jwt_validator.decode_token(token)
    assert decoded.user_id == user.user_id
    assert decoded.username == user.username
    assert UserRole.REVIEWER in decoded.roles
    assert decoded.tenant_id == "tenant_hospital_b"


def test_expired_token_raises_jwt_expired_error(jwt_validator: JWTValidator):
    user = AuthenticatedUser(
        user_id="usr-expired",
        username="expired_user",
        roles=[UserRole.CLINICIAN],
        tenant_id="tenant_test",
    )
    token = jwt_validator.create_access_token(user, expires_delta=timedelta(seconds=-60))
    with pytest.raises(JWTExpiredError) as exc_info:
        jwt_validator.decode_token(token)
    assert "expired" in str(exc_info.value).lower()


def test_tampered_token_signature_raises_error(jwt_validator: JWTValidator):
    user = AuthenticatedUser(
        user_id="usr-tamper",
        username="tamper_user",
        roles=[UserRole.CLINICIAN],
        tenant_id="tenant_test",
    )
    token = jwt_validator.create_access_token(user, algorithm="HS256")
    parts = token.split(".")
    tampered_sig = parts[2][:-4] + "xxxx"
    tampered_token = f"{parts[0]}.{parts[1]}.{tampered_sig}"

    with pytest.raises((JWTInvalidSignatureError, JWTAuthError)):
        jwt_validator.decode_token(tampered_token)


def test_invalid_issuer_and_audience(jwt_validator: JWTValidator):
    now = datetime.now(timezone.utc)
    payload = {
        "sub": "usr-bad-claims",
        "name": "bad_claims_user",
        "roles": ["CLINICIAN"],
        "tenant_id": "tenant_test",
        "iss": "https://untrusted-issuer.org",
        "aud": "wrong-audience",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=1)).timestamp()),
    }
    raw_token = jwt.encode(payload, jwt_validator.secret_key, algorithm="HS256")

    with pytest.raises(JWTValidationError):
        jwt_validator.decode_token(raw_token)


# ------------------------------------------------------------------------------
# 2. HTTP Endpoint Authentication Guard Tests
# ------------------------------------------------------------------------------
def test_missing_token_on_protected_endpoint(client: TestClient):
    response = client.get("/api/v1/audit/logs")
    assert response.status_code == status.HTTP_401_UNAUTHORIZED
    detail = response.json()["detail"]
    assert detail["code"] == "AUTHENTICATION_REQUIRED"


def test_expired_token_http_status_401(client: TestClient, jwt_validator: JWTValidator):
    user = AuthenticatedUser(
        user_id="usr-exp-http",
        username="expired_clinician",
        roles=[UserRole.CLINICIAN],
        tenant_id="tenant_test",
    )
    token = jwt_validator.create_access_token(user, expires_delta=timedelta(seconds=-120))
    headers = {"Authorization": f"Bearer {token}"}

    response = client.post(
        "/api/v1/pipeline/process",
        json={"text": "Patient has bronchitis.", "persist_to_graph": False},
        headers=headers,
    )
    assert response.status_code == status.HTTP_401_UNAUTHORIZED
    detail = response.json()["detail"]
    assert detail["code"] == "TOKEN_EXPIRED"


def test_tampered_token_http_status_401(client: TestClient, jwt_validator: JWTValidator):
    user = AuthenticatedUser(
        user_id="usr-tamper-http",
        username="tamper_clinician",
        roles=[UserRole.CLINICIAN],
        tenant_id="tenant_test",
    )
    token = jwt_validator.create_access_token(user, algorithm="HS256")
    tampered = token[:-5] + "AAAAA"
    headers = {"Authorization": f"Bearer {tampered}"}

    response = client.get("/api/v1/quarantine/records", headers=headers)
    assert response.status_code == status.HTTP_401_UNAUTHORIZED
    detail = response.json()["detail"]
    assert detail["code"] == "INVALID_CREDENTIALS"


# ------------------------------------------------------------------------------
# 3. RBAC 4-Tier Matrix Tests
# ------------------------------------------------------------------------------
def test_clinician_cannot_review_quarantine(client: TestClient, jwt_validator: JWTValidator):
    user = AuthenticatedUser(
        user_id="usr-clinician-01",
        username="dr_clinician",
        roles=[UserRole.CLINICIAN],
        tenant_id="tenant_hospital_a",
    )
    token = jwt_validator.create_access_token(user)
    headers = {"Authorization": f"Bearer {token}"}

    response = client.post(
        "/api/v1/quarantine/rec-001/review",
        json={"action": "approve"},
        headers=headers,
    )
    assert response.status_code == status.HTTP_403_FORBIDDEN
    detail = response.json()["detail"]
    assert detail["code"] == "FORBIDDEN_INSUFFICIENT_PERMISSIONS"


def test_reviewer_can_review_quarantine(client: TestClient, jwt_validator: JWTValidator):
    user = AuthenticatedUser(
        user_id="usr-reviewer-01",
        username="dr_reviewer",
        roles=[UserRole.REVIEWER],
        tenant_id="tenant_hospital_a",
    )
    token = jwt_validator.create_access_token(user)
    headers = {"Authorization": f"Bearer {token}"}

    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_sink.approve_quarantined_record.return_value = True
        mock_sink_fn.return_value = mock_sink

        response = client.post(
            "/api/v1/quarantine/rec-001/review",
            json={"action": "approve"},
            headers=headers,
        )
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["status"] == "APPROVED"
        assert data["reviewer_id"] == "dr_reviewer"


def test_clinician_cannot_view_audit_logs(client: TestClient, jwt_validator: JWTValidator):
    user = AuthenticatedUser(
        user_id="usr-clinician-02",
        username="clinician_bob",
        roles=[UserRole.CLINICIAN],
        tenant_id="tenant_hospital_a",
    )
    token = jwt_validator.create_access_token(user)
    headers = {"Authorization": f"Bearer {token}"}

    response = client.get("/api/v1/audit/logs", headers=headers)
    assert response.status_code == status.HTTP_403_FORBIDDEN
    detail = response.json()["detail"]
    assert detail["code"] == "FORBIDDEN_INSUFFICIENT_PERMISSIONS"


def test_auditor_can_view_audit_logs(client: TestClient, jwt_validator: JWTValidator):
    user = AuthenticatedUser(
        user_id="usr-auditor-01",
        username="compliance_auditor",
        roles=[UserRole.AUDITOR],
        tenant_id="tenant_hospital_a",
    )
    token = jwt_validator.create_access_token(user)
    headers = {"Authorization": f"Bearer {token}"}

    response = client.get("/api/v1/audit/logs", headers=headers)
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert "total_logs" in data
    assert isinstance(data["logs"], list)


def test_auditor_cannot_process_pipeline(client: TestClient, jwt_validator: JWTValidator):
    user = AuthenticatedUser(
        user_id="usr-auditor-02",
        username="compliance_officer",
        roles=[UserRole.AUDITOR],
        tenant_id="tenant_hospital_a",
    )
    token = jwt_validator.create_access_token(user)
    headers = {"Authorization": f"Bearer {token}"}

    response = client.post(
        "/api/v1/pipeline/process",
        json={"text": "Patient with cough.", "persist_to_graph": False},
        headers=headers,
    )
    assert response.status_code == status.HTTP_403_FORBIDDEN
    detail = response.json()["detail"]
    assert detail["code"] == "FORBIDDEN_INSUFFICIENT_PERMISSIONS"


def test_auditor_cannot_access_foreign_tenant_audit_logs(
    client: TestClient, jwt_validator: JWTValidator
):
    user = AuthenticatedUser(
        user_id="usr-auditor-03",
        username="auditor_hosp_a",
        roles=[UserRole.AUDITOR],
        tenant_id="tenant_hospital_a",
    )
    token = jwt_validator.create_access_token(user)
    headers = {"Authorization": f"Bearer {token}"}

    # Auditor from Hospital A requests Hospital B's logs -> HTTP 403 Forbidden
    response = client.get("/api/v1/audit/logs?tenant_id=tenant_hospital_b", headers=headers)
    assert response.status_code == status.HTTP_403_FORBIDDEN
    detail = response.json()["detail"]
    assert detail["code"] == "TENANT_ACCESS_DENIED"


def test_system_admin_has_superuser_access(client: TestClient, jwt_validator: JWTValidator):
    admin = AuthenticatedUser(
        user_id="usr-sysadmin-01",
        username="super_admin",
        roles=[UserRole.SYSTEM_ADMIN],
        tenant_id="system",
    )
    token = jwt_validator.create_access_token(admin)
    headers = {"Authorization": f"Bearer {token}"}

    # Admin can view audit logs across all tenants
    res_audit = client.get("/api/v1/audit/logs?tenant_id=tenant_hospital_b", headers=headers)
    assert res_audit.status_code == status.HTTP_200_OK

    # Admin can view quarantine
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_sink.get_quarantine_records.return_value = []
        mock_sink_fn.return_value = mock_sink

        res_quar = client.get("/api/v1/quarantine/records", headers=headers)
        assert res_quar.status_code == status.HTTP_200_OK
