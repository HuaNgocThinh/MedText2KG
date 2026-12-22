"""Unit tests for Enterprise OIDC/OAuth2 JWT Authentication and Fine-Grained RBAC (R5-01)."""

from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi import status
from fastapi.testclient import TestClient

from medtext2kg.api.main import app, create_app
from medtext2kg.auth.jwt_validator import (
    JWTAuthError,
    JWTConfigurationError,
    JWTExpiredError,
    JWTInvalidSignatureError,
    JWTValidationError,
    JWTValidator,
    get_jwt_validator,
    reset_jwt_validator,
)
from medtext2kg.auth.models import AuthenticatedUser, UserRole
from medtext2kg.config import get_settings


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
    token = jwt_validator.create_access_token(user)
    assert isinstance(token, str)

    decoded = jwt_validator.decode_token(token)
    assert decoded.user_id == user.user_id
    assert decoded.username == user.username
    assert UserRole.CLINICIAN in decoded.roles
    assert decoded.tenant_id == "tenant_hospital_a"


def test_rs256_token_generation_and_validation():
    rs256_validator = JWTValidator(algorithm="RS256")
    user = AuthenticatedUser(
        user_id="usr-rs256-test",
        username="rs256_user",
        roles=[UserRole.REVIEWER, UserRole.CLINICIAN],
        tenant_id="tenant_hospital_b",
    )
    token = rs256_validator.create_access_token(user)
    assert isinstance(token, str)

    decoded = rs256_validator.decode_token(token)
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
    token = jwt_validator.create_access_token(user)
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
    token = jwt_validator.create_access_token(user)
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


def test_reviewer_can_review_quarantine(
    client: TestClient, jwt_validator: JWTValidator, r5_live, monkeypatch
):
    from medtext2kg.api import routes_quarantine
    from medtext2kg.quarantine.adjudicator import QuarantineAdjudicator

    tenant, sink, _, audit = r5_live
    user = AuthenticatedUser(
        user_id="usr-reviewer-01",
        username="dr_reviewer",
        roles=[UserRole.REVIEWER],
        tenant_id=tenant,
    )
    token = jwt_validator.create_access_token(user)
    with sink.session() as session:
        session.run(
            "CREATE (:QuarantineEntity {id: 'rec-001', tenant_id: $tenant, "
            "review_status: 'PENDING_REVIEW'})",
            tenant=tenant,
        ).consume()
    adjudicator = QuarantineAdjudicator(sink, audit)
    monkeypatch.setattr(routes_quarantine, "get_adjudicator", lambda: adjudicator)
    response = client.post(
        "/api/v1/quarantine/rec-001/review",
        json={"action": "approve"},
        headers={"Authorization": f"Bearer {token}", "X-Tenant-ID": tenant},
    )
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["status"] == "MANUAL_APPROVED"
    assert data["reviewer_id"] == user.user_id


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


def test_system_admin_has_superuser_access(
    client: TestClient, jwt_validator: JWTValidator, r5_live
):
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

    res_quar = client.get(
        "/api/v1/quarantine/records", headers={**headers, "X-Tenant-ID": r5_live[0]}
    )
    assert res_quar.status_code == status.HTTP_200_OK
    assert res_quar.json()["records"] == []


# ------------------------------------------------------------------------------
# 4. Mock Token & Tenant Binding Unit Tests (R5-02 Hotfix)
# ------------------------------------------------------------------------------
def test_mock_token_endpoint_generates_valid_jwt(client: TestClient, r5_live):
    """Ensure /api/v1/auth/mock-token mints a valid signed JWT with requested tenant."""
    response = client.get(f"/api/v1/auth/mock-token?role=CLINICIAN&tenant_id={r5_live[0]}")
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert data["tenant_id"] == r5_live[0]
    assert data["user"]["tenant_id"] == r5_live[0]
    assert "CLINICIAN" in data["user"]["roles"]

    # Verify that the minted JWT can be used to authenticate requests
    auth_headers = {
        "Authorization": f"Bearer {data['access_token']}",
        "X-Tenant-ID": r5_live[0],
    }
    batch_res = client.post(
        "/api/v1/jobs/submit",
        json={"texts": ["Patient diagnosed with acute asthma."]},
        headers=auth_headers,
    )
    assert batch_res.status_code == status.HTTP_202_ACCEPTED
    assert batch_res.json()["status"] == "PENDING"


def test_static_demo_clinician_with_x_tenant_id_allows_batch_and_pipeline(
    client: TestClient, r5_live
):
    """Ensure static mock token demo-clinician with X-Tenant-ID binds dynamically and succeeds."""
    headers = {
        "Authorization": "Bearer demo-clinician",
        "X-Tenant-ID": r5_live[0],
    }

    # 1. Test /api/v1/jobs/submit
    res_batch = client.post(
        "/api/v1/jobs/submit",
        json={"texts": ["Clinician narrative for Hospital Alpha."]},
        headers=headers,
    )
    assert res_batch.status_code == status.HTTP_202_ACCEPTED
    assert res_batch.json()["status"] == "PENDING"

    # 2. Test /api/v1/batch alias
    res_alias = client.post(
        "/api/v1/batch",
        json={"texts": ["Batch alias test for Hospital Alpha."]},
        headers=headers,
    )
    assert res_alias.status_code == status.HTTP_202_ACCEPTED
    assert res_alias.json()["status"] == "PENDING"

    # 3. Test /api/v1/pipeline/process without error
    res_pipe = client.post(
        "/api/v1/pipeline/process",
        json={"text": "Patient with dry cough and mild fever.", "persist_to_graph": False},
        headers=headers,
    )
    assert res_pipe.status_code == status.HTTP_200_OK
    data = res_pipe.json()
    assert "document_id" in data
    assert isinstance(data["nodes"], list)


# ------------------------------------------------------------------------------
# 5. Fail-closed configuration and strict claim validation
# ------------------------------------------------------------------------------
def _clinical_env(monkeypatch, **env: str) -> None:
    monkeypatch.setenv("DEMO_MODE", "false")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    reset_jwt_validator()


def _strong_secret() -> str:
    import secrets

    return secrets.token_urlsafe(48)


def _claims(validator: JWTValidator, **overrides) -> dict:
    now = int(datetime.now(timezone.utc).timestamp())
    payload = {
        "sub": "usr-claims",
        "roles": ["CLINICIAN"],
        "tenant_id": "tenant_claims",
        "iss": validator.issuer,
        "aud": validator.audience,
        "iat": now,
        "exp": now + 600,
    }
    payload.update(overrides)
    return {key: value for key, value in payload.items() if value is not None}


def _user(tenant: str = "tenant_claims") -> AuthenticatedUser:
    return AuthenticatedUser(
        user_id="usr-claims", username="claims", roles=[UserRole.CLINICIAN], tenant_id=tenant
    )


def test_clinical_mode_requires_jwt_secret(monkeypatch):
    _clinical_env(monkeypatch)
    with pytest.raises(JWTConfigurationError):
        JWTValidator()


def test_clinical_mode_rejects_short_secret(monkeypatch):
    _clinical_env(monkeypatch, JWT_SECRET_KEY="too-short-secret")
    with pytest.raises(JWTConfigurationError):
        JWTValidator()


def test_clinical_mode_rejects_mock_provider(monkeypatch):
    _clinical_env(monkeypatch, JWT_SECRET_KEY=_strong_secret(), AUTH_PROVIDER="mock")
    with pytest.raises(JWTConfigurationError):
        JWTValidator()


def test_clinical_mode_rs256_requires_public_key(monkeypatch):
    _clinical_env(monkeypatch, JWT_SECRET_KEY=_strong_secret())
    with pytest.raises(JWTConfigurationError):
        JWTValidator(algorithm="RS256")


@pytest.mark.parametrize(
    "kwargs", [{"auth_provider": "none"}, {"algorithm": "none"}, {"algorithm": "HS512"}]
)
def test_unsupported_provider_or_algorithm_rejected(kwargs):
    with pytest.raises(JWTConfigurationError):
        JWTValidator(**kwargs)


def test_demo_mode_defaults_to_mock_and_clinical_defaults_to_jwt(monkeypatch):
    assert JWTValidator().auth_provider == "mock"
    _clinical_env(monkeypatch, JWT_SECRET_KEY=_strong_secret())
    assert JWTValidator().auth_provider == "jwt"


def test_demo_secret_is_random_not_hardcoded():
    validator = JWTValidator()
    assert validator.secret_key
    assert "medtext2kg" not in validator.secret_key
    assert len(validator.secret_key) >= 32


def test_clinical_mode_accepts_configured_secret_and_rejects_mock_principals(monkeypatch):
    _clinical_env(monkeypatch, JWT_SECRET_KEY=_strong_secret())
    validator = get_jwt_validator()
    assert validator.decode_token(validator.create_access_token(_user())).user_id == "usr-claims"

    with pytest.raises(JWTAuthError):
        validator.decode_token("test_token_admin")

    mock_token = validator.create_access_token(_user(), custom_claims={"is_mock": True})
    with pytest.raises(JWTValidationError) as exc_info:
        validator.decode_token(mock_token)
    assert exc_info.value.code == "MOCK_TOKEN_REJECTED"


def test_token_signed_with_foreign_secret_rejected(jwt_validator: JWTValidator):
    forged = jwt.encode(_claims(jwt_validator), _strong_secret(), algorithm="HS256")
    with pytest.raises(JWTInvalidSignatureError):
        jwt_validator.decode_token(forged)


def test_validators_accept_only_their_configured_algorithm():
    hs256 = JWTValidator(algorithm="HS256")
    rs256 = JWTValidator(algorithm="RS256")
    for validator, foreign in ((hs256, rs256), (rs256, hs256)):
        token = foreign.create_access_token(_user())
        with pytest.raises(JWTValidationError) as exc_info:
            validator.decode_token(token)
        assert exc_info.value.code == "INVALID_ALGORITHM"


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"sub": None}, "MISSING_CLAIM"),
        ({"exp": None}, "MISSING_CLAIM"),
        ({"iat": None}, "MISSING_CLAIM"),
        ({"iss": None}, "MISSING_CLAIM"),
        ({"aud": None}, "MISSING_CLAIM"),
        ({"sub": "   "}, "INVALID_SUBJECT"),
        ({"tenant_id": None}, "MISSING_TENANT"),
        ({"tenant_id": "   "}, "MISSING_TENANT"),
        ({"tenant_id": 42}, "MISSING_TENANT"),
        ({"roles": None}, "MISSING_ROLES"),
        ({"roles": []}, "MISSING_ROLES"),
        ({"roles": ["UNKNOWN_ROLE"]}, "MISSING_ROLES"),
        ({"roles": {"admin": True}}, "MISSING_ROLES"),
        ({"is_active": "yes"}, "INVALID_CLAIMS"),
    ],
)
def test_incomplete_claims_rejected_without_defaults(jwt_validator, overrides, code):
    token = jwt.encode(_claims(jwt_validator, **overrides), jwt_validator.secret_key, "HS256")
    with pytest.raises(JWTValidationError) as exc_info:
        jwt_validator.decode_token(token)
    assert exc_info.value.code == code


def test_realm_access_roles_are_recognized(jwt_validator: JWTValidator):
    payload = _claims(jwt_validator, roles=None, realm_access={"roles": ["reviewer", "x"]})
    user = jwt_validator.decode_token(jwt.encode(payload, jwt_validator.secret_key, "HS256"))
    assert user.roles == [UserRole.REVIEWER]
    assert user.tenant_id == "tenant_claims"


def test_http_returns_503_when_auth_not_configured(monkeypatch):
    _clinical_env(monkeypatch)
    response = TestClient(create_app()).get(
        "/api/v1/audit/logs", headers={"Authorization": "Bearer any-token"}
    )
    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert response.json()["detail"]["code"] == "AUTH_NOT_CONFIGURED"


def test_startup_refuses_without_jwt_secret(monkeypatch):
    _clinical_env(monkeypatch)
    with pytest.raises(JWTConfigurationError):
        with TestClient(create_app()):
            pass


# ------------------------------------------------------------------------------
# 6. Issuer / audience value matching and RS256 public-key configuration
# ------------------------------------------------------------------------------
def _rsa_pair(bits: int = 2048) -> tuple[str, str]:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=bits)
    private_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    public_pem = (
        key.public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        .decode()
    )
    return private_pem, public_pem


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"iss": "https://untrusted-issuer.org"}, "INVALID_ISSUER"),
        ({"iss": "https://auth.medtext2kg.org/realms/medtext2kg/"}, "INVALID_ISSUER"),
        ({"aud": "wrong-audience"}, "INVALID_AUDIENCE"),
        ({"aud": ["other-api", "another-api"]}, "INVALID_AUDIENCE"),
        ({"aud": "medtext2kg-api-evil"}, "INVALID_AUDIENCE"),
    ],
)
def test_issuer_and_audience_values_must_match(jwt_validator, overrides, code):
    token = jwt.encode(_claims(jwt_validator, **overrides), jwt_validator.secret_key, "HS256")
    with pytest.raises(JWTValidationError) as exc_info:
        jwt_validator.decode_token(token)
    assert exc_info.value.code == code


def test_audience_list_containing_configured_audience_is_accepted(jwt_validator):
    payload = _claims(jwt_validator, aud=["other-api", jwt_validator.audience])
    user = jwt_validator.decode_token(jwt.encode(payload, jwt_validator.secret_key, "HS256"))
    assert user.user_id == "usr-claims"


def test_issuer_and_audience_come_from_settings(monkeypatch):
    _clinical_env(
        monkeypatch,
        JWT_SECRET_KEY=_strong_secret(),
        JWT_ISSUER="https://idp.hospital.example/realms/clinical",
        JWT_AUDIENCE="clinical-kg-api",
    )
    validator = get_jwt_validator()
    assert validator.issuer == "https://idp.hospital.example/realms/clinical"
    assert validator.audience == "clinical-kg-api"
    secret = validator.secret_key

    accepted = jwt.encode(_claims(validator), secret, "HS256")
    assert validator.decode_token(accepted).tenant_id == "tenant_claims"

    default_iss = _claims(validator, iss="https://auth.medtext2kg.org/realms/medtext2kg")
    with pytest.raises(JWTValidationError) as exc_info:
        validator.decode_token(jwt.encode(default_iss, secret, "HS256"))
    assert exc_info.value.code == "INVALID_ISSUER"

    default_aud = _claims(validator, aud="medtext2kg-api")
    with pytest.raises(JWTValidationError) as exc_info:
        validator.decode_token(jwt.encode(default_aud, secret, "HS256"))
    assert exc_info.value.code == "INVALID_AUDIENCE"


@pytest.mark.parametrize("variable", ["JWT_ISSUER", "JWT_AUDIENCE"])
def test_blank_issuer_or_audience_is_a_configuration_error(monkeypatch, variable):
    _clinical_env(monkeypatch, JWT_SECRET_KEY=_strong_secret(), **{variable: "   "})
    with pytest.raises(JWTConfigurationError):
        JWTValidator()


@pytest.mark.parametrize("source", ["inline", "escaped", "file"])
def test_clinical_rs256_verifies_with_configured_public_key(monkeypatch, tmp_path, source):
    private_pem, public_pem = _rsa_pair()
    if source == "inline":
        configured = public_pem
    elif source == "escaped":
        configured = public_pem.replace("\n", "\\n")
    else:
        key_file = tmp_path / "idp_public.pem"
        key_file.write_text(public_pem, encoding="utf-8")
        configured = str(key_file)
    _clinical_env(monkeypatch, JWT_ALGORITHM="RS256", JWT_PUBLIC_KEY=configured)
    validator = get_jwt_validator()
    assert validator.algorithm == "RS256"
    assert validator.private_key is None

    token = jwt.encode(_claims(validator, roles=["AUDITOR"]), private_pem, algorithm="RS256")
    assert validator.decode_token(token).roles == [UserRole.AUDITOR]

    with pytest.raises(JWTConfigurationError):
        validator.create_access_token(_user())

    response = TestClient(create_app()).get(
        "/api/v1/audit/logs", headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == status.HTTP_200_OK


def test_clinical_rs256_rejects_token_from_other_key_and_hs256(monkeypatch):
    _, public_pem = _rsa_pair()
    other_private, _ = _rsa_pair()
    _clinical_env(monkeypatch, JWT_ALGORITHM="RS256", JWT_PUBLIC_KEY=public_pem)
    validator = get_jwt_validator()

    with pytest.raises(JWTInvalidSignatureError):
        validator.decode_token(jwt.encode(_claims(validator), other_private, algorithm="RS256"))

    with pytest.raises(JWTValidationError) as exc_info:
        validator.decode_token(jwt.encode(_claims(validator), _strong_secret(), "HS256"))
    assert exc_info.value.code == "INVALID_ALGORITHM"


def test_invalid_public_key_configuration_rejected(monkeypatch, tmp_path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    ec_pem = (
        ec.generate_private_key(ec.SECP256R1())
        .public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        .decode()
    )
    _, weak_pem = _rsa_pair(1024)
    for configured in (
        str(tmp_path / "missing.pem"),
        "-----BEGIN PUBLIC KEY-----\nnot-a-key\n-----END PUBLIC KEY-----",
        ec_pem,
        weak_pem,
    ):
        _clinical_env(monkeypatch, JWT_ALGORITHM="RS256", JWT_PUBLIC_KEY=configured)
        with pytest.raises(JWTConfigurationError):
            JWTValidator()
