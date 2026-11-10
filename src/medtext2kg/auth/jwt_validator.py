"""Enterprise OIDC/OAuth2 JWT Validator & Mock Token Provider (R5-01)."""

from __future__ import annotations

import logging
import os
import time
from datetime import timedelta
from typing import Any

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from medtext2kg.auth.models import AuthenticatedUser, UserRole

logger = logging.getLogger(__name__)


class JWTAuthError(Exception):
    """Base exception for JWT authentication failures."""

    def __init__(self, message: str, code: str = "INVALID_TOKEN") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class JWTExpiredError(JWTAuthError):
    """Token has expired."""

    def __init__(self, message: str = "Token signature has expired.") -> None:
        super().__init__(message, code="TOKEN_EXPIRED")


class JWTInvalidSignatureError(JWTAuthError):
    """Token signature verification failed."""

    def __init__(self, message: str = "Token signature verification failed.") -> None:
        super().__init__(message, code="INVALID_SIGNATURE")


class JWTValidationError(JWTAuthError):
    """Token payload validation failed (iss, aud, nbf)."""

    def __init__(self, message: str, code: str = "INVALID_CLAIMS") -> None:
        super().__init__(message, code=code)


# Static dev and mock principals for backward compatibility
MOCK_STATIC_TOKENS: dict[str, AuthenticatedUser] = {
    "test_token_researcher": AuthenticatedUser(
        user_id="usr-researcher-02",
        username="researcher_jane",
        roles=[UserRole.CLINICAL_RESEARCHER, UserRole.CLINICIAN],
        email="jane.researcher@medtext2kg.org",
        tenant_id="default_tenant",
    ),
    "test_token_physician": AuthenticatedUser(
        user_id="usr-physician-02",
        username="dr_physician_01",
        roles=[UserRole.PHYSICIAN_REVIEWER, UserRole.REVIEWER],
        email="dr.physician01@hospital.org",
        tenant_id="default_tenant",
    ),
    "test_token_admin": AuthenticatedUser(
        user_id="usr-admin-02",
        username="sysadmin_root",
        roles=[UserRole.SYSTEM_ADMIN],
        email="root@medtext2kg.org",
        tenant_id="default_tenant",
    ),
    "test_token_auditor": AuthenticatedUser(
        user_id="usr-auditor-01",
        username="auditor_compliance",
        roles=[UserRole.AUDITOR],
        email="auditor@medtext2kg.org",
        tenant_id="default_tenant",
    ),
    "researcher-token-123": AuthenticatedUser(
        user_id="usr-researcher-01",
        username="Researcher_Emma",
        roles=[UserRole.CLINICIAN, UserRole.CLINICAL_RESEARCHER],
        email="emma.watson@clinical.org",
        tenant_id="default_tenant",
    ),
    "physician-token-456": AuthenticatedUser(
        user_id="usr-physician-01",
        username="DR_ALICE_WALKER",
        roles=[UserRole.REVIEWER, UserRole.PHYSICIAN_REVIEWER],
        email="alice.walker@hospital.org",
        tenant_id="default_tenant",
    ),
    "admin-token-789": AuthenticatedUser(
        user_id="usr-admin-01",
        username="Admin_Alex",
        roles=[UserRole.SYSTEM_ADMIN],
        email="admin@medtext2kg.org",
        tenant_id="default_tenant",
    ),
    "demo-clinician": AuthenticatedUser(
        user_id="usr-demo-clinician",
        username="demo_clinician",
        roles=[UserRole.CLINICIAN],
        email="clinician@hospital.org",
        tenant_id="default_tenant",
    ),
    "demo-reviewer": AuthenticatedUser(
        user_id="usr-demo-reviewer",
        username="demo_reviewer",
        roles=[UserRole.REVIEWER],
        email="reviewer@hospital.org",
        tenant_id="default_tenant",
    ),
    "demo-admin": AuthenticatedUser(
        user_id="usr-demo-admin",
        username="demo_admin",
        roles=[UserRole.SYSTEM_ADMIN],
        email="admin@hospital.org",
        tenant_id="default_tenant",
    ),
    "demo-auditor": AuthenticatedUser(
        user_id="usr-demo-auditor",
        username="demo_auditor",
        roles=[UserRole.AUDITOR],
        email="auditor@hospital.org",
        tenant_id="default_tenant",
    ),
}


class JWTValidator:
    """Enterprise JWT Token Validator supporting RS256/HS256 and Mock Provider mode."""

    def __init__(
        self,
        *,
        auth_provider: str | None = None,
        algorithm: str = "HS256",
        secret_key: str | None = None,
        public_key: str | None = None,
        private_key: str | None = None,
        issuer: str | None = "https://auth.medtext2kg.org/realms/medtext2kg",
        audience: str | None = "medtext2kg-api",
    ) -> None:
        self.auth_provider = (
            auth_provider
            or os.getenv("AUTH_PROVIDER", "mock")
        ).lower()
        self.algorithm = algorithm.upper()
        self.issuer = issuer
        self.audience = audience
        self.secret_key = secret_key or os.getenv(
            "JWT_SECRET_KEY", "medtext2kg-super-secret-key-for-r5-enterprise-2026"
        )

        self.public_key = public_key
        self.private_key = private_key

        if self.algorithm == "RS256" and not (self.public_key and self.private_key):
            self._generate_rsa_keypair()

    def _generate_rsa_keypair(self) -> None:
        """Generate ephemeral RSA-2048 keypair for local/mock RS256 signing."""
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.private_key = key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode()
        self.public_key = key.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        ).decode()

    def create_access_token(
        self,
        user: AuthenticatedUser,
        *,
        expires_in_seconds: int = 3600,
        expires_delta: timedelta | None = None,
        custom_claims: dict[str, Any] | None = None,
        algorithm: str | None = None,
        key: str | None = None,
    ) -> str:
        """Generate a signed JWT for the given user principal."""
        if expires_delta is not None:
            expires_in_seconds = int(expires_delta.total_seconds())

        now = int(time.time())
        exp = now + expires_in_seconds
        algo = (algorithm or self.algorithm).upper()

        payload: dict[str, Any] = {
            "sub": user.user_id,
            "username": user.username,
            "email": user.email,
            "roles": [r.value for r in user.roles],
            "tenant_id": user.tenant_id,
            "is_active": user.is_active,
            "iat": now,
            "exp": exp,
        }

        if self.issuer:
            payload["iss"] = self.issuer
        if self.audience:
            payload["aud"] = self.audience

        if custom_claims:
            payload.update(custom_claims)

        if algo == "RS256" and not self.private_key:
            self._generate_rsa_keypair()

        signing_key = key or (self.private_key if algo == "RS256" else self.secret_key)
        if not signing_key:
            raise JWTAuthError("No signing key available for JWT creation", code="CONFIG_ERROR")

        return jwt.encode(payload, signing_key, algorithm=algo)

    def create_mock_token(
        self,
        role: UserRole | str = UserRole.CLINICIAN,
        tenant_id: str = "tenant_hospital_a",
        username: str | None = None,
        user_id: str | None = None,
        email: str | None = None,
    ) -> tuple[str, AuthenticatedUser]:
        """Generate a signed mock JWT token and corresponding AuthenticatedUser principal."""
        if isinstance(role, str):
            clean_r = role.strip().upper()
            try:
                target_role = UserRole(clean_r)
            except ValueError:
                if clean_r in ("RESEARCHER", "CLINICAL_RESEARCHER"):
                    target_role = UserRole.CLINICIAN
                elif clean_r in ("PHYSICIAN", "PHYSICIAN_REVIEWER"):
                    target_role = UserRole.REVIEWER
                elif clean_r in ("ADMIN", "SYSADMIN"):
                    target_role = UserRole.SYSTEM_ADMIN
                else:
                    target_role = UserRole.CLINICIAN
        else:
            target_role = role

        clean_tenant = tenant_id.strip() if tenant_id and tenant_id.strip() else "default_tenant"
        clean_username = (
            username.strip()
            if username and username.strip()
            else f"demo_{target_role.value.lower()}"
        )
        uid = user_id or f"usr-{clean_username.lower().replace('_', '-')}"
        mail = email or f"{clean_username.lower()}@hospital.org"

        user = AuthenticatedUser(
            user_id=uid,
            username=clean_username,
            email=mail,
            roles=[target_role],
            tenant_id=clean_tenant,
            is_active=True,
        )
        # Configure TTL to a minimum of 24 hours for mock tokens (R5-02 optimization)
        token = self.create_access_token(
            user,
            expires_delta=timedelta(hours=24),
            custom_claims={"is_mock": True},
        )
        return token, user

    def decode_token(
        self,
        token: str,
        *,
        verify_exp: bool = True,
        verify_claims: bool = True,
        tenant_id: str | None = None,
    ) -> AuthenticatedUser:
        """Decode and rigorously validate a JWT Bearer token into an AuthenticatedUser."""
        if not token or not isinstance(token, str):
            raise JWTAuthError("Token cannot be empty", code="EMPTY_TOKEN")

        clean_token = token.strip()
        if clean_token.lower().startswith("bearer "):
            clean_token = clean_token[7:].strip()

        # Check mock/dev static tokens when in mock mode
        if self.auth_provider == "mock" and clean_token in MOCK_STATIC_TOKENS:
            user = MOCK_STATIC_TOKENS[clean_token].model_copy(deep=True)
            if tenant_id and tenant_id.strip():
                user.tenant_id = tenant_id.strip()
            return user

        # Determine verification key based on token header algorithm or configured algorithm
        try:
            unverified_header = jwt.get_unverified_header(clean_token)
            token_algo = str(unverified_header.get("alg", self.algorithm)).upper()
        except Exception:
            token_algo = self.algorithm

        if token_algo == "RS256":
            if not self.public_key and not self.private_key:
                self._generate_rsa_keypair()
            verification_key = self.public_key
        else:
            verification_key = self.secret_key

        if not verification_key:
            raise JWTAuthError("Verification key not configured", code="CONFIG_ERROR")

        # In mock mode, relax expiration check for mock-generated tokens to avoid session interruption
        decode_verify_exp = verify_exp
        if self.auth_provider == "mock":
            try:
                unverified_payload = jwt.decode(
                    clean_token,
                    options={"verify_signature": False},
                )
                if unverified_payload.get("is_mock") or str(unverified_payload.get("sub", "")).startswith("usr-demo"):
                    decode_verify_exp = False
            except Exception:
                pass

        decode_options = {
            "verify_signature": True,
            "verify_exp": decode_verify_exp,
            "verify_iat": True,
            "verify_iss": verify_claims and bool(self.issuer),
            "verify_aud": verify_claims and bool(self.audience),
        }

        try:
            payload = jwt.decode(
                clean_token,
                verification_key,
                algorithms=[self.algorithm, "HS256", "RS256"],
                issuer=self.issuer if verify_claims else None,
                audience=self.audience if verify_claims else None,
                options=decode_options,
            )
        except jwt.ExpiredSignatureError as exc:
            logger.warning("JWT validation failed: Signature expired (%s)", exc)
            raise JWTExpiredError("Token has expired.") from exc
        except jwt.InvalidSignatureError as exc:
            logger.warning("JWT validation failed: Invalid signature (%s)", exc)
            raise JWTInvalidSignatureError("Token signature verification failed.") from exc
        except jwt.InvalidIssuerError as exc:
            logger.warning("JWT validation failed: Invalid issuer (%s)", exc)
            raise JWTValidationError(
                f"Invalid token issuer: {exc}", code="INVALID_ISSUER"
            ) from exc
        except jwt.InvalidAudienceError as exc:
            logger.warning("JWT validation failed: Invalid audience (%s)", exc)
            raise JWTValidationError(
                f"Invalid token audience: {exc}", code="INVALID_AUDIENCE"
            ) from exc
        except jwt.DecodeError as exc:
            logger.warning("JWT validation failed: Malformed token (%s)", exc)
            raise JWTValidationError(
                f"Malformed or undecodable token: {exc}", code="MALFORMED_TOKEN"
            ) from exc
        except Exception as exc:
            logger.warning("JWT validation unexpected failure: %s", exc)
            raise JWTAuthError(
                f"JWT verification failure: {exc}", code="VERIFICATION_FAILED"
            ) from exc

        # Extract claims
        user_id = payload.get("sub") or payload.get("user_id") or "usr-anonymous"
        username = payload.get("username") or payload.get("preferred_username") or user_id
        email = payload.get("email", "")
        tenant_id = payload.get("tenant_id") or "default_tenant"
        is_active = payload.get("is_active", True)

        raw_roles = payload.get("roles") or payload.get("realm_access", {}).get("roles") or []
        if isinstance(raw_roles, str):
            raw_roles = [raw_roles]
        elif not isinstance(raw_roles, list):
            raw_roles = []

        roles: list[UserRole] = []
        for r_str in raw_roles:
            try:
                roles.append(UserRole(str(r_str).upper()))
            except ValueError:
                pass

        if not roles:
            roles = [UserRole.CLINICIAN]

        return AuthenticatedUser(
            user_id=str(user_id),
            username=str(username),
            email=str(email),
            roles=roles,
            tenant_id=str(tenant_id),
            is_active=bool(is_active),
        )


# Global default validator instance
_default_jwt_validator: JWTValidator | None = None


def get_jwt_validator() -> JWTValidator:
    """Retrieve or initialize singleton JWTValidator."""
    global _default_jwt_validator
    if _default_jwt_validator is None:
        _default_jwt_validator = JWTValidator()
    return _default_jwt_validator
