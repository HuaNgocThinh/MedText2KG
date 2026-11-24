"""Enterprise OIDC/OAuth2 JWT Validator & Mock Token Provider (R5-01)."""

from __future__ import annotations

import logging
import secrets
import threading
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from medtext2kg.auth.models import AuthenticatedUser, UserRole
from medtext2kg.config import get_settings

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


class JWTConfigurationError(JWTAuthError):
    """Authentication is misconfigured; the service must not accept tokens."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="AUTH_NOT_CONFIGURED")


SUPPORTED_ALGORITHMS = frozenset({"HS256", "RS256"})
SUPPORTED_AUTH_PROVIDERS = frozenset({"mock", "jwt"})
MIN_HS256_SECRET_LENGTH = 32

_demo_secret: str | None = None
_demo_secret_lock = threading.Lock()


def _demo_signing_secret() -> str:
    # Process-wide so demo tokens survive validator resets but never a restart.
    global _demo_secret
    with _demo_secret_lock:
        if _demo_secret is None:
            _demo_secret = secrets.token_urlsafe(48)
        return _demo_secret


MIN_RSA_KEY_BITS = 2048


def _load_rsa_public_key(value: str) -> str:
    """Return a validated RSA public key PEM from inline PEM text or a file path."""
    raw = value.strip()
    if "-----BEGIN" in raw:
        pem = raw.replace("\\n", "\n")
    else:
        path = Path(raw).expanduser()
        if not path.is_file():
            raise JWTConfigurationError("JWT_PUBLIC_KEY file does not exist.")
        pem = path.read_text(encoding="utf-8")
    try:
        key = serialization.load_pem_public_key(pem.encode())
    except ValueError as exc:
        raise JWTConfigurationError("JWT_PUBLIC_KEY is not a valid PEM public key.") from exc
    if not isinstance(key, rsa.RSAPublicKey):
        raise JWTConfigurationError("JWT_PUBLIC_KEY must be an RSA public key.")
    if key.key_size < MIN_RSA_KEY_BITS:
        raise JWTConfigurationError(f"JWT_PUBLIC_KEY must be at least {MIN_RSA_KEY_BITS} bits.")
    return pem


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
        algorithm: str | None = None,
        secret_key: str | None = None,
        public_key: str | None = None,
        private_key: str | None = None,
        issuer: str | None = None,
        audience: str | None = None,
    ) -> None:
        settings = get_settings()
        demo_mode = settings.demo_mode
        provider = (auth_provider or settings.auth_provider or "").strip().lower()
        self.auth_provider = provider or ("mock" if demo_mode else "jwt")
        if self.auth_provider not in SUPPORTED_AUTH_PROVIDERS:
            raise JWTConfigurationError("Unsupported AUTH_PROVIDER.")
        if self.auth_provider == "mock" and not demo_mode:
            raise JWTConfigurationError("AUTH_PROVIDER=mock requires DEMO_MODE=true.")

        self.algorithm = (algorithm or settings.jwt_algorithm or "").strip().upper()
        if self.algorithm not in SUPPORTED_ALGORITHMS:
            raise JWTConfigurationError("Unsupported JWT algorithm.")
        self.issuer = (issuer if issuer is not None else settings.jwt_issuer).strip()
        self.audience = (audience if audience is not None else settings.jwt_audience).strip()
        if not self.issuer or not self.audience:
            raise JWTConfigurationError("JWT_ISSUER and JWT_AUDIENCE must be configured.")

        env_secret = settings.jwt_secret_key.get_secret_value() if settings.jwt_secret_key else ""
        configured_secret = secret_key or env_secret or None
        self.private_key = private_key
        self.public_key: str | None = None

        if self.algorithm == "HS256":
            if configured_secret is None:
                if not demo_mode:
                    raise JWTConfigurationError(
                        "JWT_SECRET_KEY is required when DEMO_MODE is not enabled."
                    )
                configured_secret = _demo_signing_secret()
            elif not demo_mode and len(configured_secret) < MIN_HS256_SECRET_LENGTH:
                raise JWTConfigurationError(
                    f"JWT_SECRET_KEY must be at least {MIN_HS256_SECRET_LENGTH} characters."
                )
        else:
            configured_public = public_key or settings.jwt_public_key
            if configured_public and configured_public.strip():
                self.public_key = _load_rsa_public_key(configured_public)
            elif not demo_mode:
                raise JWTConfigurationError("RS256 verification requires JWT_PUBLIC_KEY.")
            else:
                self._generate_rsa_keypair()
        self.secret_key = configured_secret if self.algorithm == "HS256" else None

    def _generate_rsa_keypair(self) -> None:
        """Generate ephemeral RSA-2048 keypair for local/mock RS256 signing."""
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.private_key = key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode()
        self.public_key = (
            key.public_key()
            .public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
            .decode()
        )

    def create_access_token(
        self,
        user: AuthenticatedUser,
        *,
        expires_in_seconds: int = 3600,
        expires_delta: timedelta | None = None,
        custom_claims: dict[str, Any] | None = None,
    ) -> str:
        """Generate a signed JWT for the given user principal."""
        if expires_delta is not None:
            expires_in_seconds = int(expires_delta.total_seconds())

        now = int(time.time())
        exp = now + expires_in_seconds

        payload: dict[str, Any] = {
            "sub": user.user_id,
            "username": user.username,
            "email": user.email,
            "roles": [r.value for r in user.roles],
            "tenant_id": user.tenant_id,
            "is_active": user.is_active,
            "iat": now,
            "exp": exp,
            "iss": self.issuer,
            "aud": self.audience,
        }

        if custom_claims:
            payload.update(custom_claims)

        signing_key = self.private_key if self.algorithm == "RS256" else self.secret_key
        if not signing_key:
            raise JWTConfigurationError("No signing key available for JWT creation.")

        return jwt.encode(payload, signing_key, algorithm=self.algorithm)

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
        tenant_id: str | None = None,
    ) -> AuthenticatedUser:
        """Decode and rigorously validate a JWT Bearer token into an AuthenticatedUser."""
        if not token or not isinstance(token, str):
            raise JWTAuthError("Token cannot be empty", code="EMPTY_TOKEN")

        clean_token = token.strip()
        if clean_token.lower().startswith("bearer "):
            clean_token = clean_token[7:].strip()

        demo_mode = get_settings().demo_mode
        if demo_mode and self.auth_provider == "mock" and clean_token in MOCK_STATIC_TOKENS:
            user = MOCK_STATIC_TOKENS[clean_token].model_copy(deep=True)
            if tenant_id and tenant_id.strip():
                user.tenant_id = tenant_id.strip()
            return user

        # Key and algorithm come from configuration only, never from the token header.
        verification_key = self.public_key if self.algorithm == "RS256" else self.secret_key
        if not verification_key:
            raise JWTConfigurationError("Verification key not configured.")

        try:
            payload = jwt.decode(
                clean_token,
                verification_key,
                algorithms=[self.algorithm],
                issuer=self.issuer,
                audience=self.audience,
                options={
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_iat": True,
                    "verify_iss": True,
                    "verify_aud": True,
                    "require": ["sub", "exp", "iat", "iss", "aud"],
                },
            )
        except jwt.ExpiredSignatureError as exc:
            logger.warning("JWT validation failed: token expired")
            raise JWTExpiredError("Token has expired.") from exc
        except jwt.InvalidSignatureError as exc:
            logger.warning("JWT validation failed: invalid signature")
            raise JWTInvalidSignatureError("Token signature verification failed.") from exc
        except jwt.InvalidAlgorithmError as exc:
            logger.warning("JWT validation failed: algorithm not allowed")
            raise JWTValidationError(
                "Token algorithm is not allowed.", code="INVALID_ALGORITHM"
            ) from exc
        except jwt.MissingRequiredClaimError as exc:
            logger.warning("JWT validation failed: missing required claim")
            raise JWTValidationError(
                "Token is missing a required claim.", code="MISSING_CLAIM"
            ) from exc
        except jwt.InvalidIssuerError as exc:
            logger.warning("JWT validation failed: invalid issuer")
            raise JWTValidationError("Invalid token issuer.", code="INVALID_ISSUER") from exc
        except jwt.InvalidAudienceError as exc:
            logger.warning("JWT validation failed: invalid audience")
            raise JWTValidationError("Invalid token audience.", code="INVALID_AUDIENCE") from exc
        except jwt.DecodeError as exc:
            logger.warning("JWT validation failed: malformed token")
            raise JWTValidationError(
                "Malformed or undecodable token.", code="MALFORMED_TOKEN"
            ) from exc
        except jwt.InvalidTokenError as exc:
            logger.warning("JWT validation failed: invalid token")
            raise JWTValidationError("Token validation failed.", code="INVALID_TOKEN") from exc

        if payload.get("is_mock") is True and not demo_mode:
            raise JWTValidationError(
                "Demo tokens are not accepted outside demo mode.", code="MOCK_TOKEN_REJECTED"
            )

        user_id = payload.get("sub")
        if not isinstance(user_id, str) or not user_id.strip():
            raise JWTValidationError("Token subject is invalid.", code="INVALID_SUBJECT")

        claimed_tenant = payload.get("tenant_id")
        if not isinstance(claimed_tenant, str) or not claimed_tenant.strip():
            raise JWTValidationError("Token is missing a tenant.", code="MISSING_TENANT")

        is_active = payload.get("is_active", True)
        if not isinstance(is_active, bool):
            raise JWTValidationError("Token is_active claim is invalid.", code="INVALID_CLAIMS")

        raw_roles = payload.get("roles")
        if raw_roles is None:
            realm_access = payload.get("realm_access")
            raw_roles = realm_access.get("roles") if isinstance(realm_access, dict) else None
        if isinstance(raw_roles, str):
            raw_roles = [raw_roles]
        if not isinstance(raw_roles, list):
            raise JWTValidationError("Token is missing roles.", code="MISSING_ROLES")

        roles: list[UserRole] = []
        for r_str in raw_roles:
            try:
                role = UserRole(str(r_str).upper())
            except ValueError:
                continue
            if role not in roles:
                roles.append(role)
        if not roles:
            raise JWTValidationError("Token carries no recognized role.", code="MISSING_ROLES")

        username = payload.get("username") or payload.get("preferred_username") or user_id
        email = payload.get("email", "")

        return AuthenticatedUser(
            user_id=user_id.strip(),
            username=str(username),
            email=str(email),
            roles=roles,
            tenant_id=claimed_tenant.strip(),
            is_active=is_active,
        )


_default_jwt_validator: JWTValidator | None = None
_default_jwt_validator_lock = threading.Lock()


def get_jwt_validator() -> JWTValidator:
    """Retrieve or initialize singleton JWTValidator."""
    global _default_jwt_validator
    if _default_jwt_validator is None:
        with _default_jwt_validator_lock:
            if _default_jwt_validator is None:
                _default_jwt_validator = JWTValidator()
    return _default_jwt_validator


def reset_jwt_validator() -> None:
    global _default_jwt_validator
    with _default_jwt_validator_lock:
        _default_jwt_validator = None
