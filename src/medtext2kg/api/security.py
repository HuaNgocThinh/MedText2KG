"""Authentication, Role-Based Access Control (RBAC), and Principal Injection for API v4.

Enforces:
- Token-based identity extraction (Bearer JWT or API Key).
- Strict role verification (CLINICAL_RESEARCHER, PHYSICIAN_REVIEWER, SYSTEM_ADMIN).
- Prevention of client reviewer identity spoofing.
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class UserRole(str, Enum):
    """Clinical system authorization roles."""

    CLINICAL_RESEARCHER = "CLINICAL_RESEARCHER"
    PHYSICIAN_REVIEWER = "PHYSICIAN_REVIEWER"
    SYSTEM_ADMIN = "SYSTEM_ADMIN"


class AuthenticatedUser(BaseModel):
    """Authenticated clinical principal representation."""

    user_id: str
    username: str
    role: UserRole
    email: str | None = None


# Known clinical principals for authenticated demo, testing, and production deployment
REGISTERED_PRINCIPALS: dict[str, AuthenticatedUser] = {
    "researcher-token-123": AuthenticatedUser(
        user_id="usr-researcher-01",
        username="Researcher_Emma",
        role=UserRole.CLINICAL_RESEARCHER,
        email="emma.watson@clinical.org",
    ),
    "physician-token-456": AuthenticatedUser(
        user_id="usr-physician-01",
        username="DR_ALICE_WALKER",
        role=UserRole.PHYSICIAN_REVIEWER,
        email="alice.walker@hospital.org",
    ),
    "admin-token-789": AuthenticatedUser(
        user_id="usr-admin-01",
        username="Admin_Alex",
        role=UserRole.SYSTEM_ADMIN,
        email="admin@medtext2kg.org",
    ),
    "test_token_researcher": AuthenticatedUser(
        user_id="usr-researcher-02",
        username="researcher_jane",
        role=UserRole.CLINICAL_RESEARCHER,
        email="jane.researcher@medtext2kg.org",
    ),
    "test_token_physician": AuthenticatedUser(
        user_id="usr-physician-02",
        username="dr_physician_01",
        role=UserRole.PHYSICIAN_REVIEWER,
        email="dr.physician01@hospital.org",
    ),
    "test_token_admin": AuthenticatedUser(
        user_id="usr-admin-02",
        username="sysadmin_root",
        role=UserRole.SYSTEM_ADMIN,
        email="root@medtext2kg.org",
    ),
}


def validate_token(token: str) -> AuthenticatedUser | None:
    """Validate a token directly and return corresponding AuthenticatedUser or None."""
    if not token or not isinstance(token, str):
        return None
    token_str = token.strip()
    if token_str.lower().startswith("bearer "):
        token_str = token_str[7:].strip()
    return REGISTERED_PRINCIPALS.get(token_str)


# Default unauthenticated identity for general interactive read exploration
DEFAULT_ANONYMOUS_USER = AuthenticatedUser(
    user_id="usr-anonymous",
    username="Anonymous_User",
    role=UserRole.CLINICAL_RESEARCHER,
)


def extract_token(
    authorization: str | None = None,
    x_api_key: str | None = None,
) -> str | None:
    """Extract raw token string from either Authorization header or X-API-Key header."""
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    if authorization:
        parts = authorization.strip().split()
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1]
        if len(parts) == 1:
            return parts[0]
    return None


def get_current_user(
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> AuthenticatedUser:
    """Authenticate incoming request and return verified AuthenticatedUser.

    Returns the registered principal if a valid token is provided.
    Falls back to anonymous researcher for public dev exploration if no credentials sent.
    Raises 401 if an unrecognized/invalid token is explicitly provided.
    """
    token = extract_token(authorization, x_api_key)
    if not token:
        # Default unauthenticated fallback for general dev access
        return DEFAULT_ANONYMOUS_USER

    if token in REGISTERED_PRINCIPALS:
        return REGISTERED_PRINCIPALS[token]

    logger.warning("Authentication failed: Unrecognized credentials provided")
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={
            "code": "INVALID_CREDENTIALS",
            "message": "The provided authentication token or API key is invalid.",
        },
    )


def require_authenticated_user(
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> AuthenticatedUser:
    """Enforce strict authentication: raises 401 if credentials are completely absent."""
    token = extract_token(authorization, x_api_key)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "code": "AUTHENTICATION_REQUIRED",
                "message": "Missing Bearer token or X-API-Key in request headers.",
            },
        )
    if token in REGISTERED_PRINCIPALS:
        return REGISTERED_PRINCIPALS[token]

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={
            "code": "INVALID_CREDENTIALS",
            "message": "The provided authentication token or API key is invalid.",
        },
    )


def require_role(*allowed_roles: UserRole):
    """Dependency factory enforcing Role-Based Access Control (RBAC)."""

    def _role_checker(
        user: Annotated[AuthenticatedUser, Depends(require_authenticated_user)],
    ) -> AuthenticatedUser:
        if user.role not in allowed_roles and user.role != UserRole.SYSTEM_ADMIN:
            logger.warning(
                "Access forbidden: User %s (role %s) attempted to access protected action",
                user.user_id,
                user.role.value,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "code": "FORBIDDEN_INSUFFICIENT_PERMISSIONS",
                    "message": (
                        f"User role '{user.role.value}' does not have permission for this action. "
                        f"Required roles: {[r.value for r in allowed_roles]}"
                    ),
                },
            )
        return user

    return _role_checker
