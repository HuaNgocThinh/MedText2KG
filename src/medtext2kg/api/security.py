"""Authentication and RBAC bridge module maintaining backward compatibility with API v4."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import Header, HTTPException, status

from medtext2kg.auth.dependencies import (
    extract_bearer_token as extract_token,
)
from medtext2kg.auth.dependencies import (
    get_current_user as auth_get_current_user,
)
from medtext2kg.auth.dependencies import (
    require_role,
    require_roles,
    require_tenant_access,
)
from medtext2kg.auth.jwt_validator import (
    MOCK_STATIC_TOKENS as REGISTERED_PRINCIPALS,
)
from medtext2kg.auth.jwt_validator import (
    JWTAuthError,
    get_jwt_validator,
)
from medtext2kg.auth.models import (
    AuthenticatedUser,
    UserRole,
)
from medtext2kg.config import get_settings

logger = logging.getLogger(__name__)

# Default dev/anonymous user for non-critical local discovery
DEFAULT_ANONYMOUS_USER = AuthenticatedUser(
    user_id="usr-anonymous",
    username="Anonymous_User",
    roles=[UserRole.CLINICIAN, UserRole.CLINICAL_RESEARCHER],
    tenant_id="default_tenant",
)


def validate_token(token: str) -> AuthenticatedUser | None:
    """Validate token directly and return corresponding AuthenticatedUser or None."""
    if not token or not isinstance(token, str):
        return None
    token_str = token.strip()
    if token_str.lower().startswith("bearer "):
        token_str = token_str[7:].strip()

    validator = get_jwt_validator()
    try:
        return validator.decode_token(token_str)
    except JWTAuthError:
        return None


def get_current_user(
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-ID")] = None,
) -> AuthenticatedUser:
    """Authenticate incoming request and return verified AuthenticatedUser.

    Returns the registered principal or decoded JWT if a valid token is provided.
    Falls back to anonymous researcher for dev/test exploration if no credentials sent.
    Raises 401 if an unrecognized/invalid/expired token is explicitly provided.
    """
    token = extract_token(authorization, x_api_key)
    if not token:
        if not get_settings().demo_mode:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={
                    "code": "AUTHENTICATION_REQUIRED",
                    "message": "Missing Bearer JWT token or X-API-Key in request headers.",
                },
            )
        user = DEFAULT_ANONYMOUS_USER.model_copy()
        if x_tenant_id and x_tenant_id.strip():
            user.tenant_id = x_tenant_id.strip()
        return user
    return auth_get_current_user(authorization, x_api_key, x_tenant_id)


def require_authenticated_user(
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-ID")] = None,
) -> AuthenticatedUser:
    """Enforce strict authentication: raises 401 if credentials are completely absent or invalid."""
    token = extract_token(authorization, x_api_key)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "code": "AUTHENTICATION_REQUIRED",
                "message": "Missing Bearer JWT token or X-API-Key in request headers.",
            },
        )
    return auth_get_current_user(authorization, x_api_key, x_tenant_id)


__all__ = [
    "DEFAULT_ANONYMOUS_USER",
    "REGISTERED_PRINCIPALS",
    "AuthenticatedUser",
    "UserRole",
    "extract_token",
    "get_current_user",
    "get_jwt_validator",
    "require_authenticated_user",
    "require_role",
    "require_roles",
    "require_tenant_access",
    "validate_token",
]
