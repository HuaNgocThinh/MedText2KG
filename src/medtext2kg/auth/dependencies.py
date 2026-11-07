"""FastAPI authentication and RBAC dependencies for MedText2KG Enterprise (R5-01)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from medtext2kg.auth.jwt_validator import (
    JWTAuthError,
    JWTExpiredError,
    JWTInvalidSignatureError,
    get_jwt_validator,
)
from medtext2kg.auth.models import AuthenticatedUser, UserRole

logger = logging.getLogger(__name__)


def extract_bearer_token(
    authorization: str | None = None,
    x_api_key: str | None = None,
) -> str | None:
    """Extract raw token string from Authorization header or X-API-Key header."""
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
    """Authenticate incoming request using Bearer JWT or API Key.

    Raises:
        HTTPException 401 if token is missing, expired, tampered, or invalid.
    """
    token = extract_bearer_token(authorization, x_api_key)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "code": "AUTHENTICATION_REQUIRED",
                "message": "Missing Bearer JWT token or X-API-Key in request headers.",
            },
        )

    validator = get_jwt_validator()
    try:
        user = validator.decode_token(token)
    except JWTExpiredError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "code": "TOKEN_EXPIRED",
                "message": str(exc),
            },
        ) from exc
    except (JWTInvalidSignatureError, JWTAuthError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "code": "INVALID_CREDENTIALS",
                "message": str(exc),
            },
        ) from exc

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "ACCOUNT_DISABLED",
                "message": "User account is inactive or disabled.",
            },
        )

    return user


def require_roles(roles: Sequence[UserRole] | list[UserRole]):
    """Dependency factory enforcing principal has at least one of specified roles."""
    target_roles = list(roles)

    def _role_checker(
        user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    ) -> AuthenticatedUser:
        if not user.has_role(*target_roles):
            logger.warning(
                "Access forbidden: User %s (roles %s) attempted to access resource requiring %s",
                user.user_id,
                [r.value for r in user.roles],
                [r.value for r in target_roles],
            )
            role_strs = [r.value for r in user.roles]
            req_strs = [r.value for r in target_roles]
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "code": "FORBIDDEN_INSUFFICIENT_PERMISSIONS",
                    "message": (
                        f"User role(s) {role_strs} do not have permission. "
                        f"Required roles: {req_strs}"
                    ),
                },
            )
        return user

    return _role_checker


def require_role(*roles: UserRole):
    """Convenience alias for require_roles accepting varargs."""
    return require_roles(list(roles))


def require_tenant_access(target_tenant_id: str, user: AuthenticatedUser) -> None:
    """Validate that the authenticated user has access to target_tenant_id."""
    if not user.has_tenant_access(target_tenant_id):
        logger.warning(
            "Cross-tenant access blocked: User %s (tenant %s) attempted access to tenant %s",
            user.user_id,
            user.tenant_id,
            target_tenant_id,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "TENANT_ACCESS_DENIED",
                "message": (
                    f"User from tenant '{user.tenant_id}' cannot access "
                    f"resources belonging to tenant '{target_tenant_id}'."
                ),
            },
        )

