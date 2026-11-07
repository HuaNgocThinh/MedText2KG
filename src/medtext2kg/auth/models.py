"""Pydantic models and role definitions for Enterprise Authentication & RBAC (R5-01)."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class UserRole(str, Enum):
    """Fine-grained RBAC roles for MedText2KG Enterprise Edition."""

    CLINICIAN = "CLINICIAN"
    REVIEWER = "REVIEWER"
    AUDITOR = "AUDITOR"
    SYSTEM_ADMIN = "SYSTEM_ADMIN"

    # Backward compatibility aliases for Release 4
    CLINICAL_RESEARCHER = "CLINICAL_RESEARCHER"
    PHYSICIAN_REVIEWER = "PHYSICIAN_REVIEWER"


class AuthenticatedUser(BaseModel):
    """Authenticated enterprise principal representation."""

    model_config = ConfigDict(populate_by_name=True)

    user_id: str = Field(..., description="Unique principal identifier")
    username: str = Field(..., description="Username or display handle")
    email: str = Field(default="", description="Contact email address")
    roles: list[UserRole] = Field(default_factory=list, description="Assigned RBAC roles")
    tenant_id: str = Field(
        default="default_tenant",
        description="Associated healthcare organization/tenant ID",
    )
    is_active: bool = Field(default=True, description="Account active status")

    def __init__(self, **data: Any) -> None:
        # Support singular 'role' parameter for backward compatibility
        if "role" in data and "roles" not in data:
            r = data.pop("role")
            if isinstance(r, UserRole):
                data["roles"] = [r]
            elif isinstance(r, str):
                try:
                    data["roles"] = [UserRole(r)]
                except ValueError:
                    data["roles"] = [UserRole.CLINICIAN]
        elif "roles" in data and isinstance(data["roles"], list):
            parsed_roles: list[UserRole] = []
            for r in data["roles"]:
                if isinstance(r, UserRole):
                    parsed_roles.append(r)
                elif isinstance(r, str):
                    try:
                        parsed_roles.append(UserRole(r))
                    except ValueError:
                        pass
            data["roles"] = parsed_roles or [UserRole.CLINICIAN]
        super().__init__(**data)

    @property
    def role(self) -> UserRole:
        """Primary role of the user (for backward compatibility)."""
        if self.roles:
            return self.roles[0]
        return UserRole.CLINICIAN

    def has_role(self, *target_roles: UserRole) -> bool:
        """Check if user has target roles, accounting for hierarchy and compatibility."""
        if not self.is_active:
            return False

        # SYSTEM_ADMIN has superuser access to all capabilities
        if UserRole.SYSTEM_ADMIN in self.roles:
            return True

        for target in target_roles:
            if target in self.roles:
                return True
            # Compatibility aliases
            if target == UserRole.CLINICIAN and UserRole.CLINICAL_RESEARCHER in self.roles:
                return True
            if target == UserRole.CLINICAL_RESEARCHER and UserRole.CLINICIAN in self.roles:
                return True
            if target == UserRole.REVIEWER and UserRole.PHYSICIAN_REVIEWER in self.roles:
                return True
            if target == UserRole.PHYSICIAN_REVIEWER and UserRole.REVIEWER in self.roles:
                return True
            # Hierarchy: REVIEWER possesses all capabilities of CLINICIAN
            if target in (UserRole.CLINICIAN, UserRole.CLINICAL_RESEARCHER) and (
                UserRole.REVIEWER in self.roles or UserRole.PHYSICIAN_REVIEWER in self.roles
            ):
                return True
        return False

    def has_tenant_access(self, target_tenant_id: str) -> bool:
        """Check if user can access resources in target_tenant_id."""
        if not self.is_active:
            return False
        if UserRole.SYSTEM_ADMIN in self.roles:
            return True
        return self.tenant_id == target_tenant_id
