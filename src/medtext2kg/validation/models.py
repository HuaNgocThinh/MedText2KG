"""Structured results produced by deterministic Graph IR validation."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ValidationSeverity(str, Enum):
    """Severity levels understood by downstream repair and reporting code."""

    ERROR = "error"
    WARNING = "warning"


class ValidationError(BaseModel):
    """One ontology violation with machine-readable and repair-oriented context."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    severity: ValidationSeverity = ValidationSeverity.ERROR
    entity_id: str | None = None
    entity_index: int | None = Field(default=None, ge=0)
    relation_id: str | None = None
    relation_index: int | None = Field(default=None, ge=0)
    property_name: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ValidationResult(BaseModel):
    """Aggregate result; validation always returns all errors it can determine."""

    model_config = ConfigDict(extra="forbid")

    is_valid: bool
    errors: list[ValidationError] = Field(default_factory=list)

    @property
    def valid(self) -> bool:
        """Compatibility alias for callers that prefer ``result.valid``."""
        return self.is_valid

    @classmethod
    def from_errors(cls, errors: list[ValidationError]) -> "ValidationResult":
        return cls(is_valid=not errors, errors=errors)
