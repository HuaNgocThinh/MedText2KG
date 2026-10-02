"""Typed records and statistics for Teacher distillation generation."""

from datetime import datetime
from enum import Enum
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from medtext2kg.retrieval.models import OntologyContext
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.validation.models import ValidationResult


class DistillationModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DistillationStatus(str, Enum):
    """Outcome of retrieval, Teacher generation, parsing, and validation."""

    VALID = "valid"
    ONTOLOGY_INVALID = "ontology_invalid"
    PARSE_ERROR = "parse_error"
    PROVIDER_ERROR = "provider_error"
    RETRIEVAL_ERROR = "retrieval_error"


class DistillationError(DistillationModel):
    """Sanitized failure details retained for later analysis."""

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    details: dict[str, Any] = Field(default_factory=dict)


class TeacherGenerationMetadata(DistillationModel):
    """Non-secret metadata needed to reproduce or audit one generation."""

    teacher_provider: str = Field(min_length=1)
    teacher_model: str | None = None
    prompt_version: str = Field(min_length=1)
    ontology_version: str = Field(min_length=1)
    retrieval_embedding_model: str = Field(min_length=1)
    generation_timestamp: datetime
    attempt_count: int = Field(ge=0)
    latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)

    @field_validator("generation_timestamp")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("generation_timestamp must be timezone-aware")
        return value


class DistillationRecord(DistillationModel):
    """One durable Teacher result, including failures and research-only gold data."""

    sample_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    text: str = Field(min_length=1)
    ontology_context: OntologyContext | None
    gold_graph: GraphIR | None = None
    teacher_output: GraphIR | None = None
    validation: ValidationResult | None = None
    status: DistillationStatus
    raw_teacher_response: str | None = None
    teacher_metadata: TeacherGenerationMetadata
    error: DistillationError | None = None

    @model_validator(mode="after")
    def validate_status_payload(self) -> Self:
        if self.status is DistillationStatus.RETRIEVAL_ERROR:
            if self.ontology_context is not None:
                raise ValueError("retrieval_error records must not contain ontology_context")
        elif self.ontology_context is None:
            raise ValueError("ontology_context is required after successful retrieval")

        if self.status is DistillationStatus.VALID:
            if self.teacher_output is None or self.validation is None:
                raise ValueError("valid records require teacher_output and validation")
            if not self.validation.is_valid:
                raise ValueError("valid records require successful ontology validation")
            if self.error is not None:
                raise ValueError("valid records must not contain an error")
        elif self.status is DistillationStatus.ONTOLOGY_INVALID:
            if self.teacher_output is None or self.validation is None:
                raise ValueError("ontology_invalid records require teacher_output and validation")
            if self.validation.is_valid:
                raise ValueError("ontology_invalid records require failed ontology validation")
        elif self.teacher_output is not None or self.validation is not None:
            raise ValueError(f"{self.status.value} records cannot contain parsed graph validation")

        if self.status is DistillationStatus.PARSE_ERROR and self.raw_teacher_response is None:
            raise ValueError("parse_error records require raw_teacher_response")
        if self.status is not DistillationStatus.VALID and self.error is None:
            raise ValueError(f"{self.status.value} records require error details")
        return self


class GenerationStatistics(DistillationModel):
    """Aggregate status and provider usage for the selected input prefix."""

    total_input_samples: int = Field(ge=0)
    processed_samples: int = Field(ge=0)
    valid_count: int = Field(ge=0)
    ontology_invalid_count: int = Field(ge=0)
    parse_error_count: int = Field(ge=0)
    provider_error_count: int = Field(ge=0)
    retrieval_error_count: int = Field(default=0, ge=0)
    valid_rate: float = Field(ge=0, le=1, allow_inf_nan=False)
    prompt_version: str = Field(min_length=1)
    teacher_provider: str = Field(min_length=1)
    teacher_model: str | None = None
    average_latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    total_input_tokens: int | None = Field(default=None, ge=0)
    total_output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    provider_attempt_count: int = Field(default=0, ge=0)
    retry_attempt_count: int = Field(default=0, ge=0)
    http_status_counts: dict[int, int] = Field(default_factory=dict)
    stopped_early: bool = False
    stop_reason: str | None = None
    consecutive_429_failures: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_counts(self) -> Self:
        status_total = (
            self.valid_count
            + self.ontology_invalid_count
            + self.parse_error_count
            + self.provider_error_count
            + self.retrieval_error_count
        )
        if status_total != self.processed_samples:
            raise ValueError("status counts must equal processed_samples")
        if self.processed_samples > self.total_input_samples:
            raise ValueError("processed_samples cannot exceed total_input_samples")
        expected_rate = self.valid_count / self.processed_samples if self.processed_samples else 0
        if abs(self.valid_rate - expected_rate) > 1e-12:
            raise ValueError("valid_rate does not match valid_count / processed_samples")
        if self.retry_attempt_count > self.provider_attempt_count:
            raise ValueError("retry_attempt_count cannot exceed provider_attempt_count")
        if any(status < 100 or status > 599 for status in self.http_status_counts):
            raise ValueError("http_status_counts keys must be valid HTTP status codes")
        if any(count <= 0 for count in self.http_status_counts.values()):
            raise ValueError("http_status_counts values must be positive")
        if sum(self.http_status_counts.values()) > self.provider_attempt_count:
            raise ValueError("HTTP status counts cannot exceed provider_attempt_count")
        if self.stopped_early and not self.stop_reason:
            raise ValueError("stopped_early statistics require stop_reason")
        if not self.stopped_early and self.stop_reason is not None:
            raise ValueError("stop_reason requires stopped_early=true")
        return self
