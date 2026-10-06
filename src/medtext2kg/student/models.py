"""Typed contracts for R2-06 Student artifacts."""

from datetime import datetime
from enum import Enum
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from medtext2kg.schemas.graph import GraphIR
from medtext2kg.validation.models import ValidationResult


class StudentModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StudentMessage(StudentModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class StudentSFTRecord(StudentModel):
    """Minimal trace metadata plus the exact rendered SFT conversation."""

    sample_id: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    messages: list[StudentMessage] = Field(min_length=3, max_length=3)

    @model_validator(mode="after")
    def require_conversation_order(self) -> Self:
        if [message.role for message in self.messages] != ["system", "user", "assistant"]:
            raise ValueError("messages must contain system, user, assistant in that order")
        return self


class SourceDatasetReference(StudentModel):
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class TargetSanitizationPolicy(StudentModel):
    document_id: Literal["null"] = "null"
    metadata: Literal["empty_object"] = "empty_object"
    entities: Literal["unchanged"] = "unchanged"
    relations: Literal["unchanged"] = "unchanged"


class StudentDatasetManifest(StudentModel):
    dataset_count: int = Field(gt=0)
    input_accepted_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    derived_dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt_version: str = Field(min_length=1)
    source_train: SourceDatasetReference
    frozen_manifest: SourceDatasetReference
    validation_dataset: SourceDatasetReference
    test_dataset: SourceDatasetReference
    created_at: datetime
    target_sanitization: TargetSanitizationPolicy

    @field_validator("created_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value


class DatasetAuditResult(StudentModel):
    dataset_count: int = Field(ge=0)
    train_id_count: int = Field(ge=0)
    validation_overlap_count: int = Field(ge=0)
    test_overlap_count: int = Field(ge=0)
    document_id_null_count: int = Field(ge=0)
    metadata_empty_count: int = Field(ge=0)
    graph_ir_parse_count: int = Field(ge=0)
    ontology_valid_count: int = Field(ge=0)


class StudentPredictionStatus(str, Enum):
    VALID = "valid"
    ONTOLOGY_INVALID = "ontology_invalid"
    PARSE_ERROR = "parse_error"
    GENERATION_ERROR = "generation_error"


class StudentPrediction(StudentModel):
    sample_id: str = Field(min_length=1)
    status: StudentPredictionStatus
    raw_response: str | None = None
    graph: GraphIR | None = None
    validation: ValidationResult | None = None
    latency_ms: float = Field(ge=0, allow_inf_nan=False)
    input_token_count: int | None = Field(default=None, ge=0)
    output_token_count: int | None = Field(default=None, ge=0)
    error: str | None = None

    @model_validator(mode="after")
    def validate_status_payload(self) -> Self:
        if self.status is StudentPredictionStatus.VALID:
            if self.graph is None or self.validation is None or not self.validation.is_valid:
                raise ValueError("valid predictions require ontology-valid GraphIR")
        elif self.status is StudentPredictionStatus.ONTOLOGY_INVALID:
            if self.graph is None or self.validation is None or self.validation.is_valid:
                raise ValueError("ontology_invalid predictions require failed validation")
        elif self.graph is not None or self.validation is not None:
            raise ValueError("failed parsing or generation cannot contain GraphIR validation")
        if self.status is not StudentPredictionStatus.VALID and not self.error:
            raise ValueError("non-valid predictions require an error")
        return self


class StudentEvaluationMetrics(StudentModel):
    total_samples: int = Field(ge=0)
    generation_success_count: int = Field(ge=0)
    generation_success_rate: float = Field(ge=0, le=1)
    parse_success_count: int = Field(ge=0)
    parse_success_rate: float = Field(ge=0, le=1)
    ontology_valid_count: int = Field(ge=0)
    ontology_valid_rate: float = Field(ge=0, le=1)
    entity_exact_match_count: int = Field(ge=0)
    entity_exact_match_rate: float = Field(ge=0, le=1)
    relation_exact_match_count: int = Field(ge=0)
    relation_exact_match_rate: float = Field(ge=0, le=1)
    semantic_exact_match_count: int = Field(ge=0)
    semantic_exact_match_rate: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_rates(self) -> Self:
        total = self.total_samples
        for count_name, rate_name in (
            ("generation_success_count", "generation_success_rate"),
            ("parse_success_count", "parse_success_rate"),
            ("ontology_valid_count", "ontology_valid_rate"),
            ("entity_exact_match_count", "entity_exact_match_rate"),
            ("relation_exact_match_count", "relation_exact_match_rate"),
            ("semantic_exact_match_count", "semantic_exact_match_rate"),
        ):
            count = getattr(self, count_name)
            if count > total:
                raise ValueError(f"{count_name} cannot exceed total_samples")
            expected = count / total if total else 0
            if abs(getattr(self, rate_name) - expected) > 1e-12:
                raise ValueError(f"{rate_name} does not match {count_name} / total_samples")
        return self


class StudentExperimentManifest(StudentModel):
    experiment_id: str = Field(min_length=1)
    git_commit: str | None = None
    model_name: str = Field(min_length=1)
    model_revision: str | None = None
    tokenizer_revision: str | None = None
    adapter_path: str | None = None
    prompt_version: str = Field(min_length=1)
    dataset_split: Literal["validation"]
    sample_count: int = Field(ge=0)
    generation_settings: dict[str, Any]
    seed: int
    hardware: dict[str, Any]
    versions: dict[str, Any]
    dataset_hashes: dict[str, str]
    created_at: datetime
    requested_model_revision: str | None = None
    prediction_output_path: str | None = None
    total_input_samples: int | None = Field(default=None, ge=0)
    completed_count: int | None = Field(default=None, ge=0)
    remaining_count: int | None = Field(default=None, ge=0)
    resumed: bool = False
    skipped_existing_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_progress(self) -> Self:
        progress = (
            self.total_input_samples,
            self.completed_count,
            self.remaining_count,
        )
        if any(value is not None for value in progress):
            if any(value is None for value in progress):
                raise ValueError("all Student inference progress counts must be provided together")
            total, completed, remaining = progress
            if completed + remaining != total:
                raise ValueError("completed_count + remaining_count must equal total_input_samples")
            if self.sample_count != total:
                raise ValueError("sample_count must equal total_input_samples")
            if self.skipped_existing_count > completed:
                raise ValueError("skipped_existing_count cannot exceed completed_count")
        return self


class StudentTrainingManifest(StudentModel):
    experiment_id: str = Field(min_length=1)
    git_commit: str | None = None
    model_name: str = Field(min_length=1)
    model_revision: str | None = None
    tokenizer_revision: str | None = None
    prompt_version: str = Field(min_length=1)
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sample_count: int = Field(gt=0)
    sample_ids: list[str] = Field(min_length=1)
    seed: int
    max_seq_length: int = Field(gt=0)
    dtype: str = Field(min_length=1)
    quantization: dict[str, Any]
    lora: dict[str, Any]
    lora_module_matches: dict[str, int]
    hardware: dict[str, Any]
    versions: dict[str, Any]
    adapter_path: str = Field(min_length=1)
    created_at: datetime
    resumed: bool = False
    resumed_from_checkpoint: str | None = None
    resumed_from_global_step: int | None = Field(default=None, ge=0)
    checkpoint_save_steps: int | None = Field(default=None, gt=0)
    checkpoint_save_total_limit: int | None = Field(default=None, ge=2)

    @model_validator(mode="after")
    def validate_sample_ids(self) -> Self:
        if len(self.sample_ids) != self.sample_count:
            raise ValueError("sample_ids length must equal sample_count")
        if len(self.sample_ids) != len(set(self.sample_ids)):
            raise ValueError("training sample_ids must be unique")
        resume_values = (self.resumed_from_checkpoint, self.resumed_from_global_step)
        if self.resumed and any(value is None for value in resume_values):
            raise ValueError("resumed training requires checkpoint path and global step")
        if not self.resumed and any(value is not None for value in resume_values):
            raise ValueError("fresh training cannot record a resume checkpoint")
        return self


class TokenLengthSummary(StudentModel):
    minimum: int = Field(ge=0)
    mean: float = Field(ge=0)
    median: float = Field(ge=0)
    p90: float = Field(ge=0)
    p95: float = Field(ge=0)
    p99: float = Field(ge=0)
    maximum: int = Field(ge=0)
    exceeding: dict[int, int]
    exceeding_percent: dict[int, float]


class TokenLengthAnalysis(StudentModel):
    sample_count: int = Field(ge=0)
    model_name: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    full_sequence: TokenLengthSummary
    prompt: TokenLengthSummary
    assistant_target: TokenLengthSummary
