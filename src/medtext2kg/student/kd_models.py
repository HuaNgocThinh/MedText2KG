"""Typed dataset, manifest, statistics, and analysis contracts for R2-07 KD."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from medtext2kg.student.models import (
    SourceDatasetReference,
    StudentModel,
    StudentSFTRecord,
    TokenLengthSummary,
)


class StudentKDStatistics(StudentModel):
    source_train_count: int = Field(ge=0)
    selected_train_count: int = Field(ge=0)
    unselected_train_count: int = Field(ge=0)
    accepted_record_count: int = Field(ge=0)
    joined_record_count: int = Field(ge=0)
    unmatched_train_count: int = Field(ge=0)
    unknown_accepted_count: Literal[0] = 0
    output_record_count: int = Field(ge=0)
    retrieval_failure_count: Literal[0] = 0
    formatting_failure_count: Literal[0] = 0
    target_parse_failure_count: Literal[0] = 0

    @model_validator(mode="after")
    def validate_totals(self) -> Self:
        if self.selected_train_count + self.unselected_train_count != self.source_train_count:
            raise ValueError("selected and unselected train counts must equal source_train_count")
        if self.joined_record_count + self.unmatched_train_count != self.selected_train_count:
            raise ValueError("joined and unmatched counts must equal selected_train_count")
        if self.output_record_count != self.joined_record_count:
            raise ValueError("output_record_count must equal joined_record_count")
        return self


class OntologyIndexReference(StudentModel):
    path: str = Field(min_length=1)
    metadata_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    entities_index_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    entities_document_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    relations_index_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    relations_document_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    embedding_model: str = Field(min_length=1)
    embedding_dimension: int = Field(gt=0)


class StudentKDTargetSanitization(StudentModel):
    document_id: Literal["null"] = "null"
    entities: Literal["unchanged"] = "unchanged"
    relations: Literal["unchanged"] = "unchanged"
    metadata: Literal["unchanged"] = "unchanged"


class StudentKDDatasetManifest(StudentModel):
    dataset_version: Literal["student_kd_v1"] = "student_kd_v1"
    prompt_version: Literal["student_kd_v1"] = "student_kd_v1"
    formatter_version: Literal["student_kd_formatter_v1"] = "student_kd_formatter_v1"
    source_split: Literal["train"] = "train"
    source_train: SourceDatasetReference
    accepted_teacher_source: SourceDatasetReference
    frozen_distillation_manifest: SourceDatasetReference
    retrieval_config: SourceDatasetReference
    retrieval_index: OntologyIndexReference
    planned_model_name: str = Field(min_length=1)
    seed: int
    limit: int | None = Field(default=None, gt=0)
    statistics: StudentKDStatistics
    output_path: str = Field(min_length=1)
    output_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime
    target_sanitization: StudentKDTargetSanitization = Field(
        default_factory=StudentKDTargetSanitization
    )

    @field_validator("created_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value


@dataclass(frozen=True)
class StudentKDDatasetPreparation:
    records: tuple[StudentSFTRecord, ...]
    statistics: StudentKDStatistics
    manifest: StudentKDDatasetManifest


class StudentKDTokenLengthAnalysis(StudentModel):
    sample_count: int = Field(gt=0)
    model_name: str = Field(min_length=1)
    prompt_version: Literal["student_kd_v1"] = "student_kd_v1"
    system: TokenLengthSummary
    user: TokenLengthSummary
    generation_prompt: TokenLengthSummary
    assistant_target: TokenLengthSummary
    full_sequence: TokenLengthSummary
