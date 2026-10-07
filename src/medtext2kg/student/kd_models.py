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
    tokenizer: "StudentKDTokenizerIdentity"
    system: TokenLengthSummary
    user: TokenLengthSummary
    generation_marker: TokenLengthSummary
    prompt: TokenLengthSummary
    assistant_target: TokenLengthSummary
    full_sequence: TokenLengthSummary
    longest_sequences: list["StudentKDLongestSequence"] = Field(max_length=10)


class StudentKDTokenizerIdentity(StudentModel):
    requested_model_name: str = Field(min_length=1)
    resolved_name_or_path: str = Field(min_length=1)
    tokenizer_class: str = Field(min_length=1)
    tokenizer_revision: str | None = None
    vocabulary_size: int | None = Field(default=None, gt=0)
    chat_template_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    enable_thinking: Literal[False] = False
    prompt_add_generation_prompt: Literal[True] = True
    full_sequence_add_generation_prompt: Literal[False] = False


class StudentKDLongestSequence(StudentModel):
    rank: int = Field(ge=1, le=10)
    sample_id: str = Field(min_length=1)
    prompt_token_count: int = Field(ge=0)
    target_token_count: int = Field(gt=0)
    total_token_count: int = Field(gt=0)
    medical_text_char_count: int = Field(gt=0)
    ontology_context_char_count: int = Field(gt=0)
    target_json_char_count: int = Field(gt=0)
    dominant_content_component: Literal["medical_text", "ontology_context", "assistant_target"]

    @model_validator(mode="after")
    def validate_token_total(self) -> Self:
        if self.prompt_token_count + self.target_token_count != self.total_token_count:
            raise ValueError("prompt and target token counts must equal total_token_count")
        return self


class StudentKDCandidateCountSummary(StudentModel):
    minimum: int = Field(ge=0)
    mean: float = Field(ge=0)
    maximum: int = Field(ge=0)


class StudentKDLeakageAudit(StudentModel):
    compared_hidden_value_count: int = Field(ge=0)
    text_supported_overlap_count: int = Field(ge=0)
    schema_or_instruction_coincidence_count: int = Field(ge=0)
    unexpected_leak_count: int = Field(ge=0)
    assistant_target_copied_to_user_count: int = Field(ge=0)


class StudentKDIntegrityAudit(StudentModel):
    source_train_count: int = Field(ge=0)
    accepted_teacher_count: int = Field(ge=0)
    output_record_count: int = Field(ge=0)
    unique_sample_id_count: int = Field(ge=0)
    duplicate_sample_id_count: int = Field(ge=0)
    unmatched_source_count: int = Field(ge=0)
    unmatched_accepted_count: int = Field(ge=0)
    prompt_version_valid_count: int = Field(ge=0)
    message_order_valid_count: int = Field(ge=0)
    input_contract_match_count: int = Field(ge=0)
    graph_ir_parse_count: int = Field(ge=0)
    document_id_null_count: int = Field(ge=0)
    ontology_valid_count: int = Field(ge=0)
    accepted_teacher_target_match_count: int = Field(ge=0)
    empty_medical_text_count: int = Field(ge=0)
    empty_ontology_context_count: int = Field(ge=0)
    source_order_matches: bool
    entity_candidates: StudentKDCandidateCountSummary
    relation_candidates: StudentKDCandidateCountSummary
    leakage: StudentKDLeakageAudit
