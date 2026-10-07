"""Typed dataset, manifest, statistics, and analysis contracts for R2-07 KD."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Self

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


class StudentKDMaskingSampleAudit(StudentModel):
    """Privacy-safe target-mask measurements for one training example."""

    sample_id: str = Field(min_length=1)
    sequence_length: int = Field(gt=0)
    prompt_token_count: int = Field(gt=0)
    masked_token_count: int = Field(gt=0)
    supervised_token_count: int = Field(gt=0)
    supervised_fraction: float = Field(gt=0, le=1, allow_inf_nan=False)
    first_supervised_index: int = Field(ge=0)
    last_supervised_index: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_mask_partition(self) -> Self:
        if self.masked_token_count + self.supervised_token_count != self.sequence_length:
            raise ValueError("masked and supervised counts must equal sequence_length")
        if self.prompt_token_count != self.first_supervised_index:
            raise ValueError("first supervised token must immediately follow the prompt")
        if self.last_supervised_index != self.sequence_length - 1:
            raise ValueError("target-only supervision must cover the complete assistant suffix")
        expected_fraction = self.supervised_token_count / self.sequence_length
        if abs(self.supervised_fraction - expected_fraction) > 1e-12:
            raise ValueError("supervised_fraction does not match supervised token count")
        return self


class StudentKDNumericSummary(StudentModel):
    minimum: float = Field(ge=0, allow_inf_nan=False)
    mean: float = Field(ge=0, allow_inf_nan=False)
    maximum: float = Field(ge=0, allow_inf_nan=False)


class StudentKDPreprocessingAudit(StudentModel):
    """Full-dataset proof of target-only masking, without training content."""

    schema_version: Literal[1] = 1
    dataset_version: Literal["student_kd_v1"] = "student_kd_v1"
    prompt_version: Literal["student_kd_v1"] = "student_kd_v1"
    masking_policy: Literal["assistant_target_only_v1"] = "assistant_target_only_v1"
    target_only_supervision: Literal[True] = True
    assistant_structural_token_policy: Literal["supervise_assistant_suffix"] = (
        "supervise_assistant_suffix"
    )
    enable_thinking: Literal[False] = False
    tokenizer: StudentKDTokenizerIdentity
    sample_count: int = Field(gt=0)
    max_seq_length: Literal[1152] = 1152
    maximum_sequence_length: int = Field(gt=0, le=1152)
    truncation_count: Literal[0] = 0
    zero_supervision_count: Literal[0] = 0
    malformed_label_count: Literal[0] = 0
    supervised_tokens: StudentKDNumericSummary
    supervised_fraction: StudentKDNumericSummary
    smoke_samples: list[StudentKDMaskingSampleAudit] = Field(max_length=10)


class StudentKDParameterAudit(StudentModel):
    trainable_parameter_count: int = Field(gt=0)
    total_parameter_count: int = Field(gt=0)
    trainable_percentage: float = Field(gt=0, le=100, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_parameter_counts(self) -> Self:
        if self.trainable_parameter_count > self.total_parameter_count:
            raise ValueError("trainable parameter count cannot exceed total parameter count")
        expected = self.trainable_parameter_count / self.total_parameter_count * 100
        if abs(self.trainable_percentage - expected) > 1e-9:
            raise ValueError("trainable_percentage does not match parameter counts")
        return self


class StudentKDTrainingRunManifest(StudentModel):
    """Immutable R2-07 identity written before the first optimizer step."""

    schema_version: Literal[1] = 1
    phase: Literal["r2_07_03"] = "r2_07_03"
    experiment_id: str = Field(min_length=1)
    dataset_version: Literal["student_kd_v1"] = "student_kd_v1"
    source_split: Literal["train"] = "train"
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt_version: Literal["student_kd_v1"] = "student_kd_v1"
    masking_policy: Literal["assistant_target_only_v1"] = "assistant_target_only_v1"
    target_only_supervision: Literal[True] = True
    assistant_structural_token_policy: Literal["supervise_assistant_suffix"] = (
        "supervise_assistant_suffix"
    )
    enable_thinking: Literal[False] = False
    model_name: str = Field(min_length=1)
    requested_model_revision: str | None = None
    resolved_model_revision: str | None = None
    tokenizer: StudentKDTokenizerIdentity
    seed: int
    sample_count: int = Field(gt=0)
    max_train_samples: int | None = Field(default=None, gt=0)
    selected_sample_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    max_seq_length: Literal[1152] = 1152
    training: dict[str, Any]
    lora: dict[str, Any]
    quantization: dict[str, Any]
    optimizer: str = Field(min_length=1)
    resolved_runtime_dtype: str = Field(min_length=1)
    lora_module_matches: dict[str, int]
    parameters: StudentKDParameterAudit
    checkpoint_policy: dict[str, Any]
    expected_optimizer_steps: int = Field(gt=0)
    output_directory: str = Field(min_length=1)
    preprocessing: StudentKDPreprocessingAudit
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def require_run_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value


class StudentKDTrainingStatistics(StudentModel):
    train_runtime: float = Field(ge=0, allow_inf_nan=False)
    train_loss: float = Field(allow_inf_nan=False)
    epoch: float = Field(ge=0, allow_inf_nan=False)
    global_step: int = Field(ge=0)
    sample_count: int = Field(gt=0)
    expected_optimizer_steps: int = Field(gt=0)
    supervised_tokens: StudentKDNumericSummary
    supervised_fraction: StudentKDNumericSummary
    truncation_count: Literal[0] = 0
    zero_supervision_count: Literal[0] = 0
    malformed_label_count: Literal[0] = 0
    resumed: bool = False
    resumed_from_checkpoint: str | None = None


class StudentKDTrainingManifest(StudentModel):
    """Final adapter provenance for an R2-07 training run."""

    schema_version: Literal[1] = 1
    phase: Literal["r2_07_03"] = "r2_07_03"
    experiment_id: str = Field(min_length=1)
    git_commit: str | None = None
    dataset_version: Literal["student_kd_v1"] = "student_kd_v1"
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt_version: Literal["student_kd_v1"] = "student_kd_v1"
    masking_policy: Literal["assistant_target_only_v1"] = "assistant_target_only_v1"
    target_only_supervision: Literal[True] = True
    tokenizer: StudentKDTokenizerIdentity
    model_name: str = Field(min_length=1)
    model_revision: str | None = None
    seed: int
    max_seq_length: Literal[1152] = 1152
    sample_count: int = Field(gt=0)
    selected_sample_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dtype: str = Field(min_length=1)
    quantization: dict[str, Any]
    lora: dict[str, Any]
    lora_module_matches: dict[str, int]
    parameters: StudentKDParameterAudit
    expected_optimizer_steps: int = Field(gt=0)
    checkpoint_save_steps: Literal[10] = 10
    checkpoint_save_total_limit: Literal[3] = 3
    hardware: dict[str, Any]
    versions: dict[str, Any]
    adapter_path: str = Field(min_length=1)
    run_manifest_path: str = Field(min_length=1)
    resumed: bool = False
    resumed_from_checkpoint: str | None = None
    resumed_from_global_step: int | None = Field(default=None, ge=0)
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def require_manifest_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value


class StudentKDAdapterIdentity(StudentModel):
    path: str = Field(min_length=1)
    adapter_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    adapter_model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    adapter_model_filename: Literal["adapter_model.safetensors"] = "adapter_model.safetensors"


class StudentKDInferenceManifest(StudentModel):
    """Crash-safe identity and progress for R2-07 validation inference."""

    schema_version: Literal[1] = 1
    phase: Literal["r2_07_04"] = "r2_07_04"
    experiment_id: str = Field(min_length=1)
    git_commit: str | None = None
    model_name: str = Field(min_length=1)
    model_revision: str | None = None
    requested_model_revision: str | None = None
    tokenizer_revision: str | None = None
    adapter: StudentKDAdapterIdentity
    runtime_dtype: str = Field(min_length=1)
    prompt_version: Literal["student_kd_v1"] = "student_kd_v1"
    ontology_context_rendering_version: Literal["student_kd_formatter_v1"] = (
        "student_kd_formatter_v1"
    )
    dataset_split: Literal["validation"] = "validation"
    sample_count: int = Field(gt=0)
    selected_sample_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    generation_settings: dict[str, Any]
    seed: int
    retrieval_config_path: str = Field(min_length=1)
    retrieval_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    ontology_index: OntologyIndexReference
    hardware: dict[str, Any]
    versions: dict[str, Any]
    dataset_hashes: dict[str, str]
    prediction_output_path: str = Field(min_length=1)
    total_input_samples: int = Field(gt=0)
    completed_count: int = Field(ge=0)
    remaining_count: int = Field(ge=0)
    resumed: bool = False
    skipped_existing_count: int = Field(default=0, ge=0)
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def require_inference_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value

    @model_validator(mode="after")
    def validate_inference_progress(self) -> Self:
        if self.sample_count != self.total_input_samples:
            raise ValueError("sample_count must equal total_input_samples")
        if self.completed_count + self.remaining_count != self.total_input_samples:
            raise ValueError("completed_count + remaining_count must equal total_input_samples")
        if self.skipped_existing_count > self.completed_count:
            raise ValueError("skipped_existing_count cannot exceed completed_count")
        return self


class StudentKDInferenceInputAudit(StudentModel):
    sample_count: int = Field(gt=0)
    unique_sample_id_count: int = Field(gt=0)
    duplicate_sample_id_count: Literal[0] = 0
    retrieval_success_count: int = Field(gt=0)
    text_present_count: int = Field(gt=0)
    ontology_context_present_count: int = Field(gt=0)
    sample_id_leak_count: Literal[0] = 0
    sample_ids: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_input_audit_counts(self) -> Self:
        expected = self.sample_count
        for field in (
            "unique_sample_id_count",
            "retrieval_success_count",
            "text_present_count",
            "ontology_context_present_count",
        ):
            if getattr(self, field) != expected:
                raise ValueError(f"{field} must equal sample_count")
        if len(self.sample_ids) != expected:
            raise ValueError("sample_ids length must equal sample_count")
        return self
