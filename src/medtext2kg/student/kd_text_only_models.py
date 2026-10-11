"""Typed R2-08 text-only KD dataset, audit, and training artifacts."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Self

from pydantic import Field, field_validator, model_validator

from medtext2kg.student.kd_models import (
    StudentKDAdapterIdentity,
    StudentKDNumericSummary,
    StudentKDParameterAudit,
    StudentKDTokenizerIdentity,
)
from medtext2kg.student.models import SourceDatasetReference, StudentModel, StudentSFTRecord


class StudentKDTextOnlyDatasetManifest(StudentModel):
    dataset_version: Literal["student_kd_text_only_v1"] = "student_kd_text_only_v1"
    prompt_version: Literal["student_kd_text_only_v1"] = "student_kd_text_only_v1"
    formatter_version: Literal["student_kd_text_only_formatter_v1"] = (
        "student_kd_text_only_formatter_v1"
    )
    source_split: Literal["train"] = "train"
    source_kd_dataset: SourceDatasetReference
    source_kd_manifest: SourceDatasetReference
    sample_count: int = Field(gt=0)
    ordered_sample_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    teacher_target_preserved_count: int = Field(gt=0)
    output_path: str = Field(min_length=1)
    output_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value

    @model_validator(mode="after")
    def validate_preservation_count(self) -> Self:
        if self.teacher_target_preserved_count != self.sample_count:
            raise ValueError("every text-only record must preserve its Teacher target")
        return self


@dataclass(frozen=True)
class StudentKDTextOnlyDatasetPreparation:
    records: tuple[StudentSFTRecord, ...]
    manifest: StudentKDTextOnlyDatasetManifest


class StudentKDTextOnlyLengthSummary(StudentModel):
    minimum: int = Field(gt=0)
    mean: float = Field(gt=0, allow_inf_nan=False)
    p50: float = Field(gt=0, allow_inf_nan=False)
    p95: float = Field(gt=0, allow_inf_nan=False)
    p99: float = Field(gt=0, allow_inf_nan=False)
    maximum: int = Field(gt=0)
    count_over_1024: int = Field(ge=0)
    count_over_1152: int = Field(ge=0)


class StudentKDTextOnlyPreprocessingAudit(StudentModel):
    schema_version: Literal[1] = 1
    dataset_version: Literal["student_kd_text_only_v1"] = "student_kd_text_only_v1"
    prompt_version: Literal["student_kd_text_only_v1"] = "student_kd_text_only_v1"
    masking_policy: Literal["assistant_target_only_v1"] = "assistant_target_only_v1"
    assistant_structural_token_policy: Literal["supervise_assistant_suffix"] = (
        "supervise_assistant_suffix"
    )
    target_only_supervision: Literal[True] = True
    enable_thinking: Literal[False] = False
    tokenizer: StudentKDTokenizerIdentity
    sample_count: int = Field(gt=0)
    max_seq_length: Literal[1152] = 1152
    sequence_tokens: StudentKDTextOnlyLengthSummary
    supervised_tokens: StudentKDNumericSummary
    supervised_fraction: StudentKDNumericSummary
    truncation_count: Literal[0] = 0
    zero_supervision_count: Literal[0] = 0
    malformed_label_count: Literal[0] = 0


class StudentKDTextOnlyTrainingRunManifest(StudentModel):
    schema_version: Literal[1] = 1
    phase: Literal["r2_08_01_text_only_kd"] = "r2_08_01_text_only_kd"
    experiment_id: str = Field(min_length=1)
    dataset_version: Literal["student_kd_text_only_v1"] = "student_kd_text_only_v1"
    source_split: Literal["train"] = "train"
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_kd_dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt_version: Literal["student_kd_text_only_v1"] = "student_kd_text_only_v1"
    masking_policy: Literal["assistant_target_only_v1"] = "assistant_target_only_v1"
    target_only_supervision: Literal[True] = True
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
    preprocessing: StudentKDTextOnlyPreprocessingAudit
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def require_run_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value


class StudentKDTextOnlyTrainingManifest(StudentModel):
    schema_version: Literal[1] = 1
    phase: Literal["r2_08_01_text_only_kd"] = "r2_08_01_text_only_kd"
    experiment_id: str = Field(min_length=1)
    git_commit: str | None = None
    dataset_version: Literal["student_kd_text_only_v1"] = "student_kd_text_only_v1"
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_kd_dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt_version: Literal["student_kd_text_only_v1"] = "student_kd_text_only_v1"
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
    def require_training_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value


class StudentKDTextOnlyInferenceManifest(StudentModel):
    """Crash-safe frozen identity and progress for Model B validation inference."""

    schema_version: Literal[1] = 1
    phase: Literal["r2_08_02_text_only_kd_inference"] = "r2_08_02_text_only_kd_inference"
    experiment_id: str = Field(min_length=1)
    git_commit: str | None = None
    model_name: Literal["Qwen/Qwen3-1.7B"] = "Qwen/Qwen3-1.7B"
    model_revision: str | None = None
    requested_model_revision: str | None = None
    tokenizer: StudentKDTokenizerIdentity
    adapter: StudentKDAdapterIdentity
    runtime_dtype: str = Field(min_length=1)
    prompt_version: Literal["student_kd_text_only_v1"] = "student_kd_text_only_v1"
    formatter_version: Literal["student_kd_text_only_formatter_v1"] = (
        "student_kd_text_only_formatter_v1"
    )
    dataset_split: Literal["validation"] = "validation"
    sample_count: int = Field(gt=0)
    selected_sample_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    generation_settings: dict[str, Any]
    seed: int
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
    def validate_inference_contract(self) -> Self:
        if self.sample_count != self.total_input_samples:
            raise ValueError("sample_count must equal total_input_samples")
        if self.completed_count + self.remaining_count != self.total_input_samples:
            raise ValueError("completed_count + remaining_count must equal total_input_samples")
        if self.skipped_existing_count > self.completed_count:
            raise ValueError("skipped_existing_count cannot exceed completed_count")
        expected_generation = {
            "do_sample": False,
            "max_new_tokens": 1536,
            "enable_thinking": False,
        }
        if self.generation_settings != expected_generation:
            raise ValueError("Model B generation settings violate the frozen protocol")
        if set(self.dataset_hashes) != {"validation"}:
            raise ValueError("Model B inference manifest must identify validation only")
        return self
