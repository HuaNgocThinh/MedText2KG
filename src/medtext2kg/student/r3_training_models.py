"""Typed contracts for the R3-06 robust Student mixture and training runs.

This module deliberately keeps benchmark provenance separate from the messages
rendered for the model.  A training record can therefore be audited without
making its dataset identity visible to the Student.
"""

from collections.abc import Iterable
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from medtext2kg.schemas.graph import GraphIR

R3_ROBUST_MIXTURE_ID = "r3_robust_mixture_v1"
R3_ROBUST_TEXT_ONLY_ID = "r3_robust_text_only_kd_v1"
R3_ROBUST_ONTOLOGY_AWARE_ID = "r3_robust_ontology_aware_kd_v1"
R3_ROBUST_SCHEMA_VERSION = 1
R3_ROBUST_SEED = 42
R3_FAMILY_NAMES = ("base_clean", "hard_noisy", "lexical_ood", "domain_shift")
R3_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
R3_FROZEN_PARENT_IDENTITIES = {
    R3_ROBUST_TEXT_ONLY_ID: {
        "parent_model_id": "r2_08_text_only_kd_frozen_adapter",
        "parent_training_id": "r2_08_qwen3_1_7b_text_only_kd_v1",
        "parent_adapter_sha256": "099041fbd77bc5c42289991f4117483750743e9738f4aacb54b6465159b9117b",
        "parent_base_model": "Qwen/Qwen3-1.7B",
        "parent_tokenizer": "Qwen/Qwen3-1.7B",
    },
    R3_ROBUST_ONTOLOGY_AWARE_ID: {
        "parent_model_id": "r2_07_ontology_aware_kd_frozen_adapter",
        "parent_training_id": "r2_07_qwen3_1_7b_ontology_kd_v1",
        "parent_adapter_sha256": "a0f32bccd240eb1e0ba45087ec19dffaa2ed5e7048bd06d32e4a308d8f136ded",
        "parent_base_model": "Qwen/Qwen3-1.7B",
        "parent_tokenizer": "Qwen/Qwen3-1.7B",
    },
}


class R3StudentModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class R3ParentModelIdentity(R3StudentModel):
    """Frozen R2 adapter identity from the repository's R2 final protocol."""

    parent_model_id: str = Field(min_length=1)
    parent_training_id: str = Field(min_length=1)
    parent_adapter_path: str = Field(min_length=1)
    parent_adapter_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    parent_base_model: str = Field(min_length=1)
    parent_tokenizer: str = Field(min_length=1)


class R3ValidationPolicy(R3StudentModel):
    """Predetermined, validation-only checkpoint selection contract."""

    validation_datasets: tuple[str, ...] = Field(min_length=1)
    primary_metric: Literal["semantic_exact_match_rate"] = "semantic_exact_match_rate"
    direction: Literal["maximize"] = "maximize"
    tie_break_metrics: tuple[Literal["ontology_valid_rate"], Literal["checkpoint_step"]] = (
        "ontology_valid_rate",
        "checkpoint_step",
    )
    eval_cadence: Literal["every_save_checkpoint"] = "every_save_checkpoint"
    test_split_excluded: Literal[True] = True


class R3ValidationMeasurement(R3StudentModel):
    """Metrics for one saved checkpoint on an allowed validation dataset."""

    checkpoint_id: str = Field(min_length=1)
    checkpoint_step: int = Field(ge=0)
    validation_dataset: str = Field(min_length=1)
    semantic_exact_match_rate: float = Field(ge=0, le=1)
    ontology_valid_rate: float = Field(ge=0, le=1)


def select_validation_checkpoint(
    measurements: Iterable[R3ValidationMeasurement],
    *,
    policy: R3ValidationPolicy,
) -> R3ValidationMeasurement:
    """Select a checkpoint with the frozen validation-only tie-break policy."""
    candidates = list(measurements)
    if not candidates:
        raise ValueError("at least one validation measurement is required")
    for item in candidates:
        if item.validation_dataset not in policy.validation_datasets:
            raise ValueError(
                f"validation dataset is outside the frozen policy: {item.validation_dataset}"
            )
        if "test" in item.validation_dataset.casefold():
            raise ValueError("test data cannot be used for R3 checkpoint selection")
    return sorted(
        candidates,
        key=lambda item: (
            -item.semantic_exact_match_rate,
            -item.ontology_valid_rate,
            item.checkpoint_step,
            item.checkpoint_id,
        ),
    )[0]


class RobustTrainingRecord(R3StudentModel):
    """One Gold-first robust training example plus audit-only provenance."""

    schema_version: Literal[1] = 1
    sample_id: str = Field(min_length=1)
    source_sample_id: str = Field(min_length=1)
    source_dataset_id: Literal["r3_hard_dataset_v1", "r3_ood_evaluation_v1"]
    source_split: Literal["train"] = "train"
    source_family: Literal["base_clean", "hard_noisy", "lexical_ood", "domain_shift"]
    difficulty_tags: tuple[str, ...] = ()
    shift_family: str | None = None
    shift_type: str | None = None
    text: str = Field(min_length=1)
    gold_graph: GraphIR
    training_regime: Literal[
        "shared_r3_robust_mixture", "robust_text_only_kd", "robust_ontology_aware_kd"
    ]
    prompt_id: Literal["student_kd_text_only_v1", "student_kd_v1"]
    target_contract_id: Literal["graph_ir_v1"] = "graph_ir_v1"
    entity_index_covered_target_count: int = Field(ge=0)
    relation_index_covered_target_count: int = Field(ge=0)
    uncovered_entity_targets: tuple[str, ...] = ()
    uncovered_relation_targets: tuple[str, ...] = ()
    provenance: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_contract(self) -> Self:
        expected_prompt = {
            "robust_text_only_kd": "student_kd_text_only_v1",
            "robust_ontology_aware_kd": "student_kd_v1",
        }.get(self.training_regime)
        if expected_prompt is not None and self.prompt_id != expected_prompt:
            raise ValueError("prompt_id does not match training_regime")
        if self.shift_family is None and self.source_family in {"lexical_ood", "domain_shift"}:
            raise ValueError("OOD records require shift_family")
        if self.source_family == "lexical_ood" and self.shift_family != "lexical_ood":
            raise ValueError("lexical_ood records require shift_family=lexical_ood")
        if self.source_family == "domain_shift" and self.shift_family != "domain_shift":
            raise ValueError("domain_shift records require shift_family=domain_shift")
        if tuple(sorted(set(self.uncovered_entity_targets))) != self.uncovered_entity_targets:
            raise ValueError("uncovered_entity_targets must be sorted and unique")
        if tuple(sorted(set(self.uncovered_relation_targets))) != self.uncovered_relation_targets:
            raise ValueError("uncovered_relation_targets must be sorted and unique")
        return self


class FamilyRatios(R3StudentModel):
    base_clean: float = Field(ge=0, le=1)
    hard_noisy: float = Field(ge=0, le=1)
    lexical_ood: float = Field(ge=0, le=1)
    domain_shift: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_sum(self) -> Self:
        if abs(sum(self.model_dump().values()) - 1.0) > 1e-9:
            raise ValueError("family ratios must sum to one")
        return self

    def as_dict(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in R3_FAMILY_NAMES}


class R3RobustMixtureConfig(R3StudentModel):
    mixture_id: Literal["r3_robust_mixture_v1"] = R3_ROBUST_MIXTURE_ID
    schema_version: Literal[1] = 1
    seed: Literal[42] = R3_ROBUST_SEED
    requested_family_ratios: FamilyRatios
    max_records: int | None = Field(default=None, gt=0)
    base_source: Literal["r3_03_clean"] = "r3_03_clean"
    lineage_overlap_policy: Literal["base_and_hard_variants_allowed"] = (
        "base_and_hard_variants_allowed"
    )
    source_hashes: dict[str, str] = Field(min_length=2)
    frozen_source_paths: dict[str, str] = Field(min_length=2)
    retrieval_index_dir: str = "data/processed/ontology_index"
    retrieval_index_sha256: str | None = None
    entity_vocabulary: tuple[str, ...] = ("Patient", "Disease", "Drug", "Symptom")
    relation_vocabulary: tuple[str, ...] = ("HAS_DISEASE", "HAS_SYMPTOM", "TAKES", "TREATS")
    missing_context_policy: Literal["preserve_gold_with_available_index_schema"] = (
        "preserve_gold_with_available_index_schema"
    )

    @model_validator(mode="after")
    def validate_sources(self) -> Self:
        required = {"r3_hard_dataset_v1/train", "r3_ood_evaluation_v1/train"}
        if set(self.source_hashes) != required or set(self.frozen_source_paths) != required:
            raise ValueError("source hashes and paths must identify exactly the two R3 train files")
        for digest in self.source_hashes.values():
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                raise ValueError("source hashes must be lowercase SHA-256 values")
        return self


class R3RobustMixtureManifest(R3StudentModel):
    mixture_id: Literal["r3_robust_mixture_v1"] = R3_ROBUST_MIXTURE_ID
    schema_version: Literal[1] = 1
    seed: Literal[42] = R3_ROBUST_SEED
    source_dataset_identities: tuple[str, ...]
    source_artifact_sha256: dict[str, str]
    mixture_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    requested_family_ratios: FamilyRatios
    retrieval_index_sha256: str | None = None
    entity_vocabulary: tuple[str, ...]
    relation_vocabulary: tuple[str, ...]
    missing_context_policy: str = Field(min_length=1)
    realized_family_counts: dict[str, int]
    realized_family_ratios: dict[str, float]
    difficulty_distribution: dict[str, int]
    ood_shift_distribution: dict[str, int]
    gold_valid_count: int = Field(ge=0)
    ontology_valid_count: int = Field(ge=0)
    duplicate_count: int = Field(ge=0)
    ordered_sample_id_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    record_count: int = Field(gt=0)
    audit_result: Literal["pass"] = "pass"
    source_split: Literal["train"] = "train"


class R3TrainingConfig(R3StudentModel):
    """Shared, explicit optimization contract for both R3 regimes."""

    training_id: Literal["r3_robust_text_only_kd_v1", "r3_robust_ontology_aware_kd_v1"]
    base_model: str = Field(min_length=1)
    tokenizer: str = Field(min_length=1)
    seed: Literal[42] = R3_ROBUST_SEED
    max_sequence_length: int = Field(gt=0)
    lora_r: int = Field(gt=0)
    lora_alpha: int = Field(gt=0)
    lora_dropout: float = Field(ge=0, lt=1)
    lora_target_modules: tuple[str, ...] = Field(min_length=1)
    optimizer: str = Field(min_length=1)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    scheduler: str = Field(min_length=1)
    warmup_ratio: float = Field(ge=0, lt=1)
    per_device_train_batch_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    epochs: float = Field(gt=0)
    max_steps: int | None = Field(default=None, gt=0)
    precision: str = Field(min_length=1)
    gradient_checkpointing: bool
    mixture_id: Literal["r3_robust_mixture_v1"] = R3_ROBUST_MIXTURE_ID
    prompt_id: Literal["student_kd_text_only_v1", "student_kd_v1"]
    target_contract_id: Literal["graph_ir_v1"] = "graph_ir_v1"
    output_dir: str = Field(min_length=1)
    logging_dir: str = Field(min_length=1)
    save_steps: int = Field(gt=0)
    save_total_limit: int = Field(gt=0)
    resume_policy: Literal["matching_identity_only"] = "matching_identity_only"
    ontology_id: str | None = None
    retrieval_index_sha256: str | None = None
    parent: R3ParentModelIdentity
    validation_policy: R3ValidationPolicy

    @model_validator(mode="after")
    def validate_regime(self) -> Self:
        expected = (
            "student_kd_text_only_v1"
            if self.training_id == R3_ROBUST_TEXT_ONLY_ID
            else "student_kd_v1"
        )
        if self.prompt_id != expected:
            raise ValueError("prompt_id does not match training_id")
        if self.lora_target_modules != R3_LORA_TARGETS:
            raise ValueError("R3-06 must preserve the R2 LoRA target modules")
        if self.training_id == R3_ROBUST_TEXT_ONLY_ID and self.ontology_id is not None:
            raise ValueError("text-only training must not declare ontology conditioning")
        if self.parent_base_model != self.base_model:
            raise ValueError("R3 parent and child base_model identities must match")
        expected_parent = R3_FROZEN_PARENT_IDENTITIES[self.training_id]
        for field_name, expected in expected_parent.items():
            if getattr(self.parent, field_name) != expected:
                raise ValueError(
                    f"{field_name} does not match the frozen parent for {self.training_id}"
                )
        return self

    @property
    def parent_base_model(self) -> str:
        return self.parent.parent_base_model

    @property
    def parent_model_id(self) -> str:
        return self.parent.parent_model_id

    @property
    def parent_training_id(self) -> str:
        return self.parent.parent_training_id

    @property
    def parent_adapter_path(self) -> str:
        return self.parent.parent_adapter_path

    @property
    def parent_adapter_sha256(self) -> str:
        return self.parent.parent_adapter_sha256


class R3TrainingRunManifest(R3StudentModel):
    schema_version: Literal[1] = 1
    training_id: str = Field(min_length=1)
    training_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    mixture_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_artifact_sha256: dict[str, str]
    base_model: str = Field(min_length=1)
    tokenizer: str = Field(min_length=1)
    prompt_id: str = Field(min_length=1)
    target_contract_id: str = Field(min_length=1)
    ontology_id: str | None = None
    retrieval_index_sha256: str | None = None
    seed: int
    lora: dict[str, Any]
    optimizer: dict[str, Any]
    training_budget: dict[str, Any]
    software: dict[str, Any] = Field(default_factory=dict)
    output_checkpoint_identity: str = Field(min_length=1)
    parent: R3ParentModelIdentity
    parent_model_id: str = Field(min_length=1)
    parent_training_id: str = Field(min_length=1)
    parent_adapter_path: str = Field(min_length=1)
    parent_adapter_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    validation_policy: R3ValidationPolicy
    checkpoint_policy: dict[str, Any]
    resumed: bool = False

    @model_validator(mode="after")
    def validate_parent_fields(self) -> Self:
        for name in ("parent_model_id", "parent_training_id", "parent_adapter_path"):
            if getattr(self, name) != getattr(self.parent, name):
                raise ValueError(f"{name} must match nested parent identity")
        if self.parent_adapter_sha256 != self.parent.parent_adapter_sha256:
            raise ValueError("parent_adapter_sha256 must match nested parent identity")
        return self


def ordered_ids(records: Iterable[RobustTrainingRecord]) -> tuple[str, ...]:
    return tuple(record.sample_id for record in records)
