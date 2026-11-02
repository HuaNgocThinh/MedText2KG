"""Typed contracts for R3-05 retrieval robustness and ablation evaluation."""

import json
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

EVALUATION_ID = "r3_retrieval_ablation_v1"
BENCHMARK_ID = "r3_hard_benchmark_v1"
ONTOLOGY_ID = "r3_ontology_v1"
SCHEMA_VERSION = 1
SEED = 42
INDEX_BUNDLE_SHA256 = "cb48203601790b8d5a9541d741c5ae54b37db8b03f5414e6c2b465ad37f14dfe"
DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "retrieval" / "r3_retrieval_ablation_v1.yaml"
)
K_KEYS = ("1", "3", "5")


class AblationCondition(StrEnum):
    FULL_ONTOLOGY_RETRIEVAL = "full_ontology_retrieval"
    ENTITY_ONLY_RETRIEVAL = "entity_only_retrieval"
    RELATION_ONLY_RETRIEVAL = "relation_only_retrieval"
    NO_RERANKING = "no_reranking"
    LEXICAL_ONLY = "lexical_only"
    NO_RETRIEVAL = "no_retrieval"


class R3RetrievalModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceDatasetPolicy(R3RetrievalModel):
    allowed_dataset_ids: tuple[Literal["r3_hard_dataset_v1"], Literal["r3_ood_evaluation_v1"]]
    allowed_splits: tuple[Literal["train"], Literal["validation"]]
    frozen_artifact_sha256: dict[str, str]

    @model_validator(mode="after")
    def validate_frozen_sources(self) -> Self:
        expected = {
            "r3_hard_dataset_v1/train": (
                "615863cf16cbcb66e3c33a8277f687db975998353737fb478aab620f4885cc6a"
            ),
            "r3_hard_dataset_v1/validation": (
                "b8499a8cb900c02d40a37523947f3d6a5bf5596df771aea5d6333489a5f5f2dd"
            ),
            "r3_ood_evaluation_v1/train": (
                "39b2be5f50b04c76eec465eb72006158b520e12eeb2de02594a92d35e7bf4264"
            ),
            "r3_ood_evaluation_v1/validation": (
                "d4f90c2369225c6bac4d391a96b18ae237b408a793bcd1fdc7a998edfd999108"
            ),
        }
        if self.frozen_artifact_sha256 != expected:
            raise ValueError("source hashes must match frozen R3-03 and R3-04 artifacts")
        return self


class GoldTargetPolicy(R3RetrievalModel):
    entities_from_gold_types_only: Literal[True]
    relations_from_gold_types_only: Literal[True]
    include_negated_relations: Literal[True]
    infer_targets_from_text: Literal[False]


class RetrievalIndexPolicy(R3RetrievalModel):
    directory: Literal["data/processed/ontology_index"]
    bundle_sha256: Literal["cb48203601790b8d5a9541d741c5ae54b37db8b03f5414e6c2b465ad37f14dfe"]
    file_sha256: dict[str, str]
    embedding_model: Literal["sentence-transformers/all-MiniLM-L6-v2"]
    embedding_dimension: Literal[384]
    entity_document_count: Literal[4]
    relation_document_count: Literal[4]
    mutate_index: Literal[False]


class TestPolicy(R3RetrievalModel):
    sealed: Literal[True]
    inspection_allowed: Literal[False]
    bypass_allowed: Literal[False]


class OutputPolicy(R3RetrievalModel):
    atomic_write: Literal[True]
    overwrite_by_default: Literal[False]
    deterministic_order: Literal[True]
    latency_in_identity_hash: Literal[False]


class R3RetrievalAblationConfig(R3RetrievalModel):
    evaluation_id: Literal["r3_retrieval_ablation_v1"]
    benchmark_id: Literal["r3_hard_benchmark_v1"]
    ontology_id: Literal["r3_ontology_v1"]
    schema_version: Literal[1]
    seed: Literal[42]
    candidate_k_values: tuple[Literal[1], Literal[3], Literal[5]]
    conditions: tuple[AblationCondition, ...]
    source_dataset_policy: SourceDatasetPolicy
    gold_target_policy: GoldTargetPolicy
    grouping_dimensions: tuple[str, ...]
    retrieval_index_policy: RetrievalIndexPolicy
    test_policy: TestPolicy
    output_policy: OutputPolicy

    @model_validator(mode="after")
    def validate_contract(self) -> Self:
        if self.candidate_k_values != (1, 3, 5):
            raise ValueError("candidate k values must be exactly 1, 3, 5")
        if self.conditions != tuple(AblationCondition):
            raise ValueError("conditions must match the canonical R3-05 registry")
        required_groups = {"difficulty", "shift", "source_dataset", "split", "condition"}
        if set(self.grouping_dimensions) != required_groups:
            raise ValueError("grouping dimensions differ from the R3-05 contract")
        return self


class RetrievedCandidate(R3RetrievalModel):
    name: str = Field(min_length=1)
    kind: Literal["entity", "relation"]
    rank: int = Field(ge=1)
    score: float | None = Field(default=None, allow_inf_nan=False)
    provenance: str = Field(min_length=1)


class RetrievalProvenance(R3RetrievalModel):
    index_bundle_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    strategy: str = Field(min_length=1)
    embedding_model: str | None = None
    entity_retrieval_enabled: bool
    relation_retrieval_enabled: bool
    ontology_postprocessing_enabled: bool


class RetrievalEvaluationRecord(R3RetrievalModel):
    sample_id: str = Field(min_length=1)
    source_dataset_id: Literal["r3_hard_dataset_v1", "r3_ood_evaluation_v1"]
    split: Literal["train", "validation"]
    condition: AblationCondition
    difficulty_tags: tuple[str, ...] = ()
    shift_family: str | None = None
    shift_type: str | None = None
    gold_entity_targets: tuple[str, ...]
    gold_relation_types: tuple[str, ...]
    entity_gold_target_count: int = Field(ge=0)
    relation_gold_target_count: int = Field(ge=0)
    entity_index_covered_target_count: int = Field(ge=0)
    relation_index_covered_target_count: int = Field(ge=0)
    entity_index_coverage: float | None = Field(default=None, ge=0, le=1)
    relation_index_coverage: float | None = Field(default=None, ge=0, le=1)
    has_uncovered_entity_target: bool
    has_uncovered_relation_target: bool
    uncovered_entity_targets: tuple[str, ...]
    uncovered_relation_targets: tuple[str, ...]
    retrieved_entities: tuple[RetrievedCandidate, ...]
    retrieved_relations: tuple[RetrievedCandidate, ...]
    entity_hit_at_k: dict[str, bool]
    relation_hit_at_k: dict[str, bool]
    entity_mrr: float = Field(ge=0, le=1)
    relation_mrr: float = Field(ge=0, le=1)
    entity_covered_target_hit_at_k: dict[str, bool | None]
    relation_covered_target_hit_at_k: dict[str, bool | None]
    entity_covered_target_mrr: float | None = Field(default=None, ge=0, le=1)
    relation_covered_target_mrr: float | None = Field(default=None, ge=0, le=1)
    joint_success_at_k: dict[str, bool]
    retrieval_runtime_failed: bool = False
    runtime_failure_reason: str | None = None
    latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    retrieval_provenance: RetrievalProvenance
    schema_version: Literal[1]

    @field_validator(
        "entity_hit_at_k",
        "relation_hit_at_k",
        "entity_covered_target_hit_at_k",
        "relation_covered_target_hit_at_k",
        "joint_success_at_k",
    )
    @classmethod
    def validate_k_keys(cls, value: dict[str, bool]) -> dict[str, bool]:
        if tuple(value) != K_KEYS:
            raise ValueError("metric maps must contain ordered keys 1, 3, 5")
        return value

    @model_validator(mode="after")
    def validate_coverage_and_failure(self) -> Self:
        if self.retrieval_runtime_failed != (self.runtime_failure_reason is not None):
            raise ValueError("retrieval runtime failure flag and reason must agree")
        if not self.gold_entity_targets and not self.gold_relation_types:
            raise ValueError("at least one Gold retrieval target is required")
        if self.entity_gold_target_count != len(self.gold_entity_targets):
            raise ValueError("entity Gold target count is inconsistent")
        if self.relation_gold_target_count != len(self.gold_relation_types):
            raise ValueError("relation Gold target count is inconsistent")
        if (
            self.entity_index_covered_target_count + len(self.uncovered_entity_targets)
            != self.entity_gold_target_count
        ):
            raise ValueError("entity index coverage counts are inconsistent")
        if (
            self.relation_index_covered_target_count + len(self.uncovered_relation_targets)
            != self.relation_gold_target_count
        ):
            raise ValueError("relation index coverage counts are inconsistent")
        if self.has_uncovered_entity_target != bool(self.uncovered_entity_targets):
            raise ValueError("uncovered entity flag is inconsistent")
        if self.has_uncovered_relation_target != bool(self.uncovered_relation_targets):
            raise ValueError("uncovered relation flag is inconsistent")
        for label, values in (
            ("entity Gold targets", self.gold_entity_targets),
            ("relation Gold targets", self.gold_relation_types),
            ("uncovered entity targets", self.uncovered_entity_targets),
            ("uncovered relation targets", self.uncovered_relation_targets),
        ):
            if values != tuple(sorted(set(values))):
                raise ValueError(f"{label} must be sorted and unique")
        expected_entity_coverage = (
            self.entity_index_covered_target_count / self.entity_gold_target_count
            if self.entity_gold_target_count
            else None
        )
        expected_relation_coverage = (
            self.relation_index_covered_target_count / self.relation_gold_target_count
            if self.relation_gold_target_count
            else None
        )
        if self.entity_index_coverage != expected_entity_coverage:
            raise ValueError("entity index coverage rate is inconsistent")
        if self.relation_index_coverage != expected_relation_coverage:
            raise ValueError("relation index coverage rate is inconsistent")
        if self.entity_index_covered_target_count == 0:
            if self.entity_covered_target_mrr is not None or any(
                value is not None for value in self.entity_covered_target_hit_at_k.values()
            ):
                raise ValueError("entity covered metrics must be null without covered targets")
        elif self.entity_covered_target_mrr is None or any(
            value is None for value in self.entity_covered_target_hit_at_k.values()
        ):
            raise ValueError("entity covered metrics are required for covered targets")
        if self.relation_index_covered_target_count == 0:
            if self.relation_covered_target_mrr is not None or any(
                value is not None for value in self.relation_covered_target_hit_at_k.values()
            ):
                raise ValueError("relation covered metrics must be null without covered targets")
        elif self.relation_covered_target_mrr is None or any(
            value is None for value in self.relation_covered_target_hit_at_k.values()
        ):
            raise ValueError("relation covered metrics are required for covered targets")
        return self


class RetrievalEvaluationManifest(R3RetrievalModel):
    evaluation_id: Literal["r3_retrieval_ablation_v1"]
    benchmark_id: Literal["r3_hard_benchmark_v1"]
    ontology_id: Literal["r3_ontology_v1"]
    schema_version: Literal[1]
    seed: Literal[42]
    source_dataset_id: str
    split: Literal["train", "validation"]
    condition: AblationCondition
    source_artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    index_bundle_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    ordered_sample_condition_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    record_count: int = Field(ge=0)
    retrieval_runtime_failure_count: int = Field(ge=0)
    index_entity_vocabulary: tuple[str, ...]
    index_relation_vocabulary: tuple[str, ...]
    index_entity_target_coverage_count: int = Field(ge=0)
    index_relation_target_coverage_count: int = Field(ge=0)
    index_uncovered_entity_target_count: int = Field(ge=0)
    index_uncovered_relation_target_count: int = Field(ge=0)


class TargetCoverageSummary(R3RetrievalModel):
    total_gold_targets: int = Field(ge=0)
    covered_gold_targets: int = Field(ge=0)
    uncovered_gold_targets: int = Field(ge=0)
    coverage_rate: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def validate_counts(self) -> Self:
        if self.covered_gold_targets + self.uncovered_gold_targets != self.total_gold_targets:
            raise ValueError("target coverage totals are inconsistent")
        if self.total_gold_targets == 0 and self.coverage_rate is not None:
            raise ValueError("coverage rate must be null when there are no Gold targets")
        return self


class MetricSummary(R3RetrievalModel):
    sample_count: int = Field(ge=0)
    retrieval_runtime_failure_count: int = Field(ge=0)
    sample_coverage: float = Field(ge=0, le=1)
    entity_hit_at_1: float = Field(ge=0, le=1)
    entity_hit_at_3: float = Field(ge=0, le=1)
    entity_hit_at_5: float = Field(ge=0, le=1)
    entity_mrr: float = Field(ge=0, le=1)
    relation_hit_at_1: float = Field(ge=0, le=1)
    relation_hit_at_3: float = Field(ge=0, le=1)
    relation_hit_at_5: float = Field(ge=0, le=1)
    relation_mrr: float = Field(ge=0, le=1)
    entity_covered_sample_count: int = Field(ge=0)
    relation_covered_sample_count: int = Field(ge=0)
    entity_covered_target_hit_at_1: float | None = Field(default=None, ge=0, le=1)
    entity_covered_target_hit_at_3: float | None = Field(default=None, ge=0, le=1)
    entity_covered_target_hit_at_5: float | None = Field(default=None, ge=0, le=1)
    entity_covered_target_mrr: float | None = Field(default=None, ge=0, le=1)
    relation_covered_target_hit_at_1: float | None = Field(default=None, ge=0, le=1)
    relation_covered_target_hit_at_3: float | None = Field(default=None, ge=0, le=1)
    relation_covered_target_hit_at_5: float | None = Field(default=None, ge=0, le=1)
    relation_covered_target_mrr: float | None = Field(default=None, ge=0, le=1)
    joint_success_at_1: float = Field(ge=0, le=1)
    joint_success_at_3: float = Field(ge=0, le=1)
    joint_success_at_5: float = Field(ge=0, le=1)
    entity_target_coverage: TargetCoverageSummary
    relation_target_coverage: TargetCoverageSummary


class RetrievalAggregateReport(R3RetrievalModel):
    evaluation_id: Literal["r3_retrieval_ablation_v1"]
    schema_version: Literal[1]
    overall: MetricSummary
    per_condition: dict[str, MetricSummary]
    per_source: dict[str, MetricSummary]
    per_split: dict[str, MetricSummary]
    per_difficulty: dict[str, MetricSummary]
    per_shift: dict[str, MetricSummary]


class R3RetrievalConfigurationError(ValueError):
    pass


def load_r3_retrieval_config(
    path: str | Path = DEFAULT_CONFIG_PATH,
) -> R3RetrievalAblationConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return R3RetrievalAblationConfig.model_validate(payload)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise R3RetrievalConfigurationError(
            f"Unable to load R3 retrieval ablation config from {config_path}: {exc}"
        ) from exc


def canonical_json_bytes(value: BaseModel | dict) -> bytes:
    payload = (
        value.model_dump(mode="json", exclude_none=False) if isinstance(value, BaseModel) else value
    )
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
