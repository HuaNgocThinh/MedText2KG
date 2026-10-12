"""Typed records, configuration, and manifests for the R3 hard dataset."""

import json
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from medtext2kg.benchmark.difficulty import (
    BENCHMARK_ID,
    BENCHMARK_SEED,
    BenchmarkDifficultyProfile,
    BenchmarkModelInput,
    DifficultyTag,
    SemanticPreservation,
    build_benchmark_model_input,
)
from medtext2kg.ontology.r3_schema import R3_ONTOLOGY_ID
from medtext2kg.schemas.graph import GraphIR

R3_DATASET_ID = "r3_hard_dataset_v1"
R3_DATASET_SCHEMA_VERSION = 1
R3_DATASET_SEED = BENCHMARK_SEED
R3_DATASET_GENERATOR_VERSION = "r3_hard_dataset_builder_v1"
DEFAULT_R3_DATASET_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "benchmarks" / "r3_hard_dataset_v1.yaml"
)
DatasetSplit = Literal["train", "validation", "test"]
GoldStrategy = Literal["reused", "transformed"]

R3_GENERATION_TAGS: tuple[DifficultyTag, ...] = (
    DifficultyTag.CLEAN,
    DifficultyTag.PARAPHRASED,
    DifficultyTag.TYPO,
    DifficultyTag.ABBREVIATION,
    DifficultyTag.NEGATION,
    DifficultyTag.UNCERTAINTY,
    DifficultyTag.IRRELEVANT_CONTEXT,
    DifficultyTag.LONG_CONTEXT,
    DifficultyTag.MULTI_SYMPTOM,
    DifficultyTag.MULTI_DISEASE,
    DifficultyTag.HISTORICAL_CONTEXT,
    DifficultyTag.CONFLICTING_INFORMATION,
    DifficultyTag.IMPLICIT_RELATION,
)


class R3DatasetModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PerturbationProvenance(R3DatasetModel):
    source_sample_id: str = Field(min_length=1)
    source_dataset: str = Field(min_length=1)
    operator: DifficultyTag
    operator_version: str = Field(min_length=1)
    generator_version: Literal["r3_hard_dataset_builder_v1"]
    seed: int = Field(ge=0)
    variant_index: int = Field(ge=0)
    gold_strategy: GoldStrategy
    transformations: tuple[str, ...] = Field(min_length=1)


class R3DatasetRecord(BenchmarkDifficultyProfile):
    sample_id: str = Field(min_length=1)
    dataset_id: Literal["r3_hard_dataset_v1"]
    benchmark_id: Literal["r3_hard_benchmark_v1"]
    ontology_id: Literal["r3_ontology_v1"]
    schema_version: Literal[1]
    split: DatasetSplit
    text: str = Field(min_length=1)
    gold_graph: GraphIR
    parent_sample_id: str = Field(min_length=1)
    source_sample_id: str = Field(min_length=1)
    semantic_group_id: str = Field(min_length=1)
    semantic_template_id: str = Field(min_length=1)
    perturbation_type: DifficultyTag
    perturbation_seed: int = Field(ge=0)
    provenance: PerturbationProvenance

    @model_validator(mode="after")
    def validate_record_contract(self) -> Self:
        if self.perturbation_type not in self.difficulty_tags:
            raise ValueError("perturbation_type must be included in difficulty_tags")
        if self.provenance.operator != self.perturbation_type:
            raise ValueError("provenance operator must match perturbation_type")
        if self.provenance.seed != self.perturbation_seed:
            raise ValueError("provenance seed must match perturbation_seed")
        expected_strategy: GoldStrategy = (
            "reused"
            if self.semantic_preservation == SemanticPreservation.PRESERVED
            else "transformed"
        )
        if self.provenance.gold_strategy != expected_strategy:
            raise ValueError(
                f"{self.semantic_preservation.value} samples require "
                f"gold_strategy={expected_strategy!r}"
            )
        return self

    def model_input(self) -> BenchmarkModelInput:
        """Expose clinical text without any benchmark metadata or Gold."""
        return build_benchmark_model_input(self.text)


class SourcePolicy(R3DatasetModel):
    allowed_splits: tuple[Literal["train", "validation"], Literal["train", "validation"]]
    test_requires_explicit_authorization: Literal[True]
    read_test_by_default: Literal[False]

    @model_validator(mode="after")
    def validate_allowed_splits(self) -> Self:
        if self.allowed_splits != ("train", "validation"):
            raise ValueError("source_policy.allowed_splits must be train, validation")
        return self


class DatasetSplitPolicy(R3DatasetModel):
    inherit_parent_split: Literal[True]
    split_before_expansion: Literal[True]
    random_resplit_after_generation: Literal[False]


class GenerationPolicy(R3DatasetModel):
    deterministic: Literal[True]
    variants_per_operator: Literal[1]
    require_source_gold: Literal[True]
    reject_inapplicable_operator: Literal[True]
    use_llm: Literal[False]


class DifficultyMix(R3DatasetModel):
    enabled_tags: tuple[DifficultyTag, ...] = Field(min_length=13, max_length=13)
    ood_terminology_generation_enabled: Literal[False]

    @model_validator(mode="after")
    def validate_enabled_tags(self) -> Self:
        if self.enabled_tags != R3_GENERATION_TAGS:
            raise ValueError("enabled_tags must match the canonical R3-03 operator order")
        return self


class DatasetSemanticPolicy(R3DatasetModel):
    meaning_preserving_may_reuse_gold: Literal[True]
    meaning_altering_requires_transformed_gold: Literal[True]
    ambiguous_gold_rejected: Literal[True]


class DatasetLeakagePolicy(R3DatasetModel):
    duplicate_sample_ids_allowed: Literal[False]
    duplicate_normalized_text_cross_split_allowed: Literal[False]
    semantic_group_cross_split_allowed: Literal[False]
    semantic_template_cross_split_allowed: Literal[False]
    parent_lineage_cross_split_allowed: Literal[False]


class OutputPolicy(R3DatasetModel):
    atomic_write: Literal[True]
    overwrite_by_default: Literal[False]
    deterministic_order: Literal[True]
    json_sort_keys: Literal[True]


class DatasetTestPolicy(R3DatasetModel):
    sealed: Literal[True]
    generation_allowed_by_default: Literal[False]
    explicit_authorization_required: Literal[True]


class R3HardDatasetConfig(R3DatasetModel):
    dataset_id: Literal["r3_hard_dataset_v1"]
    benchmark_id: Literal["r3_hard_benchmark_v1"]
    ontology_id: Literal["r3_ontology_v1"]
    schema_version: Literal[1]
    seed: Literal[42]
    source_policy: SourcePolicy
    split_policy: DatasetSplitPolicy
    generation_policy: GenerationPolicy
    difficulty_mix: DifficultyMix
    operator_versions: dict[DifficultyTag, str]
    semantic_preservation_policy: DatasetSemanticPolicy
    leakage_policy: DatasetLeakagePolicy
    output_policy: OutputPolicy
    test_policy: DatasetTestPolicy

    @model_validator(mode="after")
    def validate_identities_and_versions(self) -> Self:
        if (
            self.dataset_id != R3_DATASET_ID
            or self.benchmark_id != BENCHMARK_ID
            or self.ontology_id != R3_ONTOLOGY_ID
            or self.schema_version != R3_DATASET_SCHEMA_VERSION
            or self.seed != R3_DATASET_SEED
        ):
            raise ValueError("R3 hard dataset identity differs from the frozen contract")
        if set(self.operator_versions) != set(DifficultyTag):
            raise ValueError("operator_versions must identify every R3-01 difficulty tag")
        if any(not version.strip() for version in self.operator_versions.values()):
            raise ValueError("operator versions must not be blank")
        return self


class GenerationFailure(R3DatasetModel):
    parent_sample_id: str
    perturbation_type: DifficultyTag
    reason: str = Field(min_length=1)


class ManifestAuditResult(R3DatasetModel):
    valid: bool
    issue_count: int = Field(ge=0)
    issue_code_counts: dict[str, int]


class R3DatasetManifest(R3DatasetModel):
    dataset_id: Literal["r3_hard_dataset_v1"]
    benchmark_id: Literal["r3_hard_benchmark_v1"]
    ontology_id: Literal["r3_ontology_v1"]
    schema_version: Literal[1]
    seed: Literal[42]
    source_input_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    ordered_sample_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    operator_versions: dict[DifficultyTag, str]
    counts_by_split: dict[str, int]
    counts_by_difficulty: dict[str, int]
    generation_failure_count: int = Field(ge=0)
    audit_result: ManifestAuditResult


class R3DatasetConfigurationError(ValueError):
    """The R3 dataset configuration is absent or violates the frozen contract."""


def load_r3_dataset_config(
    path: str | Path = DEFAULT_R3_DATASET_CONFIG_PATH,
) -> R3HardDatasetConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return R3HardDatasetConfig.model_validate(payload)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise R3DatasetConfigurationError(
            f"Unable to load R3 hard dataset config from {config_path}: {exc}"
        ) from exc


def canonical_json_bytes(value: BaseModel | dict[str, JsonValue]) -> bytes:
    payload = (
        value.model_dump(mode="json", exclude_none=False) if isinstance(value, BaseModel) else value
    )
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def serialize_r3_records(records: Iterable[R3DatasetRecord]) -> bytes:
    return b"".join(canonical_json_bytes(record) for record in records)


def load_r3_dataset_jsonl(path: str | Path) -> Iterator[R3DatasetRecord]:
    input_path = Path(path)
    with input_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                yield R3DatasetRecord.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid R3 dataset JSONL at {input_path}:{line_number}: {exc}"
                ) from exc


def count_records(
    records: Iterable[R3DatasetRecord],
) -> tuple[dict[str, int], dict[str, int]]:
    records = tuple(records)
    split_counts = Counter(record.split for record in records)
    difficulty_counts = Counter(tag.value for record in records for tag in record.difficulty_tags)
    return dict(sorted(split_counts.items())), dict(sorted(difficulty_counts.items()))
