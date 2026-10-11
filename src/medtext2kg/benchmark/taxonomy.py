"""R3 hard-benchmark specification loading and deterministic leakage checks."""

import hashlib
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from medtext2kg.benchmark.difficulty import (
    BENCHMARK_ID,
    BENCHMARK_SCHEMA_VERSION,
    BENCHMARK_SEED,
    CANONICAL_DIFFICULTY_TAGS,
    DIFFICULTY_TAXONOMY_VERSION,
    DifficultyTag,
)

DEFAULT_BENCHMARK_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "benchmarks" / "r3_hard_benchmark_v1.yaml"
)
BenchmarkSplit = Literal["train", "validation", "test"]


class BenchmarkConfigurationError(ValueError):
    """The R3 benchmark configuration could not be read or validated."""


class BenchmarkLeakageError(ValueError):
    """A deterministic split-level leakage invariant was violated."""


class SpecificationModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SplitPolicy(SpecificationModel):
    semantic_group_isolation: Literal[True]
    duplicate_text_cross_split_allowed: Literal[False]
    parent_sample_cross_split_allowed: Literal[False]
    trivial_paraphrase_cross_split_allowed: Literal[False]


class LeakagePolicy(SpecificationModel):
    semantic_template_cross_split_allowed: Literal[False]
    gold_visible_to_model: Literal[False]
    hidden_metadata_visible_to_model: Literal[False]
    teacher_target_visible_to_model: Literal[False]


class SemanticPreservationPolicy(SpecificationModel):
    meaning_preserving_may_inherit_gold: Literal[True]
    meaning_altering_requires_gold_regeneration: Literal[True]


class TestPolicy(SpecificationModel):
    sealed: Literal[True]
    inspection_before_final_evaluation_allowed: Literal[False]
    model_selection_allowed: Literal[False]
    hyperparameter_tuning_allowed: Literal[False]
    prompt_modification_allowed: Literal[False]
    output_repair_allowed: Literal[False]
    retraining_from_test_observations_allowed: Literal[False]


class BenchmarkSpecification(SpecificationModel):
    benchmark_id: Literal["r3_hard_benchmark_v1"]
    schema_version: Literal[1]
    seed: Literal[42]
    difficulty_taxonomy_version: Literal["r3_difficulty_v1"]
    required_difficulty_tags: tuple[DifficultyTag, ...] = Field(min_length=14, max_length=14)
    split_policy: SplitPolicy
    leakage_policy: LeakagePolicy
    semantic_preservation_policy: SemanticPreservationPolicy
    test_policy: TestPolicy

    @model_validator(mode="after")
    def validate_identity_and_taxonomy(self) -> Self:
        if self.benchmark_id != BENCHMARK_ID:
            raise ValueError("benchmark identity differs from the R3-01 contract")
        if self.schema_version != BENCHMARK_SCHEMA_VERSION or self.seed != BENCHMARK_SEED:
            raise ValueError("benchmark schema version or seed differs from the R3-01 contract")
        if self.difficulty_taxonomy_version != DIFFICULTY_TAXONOMY_VERSION:
            raise ValueError("difficulty taxonomy version differs from the R3-01 contract")
        if self.required_difficulty_tags != CANONICAL_DIFFICULTY_TAGS:
            raise ValueError("required_difficulty_tags must contain every tag in canonical order")
        return self


class BenchmarkSplitAssignment(SpecificationModel):
    """Non-clinical identifiers used for deterministic cross-split leakage checks."""

    sample_id: str = Field(min_length=1)
    split: BenchmarkSplit
    exact_text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    semantic_group_id: str = Field(min_length=1)
    semantic_template_id: str = Field(min_length=1)
    source_sample_id: str | None = Field(default=None, min_length=1)
    parent_sample_id: str | None = Field(default=None, min_length=1)

    @field_validator("sample_id", "semantic_group_id", "semantic_template_id")
    @classmethod
    def reject_blank_identifiers(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("benchmark identifiers must not be blank")
        return value


def fingerprint_benchmark_text(text: str) -> str:
    """Hash exact UTF-8 text without reading or normalizing any dataset file."""
    if not text:
        raise ValueError("text must not be empty")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_benchmark_specification(
    path: str | Path = DEFAULT_BENCHMARK_CONFIG_PATH,
) -> BenchmarkSpecification:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return BenchmarkSpecification.model_validate(payload)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise BenchmarkConfigurationError(
            f"Unable to load R3 benchmark config from {config_path}: {exc}"
        ) from exc


def _reject_cross_split_values(
    assignments: tuple[BenchmarkSplitAssignment, ...],
    *,
    field: Literal["exact_text_sha256", "semantic_group_id", "semantic_template_id"],
    description: str,
) -> None:
    splits_by_value: dict[str, set[BenchmarkSplit]] = defaultdict(set)
    for assignment in assignments:
        splits_by_value[getattr(assignment, field)].add(assignment.split)
    leaked = sorted(value for value, splits in splits_by_value.items() if len(splits) > 1)
    if leaked:
        raise BenchmarkLeakageError(f"{description} crosses benchmark splits: {leaked}")


def validate_split_assignments(
    records: Iterable[BenchmarkSplitAssignment],
    specification: BenchmarkSpecification,
) -> tuple[BenchmarkSplitAssignment, ...]:
    """Fail closed on deterministic text, template, semantic-group, and lineage leakage."""
    assignments = tuple(records)
    sample_ids = [record.sample_id for record in assignments]
    if len(sample_ids) != len(set(sample_ids)):
        raise BenchmarkLeakageError("benchmark sample IDs must be unique")

    if not specification.split_policy.duplicate_text_cross_split_allowed:
        _reject_cross_split_values(
            assignments,
            field="exact_text_sha256",
            description="exact text",
        )
    if specification.split_policy.semantic_group_isolation:
        _reject_cross_split_values(
            assignments,
            field="semantic_group_id",
            description="semantic group",
        )
    if not specification.leakage_policy.semantic_template_cross_split_allowed:
        _reject_cross_split_values(
            assignments,
            field="semantic_template_id",
            description="semantic template",
        )

    if not specification.split_policy.parent_sample_cross_split_allowed:
        splits_by_lineage_id: dict[str, set[BenchmarkSplit]] = defaultdict(set)
        for assignment in assignments:
            lineage_ids = {
                assignment.sample_id,
                assignment.source_sample_id,
                assignment.parent_sample_id,
            }
            for lineage_id in lineage_ids - {None}:
                splits_by_lineage_id[lineage_id].add(assignment.split)
        leaked = sorted(
            lineage_id for lineage_id, splits in splits_by_lineage_id.items() if len(splits) > 1
        )
        if leaked:
            raise BenchmarkLeakageError(
                f"canonical source or parent lineage crosses benchmark splits: {leaked}"
            )
    return assignments
