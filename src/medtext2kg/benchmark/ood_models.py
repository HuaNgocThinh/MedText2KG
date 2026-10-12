"""Typed contracts for deterministic R3 OOD and domain-shift evaluation."""

import json
from collections.abc import Iterable, Iterator
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from medtext2kg.benchmark.dataset_models import R3DatasetRecord
from medtext2kg.benchmark.difficulty import (
    BENCHMARK_ID,
    BenchmarkModelInput,
    build_benchmark_model_input,
)
from medtext2kg.ontology.r3_schema import R3_ONTOLOGY_ID
from medtext2kg.schemas.graph import GraphIR

OOD_DATASET_ID = "r3_ood_evaluation_v1"
OOD_SCHEMA_VERSION = 1
OOD_SEED = 42
TERMINOLOGY_VERSION = "r3_ood_terminology_v1"
DOMAIN_SHIFT_VERSION = "r3_domain_shift_v1"
OOD_GENERATOR_VERSION = "r3_ood_builder_v1"
DEFAULT_OOD_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "benchmarks" / "r3_ood_evaluation_v1.yaml"
)


class ShiftFamily(StrEnum):
    LEXICAL_OOD = "lexical_ood"
    DOMAIN_SHIFT = "domain_shift"


class DomainStyle(StrEnum):
    PATIENT_NARRATIVE = "patient_narrative"
    CLINICAL_NOTE = "clinical_note"
    TRIAGE_NOTE = "triage_note"
    TELEGRAPHIC_NOTE = "telegraphic_note"
    FORMAL_MEDICAL_STATEMENT = "formal_medical_statement"


class OODModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TerminologyMapping(OODModel):
    mapping_id: str = Field(min_length=1)
    source_phrase: str = Field(min_length=1)
    target_phrase: str = Field(min_length=1)
    canonical_concept: str = Field(min_length=1)
    entity_type: Literal["Disease", "Drug", "Symptom", "Test"]
    semantic_preserving: bool
    ambiguity_status: Literal["unambiguous", "ambiguous"]
    allowed_contexts: tuple[str, ...]
    version: Literal["r3_ood_terminology_v1"]


class OODProvenance(OODModel):
    source_dataset_id: Literal["r3_hard_dataset_v1"]
    source_sample_id: str = Field(min_length=1)
    generator_version: Literal["r3_ood_builder_v1"]
    operator_version: str = Field(min_length=1)
    seed: int = Field(ge=0)
    variant_index: int = Field(ge=0)
    transformations: tuple[str, ...] = Field(min_length=1)


class OODDatasetRecord(OODModel):
    sample_id: str = Field(min_length=1)
    dataset_id: Literal["r3_ood_evaluation_v1"]
    benchmark_id: Literal["r3_hard_benchmark_v1"]
    ontology_id: Literal["r3_ontology_v1"]
    schema_version: Literal[1]
    split: Literal["train", "validation"]
    text: str = Field(min_length=1)
    gold_graph: GraphIR
    parent_sample_id: str = Field(min_length=1)
    semantic_group_id: str = Field(min_length=1)
    semantic_template_id: str = Field(min_length=1)
    shift_family: ShiftFamily
    shift_type: str = Field(min_length=1)
    terminology_mapping_id: str | None = None
    domain_style: DomainStyle | None = None
    semantic_preserving: Literal[True]
    seed: int = Field(ge=0)
    operator_version: str = Field(min_length=1)
    provenance: OODProvenance

    @model_validator(mode="after")
    def validate_shift_contract(self) -> Self:
        if self.shift_family == ShiftFamily.LEXICAL_OOD:
            if self.terminology_mapping_id is None or self.domain_style is not None:
                raise ValueError("lexical OOD requires a mapping ID and no domain style")
        elif self.domain_style is None or self.terminology_mapping_id is not None:
            raise ValueError("domain shift requires a style and no terminology mapping")
        if self.provenance.seed != self.seed:
            raise ValueError("provenance seed must match record seed")
        if self.provenance.operator_version != self.operator_version:
            raise ValueError("provenance operator version must match record")
        return self

    def model_input(self) -> BenchmarkModelInput:
        return build_benchmark_model_input(self.text)


class SourcePolicy(OODModel):
    allowed_artifacts: tuple[str, str]
    allowed_splits: tuple[Literal["train"], Literal["validation"]]
    test_access_allowed: Literal[False]

    @model_validator(mode="after")
    def validate_artifacts(self) -> Self:
        expected = (
            "data/processed/r3_hard_dataset_v1/train.jsonl",
            "data/processed/r3_hard_dataset_v1/validation.jsonl",
        )
        if self.allowed_artifacts != expected:
            raise ValueError("source artifacts must be the frozen R3-03 train and validation files")
        return self


class EligibilityPolicy(OODModel):
    require_semantic_preservation: Literal[True]
    require_valid_gold: Literal[True]
    reject_unrepresented_uncertainty_or_history: Literal[True]


class TerminologyPolicy(OODModel):
    static_allowlist_only: Literal[True]
    reject_ambiguous: Literal[True]
    external_synonyms_allowed: Literal[False]


class DomainShiftPolicy(OODModel):
    styles: tuple[DomainStyle, ...]
    deterministic_rendering: Literal[True]
    reject_unsafe_rendering: Literal[True]

    @model_validator(mode="after")
    def validate_styles(self) -> Self:
        if self.styles != tuple(DomainStyle):
            raise ValueError("domain styles must use the canonical R3-04 order")
        return self


class SemanticPreservationPolicy(OODModel):
    gold_graph_must_be_equivalent: Literal[True]
    preserve_negation: Literal[True]
    new_facts_allowed: Literal[False]


class LeakagePolicy(OODModel):
    duplicate_sample_ids_allowed: Literal[False]
    duplicate_text_cross_split_allowed: Literal[False]
    parent_lineage_cross_split_allowed: Literal[False]
    semantic_group_cross_split_allowed: Literal[False]
    semantic_template_cross_split_allowed: Literal[False]


class OODTestPolicy(OODModel):
    sealed: Literal[True]
    inspection_before_final_evaluation_allowed: Literal[False]
    model_selection_allowed: Literal[False]
    hyperparameter_tuning_allowed: Literal[False]
    retraining_from_test_observations_allowed: Literal[False]


class OutputPolicy(OODModel):
    atomic_write: Literal[True]
    overwrite_by_default: Literal[False]
    deterministic_order: Literal[True]
    json_sort_keys: Literal[True]


class OODConfig(OODModel):
    dataset_id: Literal["r3_ood_evaluation_v1"]
    benchmark_id: Literal["r3_hard_benchmark_v1"]
    ontology_id: Literal["r3_ontology_v1"]
    schema_version: Literal[1]
    seed: Literal[42]
    terminology_version: Literal["r3_ood_terminology_v1"]
    domain_shift_version: Literal["r3_domain_shift_v1"]
    source_policy: SourcePolicy
    eligibility_policy: EligibilityPolicy
    terminology_policy: TerminologyPolicy
    domain_shift_policy: DomainShiftPolicy
    semantic_preservation_policy: SemanticPreservationPolicy
    leakage_policy: LeakagePolicy
    test_policy: OODTestPolicy
    output_policy: OutputPolicy

    @model_validator(mode="after")
    def validate_identity(self) -> Self:
        identity = (
            self.dataset_id,
            self.benchmark_id,
            self.ontology_id,
            self.schema_version,
            self.seed,
            self.terminology_version,
            self.domain_shift_version,
        )
        expected = (
            OOD_DATASET_ID,
            BENCHMARK_ID,
            R3_ONTOLOGY_ID,
            OOD_SCHEMA_VERSION,
            OOD_SEED,
            TERMINOLOGY_VERSION,
            DOMAIN_SHIFT_VERSION,
        )
        if identity != expected:
            raise ValueError("R3 OOD dataset identity differs from its frozen contract")
        return self


class OODGenerationFailure(OODModel):
    parent_sample_id: str
    shift_type: str
    reason: str
    category: Literal["ineligible", "not_applicable", "ambiguity", "unsafe_rendering"]


class OODAuditSummary(OODModel):
    valid: bool
    issue_count: int = Field(ge=0)
    issue_code_counts: dict[str, int]


class TerminologyCoverage(OODModel):
    eligible_replacement_count: int = Field(ge=0)
    successful_replacement_count: int = Field(ge=0)
    mapping_frequency: dict[str, int]
    unsupported_source_phrase_count: int = Field(ge=0)
    ambiguity_rejection_count: int = Field(ge=0)
    not_applicable_count: int = Field(ge=0)


class OODManifest(OODModel):
    dataset_id: Literal["r3_ood_evaluation_v1"]
    benchmark_id: Literal["r3_hard_benchmark_v1"]
    ontology_id: Literal["r3_ontology_v1"]
    schema_version: Literal[1]
    seed: Literal[42]
    source_artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    terminology_version: Literal["r3_ood_terminology_v1"]
    domain_shift_version: Literal["r3_domain_shift_v1"]
    operator_versions: dict[str, str]
    ordered_sample_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    record_count: int = Field(ge=0)
    counts_by_shift_family: dict[str, int]
    counts_by_shift_type: dict[str, int]
    generation_failure_count: int = Field(ge=0)
    terminology_coverage: TerminologyCoverage
    domain_style_coverage: dict[str, int]
    audit_result: OODAuditSummary


class OODConfigurationError(ValueError):
    pass


def load_ood_config(path: str | Path = DEFAULT_OOD_CONFIG_PATH) -> OODConfig:
    config_path = Path(path)
    try:
        return OODConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise OODConfigurationError(
            f"Unable to load R3 OOD config from {config_path}: {exc}"
        ) from exc


def canonical_json_bytes(value: BaseModel | dict) -> bytes:
    payload = (
        value.model_dump(mode="json", exclude_none=False) if isinstance(value, BaseModel) else value
    )
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def serialize_ood_records(records: Iterable[OODDatasetRecord]) -> bytes:
    return b"".join(canonical_json_bytes(record) for record in records)


def load_ood_jsonl(path: str | Path) -> Iterator[OODDatasetRecord]:
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                yield OODDatasetRecord.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(f"Invalid R3 OOD JSONL at {path}:{line_number}: {exc}") from exc


def source_record_is_eligible(record: R3DatasetRecord) -> bool:
    return record.semantic_preservation.value == "preserved"
