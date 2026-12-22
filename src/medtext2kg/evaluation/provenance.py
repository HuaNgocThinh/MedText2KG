"""Evaluation run provenance, manifest contract, and artifact verification for R5-05-06.

Implements the versioned ``r5_05_eval_manifest_v1`` (1.0.0) specification cleanly as
an additive module without altering accepted R5-05-03 Gold contracts, R5-05-04
scoring formulas, R5-05-05 error taxonomy/analysis, production GraphIR, or
historical R2/R3 comparators.

Note on checksums & reproducibility:
- SHA-256 digests in manifests are **unkeyed** integrity checks (detecting
  accidental modification or substitution), NOT keyed cryptographic authenticity.
- Provenance manifests document actual inputs, configuration, environment, and
  execution outcomes; they do **not** claim exact stochastic reproducibility for
  externally hosted or non-deterministic inference backends.
"""

from __future__ import annotations

import csv
import io
import json
import os
import platform
import re
import stat
import subprocess
from collections.abc import Collection, Iterable, Mapping
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from medtext2kg.evaluation._config_identity import (
    DEFAULT_ALLOWED_SCENARIOS,
    DEFAULT_ALLOWED_STRATA,
    build_safe_configuration_reference,
    compute_canonical_sample_set_sha256,
    compute_full_config_identity_sha256,
    compute_ontology_content_sha256,
    compute_scientific_config_sha256,
    safe_metadata_tag,
    surrogate_id,
)
from medtext2kg.evaluation.authorization import (
    _is_sealed_path,
    authorize_evaluation_dataset,
    authorize_prediction_path,
    enforce_gold_eligibility,
)
from medtext2kg.evaluation.error_aggregation import (
    AGGREGATED_ERROR_CSV_COLUMNS,
    DETAILED_ERROR_CSV_COLUMNS,
    UNAVAILABLE_DIMENSION_CSV_COLUMNS,
    ErrorAggregationReport,
)
from medtext2kg.evaluation.error_taxonomy import (
    R5_ERROR_TAXONOMY_ID,
    R5_ERROR_TAXONOMY_VERSION,
    ErrorAnalysisReport,
)
from medtext2kg.evaluation.gold_contract import (
    GOLD_CONTRACT_ID,
    GOLD_CONTRACT_VERSION,
    GoldDataset,
)
from medtext2kg.evaluation.gold_validator import validate_gold_dataset
from medtext2kg.evaluation.harness import OfflinePredictionProvider, PredictionProvider
from medtext2kg.evaluation.models import EvaluationErrorCase, EvaluationRunConfig, RunRecord
from medtext2kg.evaluation.scoring import (
    ENTITY_CATEGORIES,
    R5_EVALUATION_PROTOCOL_ID,
    R5_EVALUATION_PROTOCOL_VERSION,
    R5_SCORING_IMPLEMENTATION_VERSION,
    RELATION_CATEGORIES,
    PredictionOutcome,
    ScoringError,
)
from medtext2kg.ontology.loader import DEFAULT_ONTOLOGY_PATH, OntologyLoadError, load_ontology
from medtext2kg.ontology.models import Ontology
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.student.io import atomic_write_json, bytes_sha256, file_sha256
from medtext2kg.student.models import StudentPrediction
from medtext2kg.validation.ontology_validator import OntologyValidator

R5_EVALUATION_MANIFEST_ID = "r5_05_eval_manifest_v1"
R5_EVALUATION_MANIFEST_VERSION = "1.0.0"

SHA256_PATTERN = r"^[0-9a-f]{64}$"
GIT_COMMIT_PATTERN = r"^[0-9a-f]{40}$"
FAILURE_REASON_PATTERN = r"^[a-z0-9_]{1,64}$"

_SAFE_BRANCH_RE = re.compile(
    r"^(?:HEAD|main|(?:dev|feat|fix|docs|audit|release)/[a-z0-9._/\-]{1,100})$"
)
_SAFE_MODEL_NAME_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}(?:/[A-Za-z0-9][A-Za-z0-9._\-]{0,63})?$"
)
_SAFE_REVISION_OR_PROMPT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")
_SAFE_TRUSTED_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:\-]{0,63}$")
_SAFE_CANONICAL_LOWER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._:\-]{0,63}$")
_SAFE_SURROGATE_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}_[0-9a-f]{10}$")
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_ALL_CAPS_PHI_OR_CONST_RE = re.compile(r"^[A-Z0-9_]{6,}$")
_SENSITIVE_WORD_RE = re.compile(
    r"(?:^|[._:\-/_])(?:secret|secrets|password|passwd|api_key|apikey|client_secret|"
    r"credential|credentials|bearer|auth|authorization|token|tok|mrn|ssn|dob|phi|"
    r"private|passwd|etc|users|home)(?:$|[._:\-/])",
    re.IGNORECASE,
)
_SECRET_LIKE_PREFIXES = (
    "sk-",
    "pk-",
    "hf_",
    "ghp_",
    "gho_",
    "glpat-",
    "xoxb-",
    "xoxp-",
    "aiza",
    "akia",
    "asia",
    "bearer ",
    "token ",
    "eyj",
)
_HOST_PATH_PREFIXES = (
    "/users/",
    "/home/",
    "/var/",
    "/private/",
    "/etc/",
    "/tmp/",
    "/opt/",
    "/",
    "~/",
    "c:\\",
    "d:\\",
)


def _safe_file_bytes(path: Path, *, purpose: str) -> bytes:
    """Read one regular-file snapshot without following a symlink.

    Provenance claims are about the bytes actually consumed.  Opening through
    a descriptor (rather than hashing and parsing the path in separate opens)
    gives the verifier one immutable snapshot and prevents a registered path
    from being redirected through a symlink between authorization and read.
    """
    try:
        path_stat = path.lstat()
    except OSError as exc:
        raise ScoringError(f"{purpose} file cannot be inspected") from exc
    if stat.S_ISLNK(path_stat.st_mode) or not stat.S_ISREG(path_stat.st_mode):
        raise ScoringError(f"{purpose} must be a regular non-symlink file")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor: int | None = None
    try:
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as source:
            descriptor = None
            return source.read()
    except OSError as exc:
        raise ScoringError(f"{purpose} file could not be read safely") from exc
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass


RunLifecycleStatus = Literal["pending", "running", "completed", "incomplete", "failed"]
PredictionHealthStatus = Literal[
    "all_succeeded", "partial_prediction_failures", "all_predictions_failed", "not_evaluated"
]
ArtifactRole = Literal[
    "run_record_json",
    "error_cases_json",
    "detailed_errors_json",
    "detailed_errors_csv",
    "aggregated_errors_json",
    "aggregated_errors_csv",
    "unavailable_dimensions_json",
    "unavailable_dimensions_csv",
    "manifest_json",
    "scientific_scoring_json",
]
FailureStage = Literal[
    "none",
    "authorization",
    "dataset_validation",
    "prediction_load",
    "scoring",
    "error_analysis",
    "artifact_export",
    "manifest_finalization",
]

ALLOWED_LIFECYCLE_TRANSITIONS: dict[RunLifecycleStatus, frozenset[RunLifecycleStatus]] = {
    "pending": frozenset({"running", "failed"}),
    "running": frozenset({"completed", "incomplete", "failed"}),
    "incomplete": frozenset({"failed"}),
    "completed": frozenset(),
    "failed": frozenset(),
}

_TRACKED_ENV_PACKAGES: tuple[str, ...] = (
    "medtext2kg",
    "pydantic",
    "pyyaml",
    "fastapi",
    "numpy",
    "torch",
    "transformers",
)


def _ensure_utc(dt: datetime | None, *, field_name: str) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ScoringError(f"Manifest timestamp {field_name!r} must be timezone-aware UTC")
    return dt.astimezone(timezone.utc)


def _looks_sensitive_or_path(value: str) -> bool:
    low = value.strip().casefold()
    if any(low.startswith(prefix) for prefix in _SECRET_LIKE_PREFIXES) or re.search(
        r"(?i)(?:^|[^a-z0-9])(?:sk-|hf_|ghp_|gho_|glpat-|xoxb-|xoxp-|bearer\s+|eyj)[a-z0-9._~+/=-]+",
        value,
    ):
        return True
    if any(low.startswith(prefix) for prefix in _HOST_PATH_PREFIXES) or re.search(
        r"(?i)(?:^|[=;\s])/(?:users|home|private|var|etc|tmp|opt)/", value
    ):
        return True
    if "\\" in value or "://" in low or ".." in value:
        return True
    if _ALL_CAPS_PHI_OR_CONST_RE.match(value.strip()):
        return True
    return bool(_SENSITIVE_WORD_RE.search(low))


def _sanitize_with_grammar(
    value: str | None,
    *,
    kind: str,
    pattern: re.Pattern[str],
    allow_empty_none: bool = True,
) -> str | None:
    if value is None:
        return None if allow_empty_none else surrogate_id(kind, "")
    stripped = value.strip()
    if not stripped:
        return None if allow_empty_none else surrogate_id(kind, value)
    if (
        stripped.isascii()
        and len(stripped) <= 128
        and pattern.match(stripped)
        and not _looks_sensitive_or_path(stripped)
    ):
        return stripped
    return surrogate_id(kind, value)


def _sanitize_model_name(value: str) -> str:
    res = _sanitize_with_grammar(
        value, kind="model_name", pattern=_SAFE_MODEL_NAME_RE, allow_empty_none=False
    )
    assert res is not None
    return res


def _sanitize_revision_or_prompt(value: str | None, *, kind: str) -> str | None:
    return _sanitize_with_grammar(
        value, kind=kind, pattern=_SAFE_REVISION_OR_PROMPT_RE, allow_empty_none=True
    )


def _sanitize_trusted_identifier(
    value: str | None,
    *,
    kind: str,
    allow_empty_none: bool = True,
    canonical_lower_only: bool = True,
) -> str | None:
    pattern = _SAFE_CANONICAL_LOWER_ID_RE if canonical_lower_only else _SAFE_TRUSTED_ID_RE
    return _sanitize_with_grammar(
        value, kind=kind, pattern=pattern, allow_empty_none=allow_empty_none
    )


def _sanitize_git_branch(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if (
        stripped.isascii()
        and _SAFE_BRANCH_RE.match(stripped)
        and ".." not in stripped
        and not (stripped != "HEAD" and _looks_sensitive_or_path(stripped))
    ):
        return stripped
    return surrogate_id("branch", value)


def _safe_input_file_ref(path: Path | None, *, repo_root: Path | None = None) -> str | None:
    """Return a repo-relative ref or safe external label without leaking host directory trees."""
    if path is None:
        return None
    if _is_sealed_path(path):
        raise ScoringError("Sealed path cannot be referenced in evaluation provenance")
    root = (repo_root or Path.cwd()).resolve()
    resolved = path.resolve()
    if _is_sealed_path(resolved):
        raise ScoringError("Sealed resolved path cannot be referenced in evaluation provenance")
    if resolved.is_relative_to(root):
        return resolved.relative_to(root).as_posix()
    safe_name = _sanitize_trusted_identifier(
        path.name, kind="input_file", allow_empty_none=False, canonical_lower_only=False
    )
    return f"external_authorized:{safe_name}"


def validate_safe_relative_artifact_path(raw_path: str) -> str:
    """Enforce strictly safe relative normalized paths without traversal or sealed names."""
    if not raw_path or "\x00" in raw_path or "\\" in raw_path:
        raise ScoringError("Invalid or empty artifact path in manifest")
    if raw_path.startswith("/") or (len(raw_path) >= 2 and raw_path[1] == ":"):
        raise ScoringError("Absolute artifact paths are prohibited in evaluation manifests")
    parts = raw_path.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ScoringError("Path traversal segments are prohibited in evaluation manifests")
    path_obj = Path(*parts)
    if _is_sealed_path(path_obj):
        raise ScoringError("Sealed path indicators are prohibited in artifact references")
    return path_obj.as_posix()


def to_safe_relative_artifact_path(path: Path, *, base_dir: Path) -> str:
    """Resolve artifact safely within base_dir, rejecting symlink escapes and sealed paths."""
    if _is_sealed_path(path):
        raise ScoringError("Sealed artifact path cannot be recorded in manifest")
    base_root = base_dir.resolve()
    raw_candidate = path if path.is_absolute() else (base_dir / path)
    if _is_sealed_path(raw_candidate):
        raise ScoringError("Sealed artifact path cannot be recorded in manifest")
    resolved = raw_candidate.resolve()
    if _is_sealed_path(resolved):
        raise ScoringError("Sealed symlink target cannot be recorded in manifest")
    if not resolved.is_relative_to(base_root):
        raise ScoringError("Artifact path escapes base directory boundary")
    rel = resolved.relative_to(base_root).as_posix()
    return validate_safe_relative_artifact_path(rel)


def _normalize_failure_reason(code: str | None) -> str | None:
    if code is None:
        return None
    raw = code.strip()
    # Preserve the compact, non-sensitive reason vocabulary used by existing
    # callers.  Arbitrary provider text (which may contain a key, path, or PHI)
    # is represented by an opaque deterministic code instead of being copied
    # into a manifest.
    if _looks_sensitive_or_path(raw):
        return surrogate_id("failure", raw)
    norm = re.sub(r"[^a-z0-9_]+", "_", raw.casefold()).strip("_")[:64]
    return norm or "unspecified_failure"


def _safe_run_id_for_report(value: str | None) -> str:
    if (
        value
        and value.isascii()
        and _SAFE_RUN_ID_RE.fullmatch(value)
        and not _looks_sensitive_or_path(value)
    ):
        return value
    return surrogate_id("run", value or "invalid_manifest")


class SourceProvenance(BaseModel):
    """Git repository commit, branch, and dirty state captured at run start."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    git_commit: str | None = Field(default=None, pattern=GIT_COMMIT_PATTERN)
    git_branch: str | None = None
    is_detached_head: bool | None = None
    is_dirty: bool | None = None
    availability_status: Literal["available", "unavailable"]
    limitation_note: str | None = None


class PreRunDatasetBinding(BaseModel):
    """Pre-run bound dataset identity captured before harness execution."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    contract_id: str = Field(min_length=1)
    contract_version: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    split: Literal["train", "validation", "test"]
    eligibility: str = Field(min_length=1)
    binding_mode: Literal[
        "authorized_file_bytes",
        "validated_in_memory_only",
        "unavailable_restricted",
        "retrospective_unverified",
    ]
    authorization_status: Literal[
        "authorized_registry", "contract_validated_in_memory", "rejected_sealed"
    ]
    dataset_file_ref: str | None = None
    dataset_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    checksum_status: Literal[
        "verified_file",
        "unavailable_in_memory_only",
        "unavailable_restricted",
        "unavailable_retrospective",
    ]
    original_sample_count: int = Field(ge=0)
    original_sample_set_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    approved_lineage_ids: tuple[str, ...] = ()
    limitation_note: str | None = None


class DatasetProvenance(BaseModel):
    """Dataset identity, safe checksum binding, and actual evaluated sample-set digest."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    contract_id: str = Field(min_length=1)
    contract_version: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    split: Literal["train", "validation", "test"]
    eligibility: str = Field(min_length=1)
    binding_mode: Literal[
        "authorized_file_bytes",
        "validated_in_memory_only",
        "unavailable_restricted",
        "retrospective_unverified",
    ]
    authorization_status: Literal[
        "authorized_registry", "contract_validated_in_memory", "rejected_sealed"
    ]
    dataset_file_ref: str | None = None
    dataset_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    checksum_status: Literal[
        "verified_file",
        "unavailable_in_memory_only",
        "unavailable_restricted",
        "unavailable_retrospective",
    ]
    original_sample_count: int = Field(ge=0)
    expected_selected_sample_count: int = Field(ge=0)
    evaluated_sample_count: int = Field(ge=0)
    prediction_covered_count: int = Field(ge=0)
    is_subset: bool
    filter_criteria: dict[str, bool] = Field(default_factory=dict)
    canonical_selected_sample_set_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    sample_set_ordering_semantics: Literal["sorted_canonical_set_sha256"] = (
        "sorted_canonical_set_sha256"
    )
    config_subset_ref: str | None = None
    limitation_note: str | None = None


class PredictionInputProvenance(BaseModel):
    """Explicit prediction source provenance distinguishing scoring vs model inference."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    provider_kind: Literal[
        "offline_file", "mock", "safe_extractor", "retrospective_run_record", "unknown"
    ]
    provenance_scope: Literal[
        "scoring_input_only",
        "mock_synthetic",
        "offline_extractor",
        "retrospective_only",
        "unknown",
    ]
    input_ref: str | None = None
    authorization_status: Literal[
        "authorized_registry", "not_file_backed", "rejected_sealed", "unregistered"
    ]
    prediction_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    checksum_status: Literal[
        "verified_file",
        "not_applicable_in_memory",
        "unavailable_restricted",
        "unavailable_retrospective",
        "unavailable_unverified",
    ]
    inference_provenance_available: bool = False
    inference_run_id: str | None = None
    inference_manifest_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    limitation_note: str | None = None


class ModelProvenance(BaseModel):
    """Model, prompt, and optional adapter/index provenance without fabricating revisions."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    model_name: str = Field(min_length=1)
    model_revision: str | None = None
    model_revision_status: Literal["provided", "unavailable"]
    prompt_version: str | None = None
    prompt_status: Literal["provided", "unavailable"]
    adapter_id: str | None = None
    adapter_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    tokenizer_revision: str | None = None
    index_identity: str | None = None

    @model_validator(mode="after")
    def validate_manifest_safe_identifiers(self) -> Self:
        """Do not allow callers to construct a manifest with unsanitized IDs.

        Collectors sanitize values before constructing this model, but public
        Pydantic models can also be instantiated directly.  Enforcing the same
        grammar at the boundary prevents a later ``model_dump_json`` path from
        becoming a privacy bypass.
        """
        if (
            not self.model_name.isascii()
            or not _SAFE_MODEL_NAME_RE.fullmatch(self.model_name)
            or _looks_sensitive_or_path(self.model_name)
        ):
            raise ValueError("model_name is not a manifest-safe identifier")
        for value, pattern, label in (
            (self.model_revision, _SAFE_REVISION_OR_PROMPT_RE, "model_revision"),
            (self.prompt_version, _SAFE_REVISION_OR_PROMPT_RE, "prompt_version"),
        ):
            if value is not None and (
                not value.isascii()
                or not pattern.fullmatch(value)
                or _looks_sensitive_or_path(value)
            ):
                raise ValueError(f"{label} is not a manifest-safe identifier")
        for value, label in (
            (self.adapter_id, "adapter_id"),
            (self.tokenizer_revision, "tokenizer_revision"),
            (self.index_identity, "index_identity"),
        ):
            if value is not None and (
                not value.isascii()
                or not (_SAFE_TRUSTED_ID_RE.fullmatch(value) or _SAFE_SURROGATE_RE.fullmatch(value))
                or _looks_sensitive_or_path(value)
            ):
                raise ValueError(f"{label} is not a manifest-safe identifier")
        return self


class OntologyProvenance(BaseModel):
    """Runtime ontology version and structured content digest from active validator/ontology."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    ontology_version: str = Field(min_length=1)
    ontology_content_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    provenance_source: Literal[
        "runtime_validator_instance", "runtime_ontology_object", "retrospective_unavailable"
    ]
    file_binding_status: Literal[
        "verified_file_match",
        "runtime_instance_only",
        "runtime_differs_from_default_file",
        "unavailable",
    ]
    ontology_file_ref: str | None = None
    ontology_file_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    validator_class: str = "OntologyValidator"
    allowed_entity_types: tuple[str, ...] = ENTITY_CATEGORIES
    allowed_relation_types: tuple[str, ...] = RELATION_CATEGORIES
    limitation_note: str | None = None


class ProtocolProvenance(BaseModel):
    """Protocol, scorer, Gold contract, and error taxonomy contract versions."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    protocol_id: str = R5_EVALUATION_PROTOCOL_ID
    protocol_version: str = R5_EVALUATION_PROTOCOL_VERSION
    protocol_status: Literal["DRAFT_PENDING_OWNER_APPROVAL"] = "DRAFT_PENDING_OWNER_APPROVAL"
    scoring_version: str = R5_SCORING_IMPLEMENTATION_VERSION
    gold_contract_id: str = GOLD_CONTRACT_ID
    gold_contract_version: str = GOLD_CONTRACT_VERSION
    error_taxonomy_id: str | None = None
    error_taxonomy_version: str | None = None
    sealed_execution_permitted: Literal[False] = False


class ConfigurationProvenance(BaseModel):
    """Credential-free scientific configuration identity aligned safely with R5-05-05."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    configuration_reference: str = Field(min_length=1)
    scientific_config_sha256: str = Field(pattern=SHA256_PATTERN)
    full_config_identity_sha256: str = Field(pattern=SHA256_PATTERN)
    credential_keys_filtered: Literal[True] = True
    scenario: str | None = None
    stratum: str | None = None
    config_created_at: datetime | None = None

    @model_validator(mode="after")
    def validate_safe_reference(self) -> Self:
        reference = self.configuration_reference
        if (
            not reference.isascii()
            or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in reference)
            or _looks_sensitive_or_path(reference)
        ):
            raise ValueError("configuration_reference is not manifest-safe")
        for value, label in ((self.scenario, "scenario"), (self.stratum, "stratum")):
            if value is not None and (
                not value.isascii()
                or not (_SAFE_TRUSTED_ID_RE.fullmatch(value) or _SAFE_SURROGATE_RE.fullmatch(value))
                or _looks_sensitive_or_path(value)
            ):
                raise ValueError(f"{label} is not a manifest-safe identifier")
        return self


class EnvironmentProvenance(BaseModel):
    """Sanitized evaluation runtime environment and dependency lock identity."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    environment_scope: Literal["evaluation_scoring_runtime", "retrospective_unavailable"]
    python_version: str | None = None
    platform_system: str | None = None
    platform_release: str | None = None
    machine: str | None = None
    package_versions: dict[str, str | None] = Field(default_factory=dict)
    uv_lock_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    uv_lock_status: Literal["available", "unavailable"]
    limitation_note: str | None = None


class RunLifecycleMetadata(BaseModel):
    """Strict separation of run completion lifecycle from per-sample prediction health."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    status: RunLifecycleStatus
    prediction_health: PredictionHealthStatus
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_seconds: float | None = Field(default=None, ge=0.0)
    timestamp_status: Literal[
        "live_captured", "retrospective_executed_at_only", "failed_before_completion"
    ]
    expected_sample_count: int = Field(ge=0)
    scored_sample_count: int = Field(ge=0)
    prediction_covered_count: int = Field(ge=0)
    missing_prediction_count: int = Field(ge=0)
    generation_success_count: int = Field(ge=0)
    parse_success_count: int = Field(ge=0)
    ontology_valid_count: int = Field(ge=0)
    failed_inference_count: int = Field(ge=0)
    generation_failure_count: int = Field(ge=0)
    malformed_json_count: int = Field(ge=0)
    schema_failure_count: int = Field(ge=0)
    ontology_invalid_count: int = Field(ge=0)
    incomplete_report_flag: bool
    failure_stage: FailureStage = "none"
    failure_reason_code: str | None = Field(default=None, pattern=FAILURE_REASON_PATTERN)
    status_notes: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_lifecycle_invariants(self) -> Self:
        _ensure_utc(self.started_at, field_name="started_at")
        _ensure_utc(self.completed_at, field_name="completed_at")
        if self.started_at is not None and self.completed_at is not None:
            if self.completed_at < self.started_at:
                raise ValueError("completed_at cannot precede started_at")
        if self.scored_sample_count > self.expected_sample_count:
            raise ValueError("scored_sample_count cannot exceed expected_sample_count")
        if self.missing_prediction_count > self.scored_sample_count:
            raise ValueError("missing_prediction_count cannot exceed scored_sample_count")
        if (
            self.prediction_covered_count
            != self.scored_sample_count - self.missing_prediction_count
        ):
            raise ValueError(
                "prediction_covered_count must equal scored_sample_count - missing_prediction_count"
            )
        if self.generation_success_count > self.scored_sample_count:
            raise ValueError("generation_success_count cannot exceed scored_sample_count")
        if self.parse_success_count > self.scored_sample_count:
            raise ValueError("parse_success_count cannot exceed scored_sample_count")
        if self.ontology_valid_count > self.parse_success_count:
            raise ValueError("ontology_valid_count cannot exceed parse_success_count")
        if self.status == "completed" and (
            self.expected_sample_count <= 0
            or self.scored_sample_count < self.expected_sample_count
            or self.missing_prediction_count > 0
            or self.incomplete_report_flag
        ):
            raise ValueError(
                "completed lifecycle requires full expected coverage with zero missing predictions"
            )
        if self.status == "failed" and (
            self.failure_stage == "none" or self.failure_reason_code is None
        ):
            raise ValueError("failed lifecycle requires failure_stage and failure_reason_code")
        return self


class MetricsSummaryProvenance(BaseModel):
    """Headline evaluation metrics and optional error-analysis summary linked to the run."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    generation_success_rate: float = Field(ge=0.0, le=1.0)
    parse_success_rate: float = Field(ge=0.0, le=1.0)
    ontology_valid_rate: float = Field(ge=0.0, le=1.0)
    ontology_valid_given_parse: float | None = Field(default=None, ge=0.0, le=1.0)
    successful_coverage: float = Field(ge=0.0, le=1.0)
    macro_f1_strict_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    macro_f1_conditional_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    micro_metrics_summary: dict[str, float | None] = Field(default_factory=dict)
    error_analysis_id: str | None = None
    unique_incident_count: int | None = Field(default=None, ge=0)
    confirmed_incident_count: int | None = Field(default=None, ge=0)
    unverifiable_incident_count: int | None = Field(default=None, ge=0)


class ManifestArtifactReference(BaseModel):
    """Safe artifact pointer with unkeyed SHA-256 integrity digest and required role status."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    artifact_role: ArtifactRole
    artifact_path: str = Field(min_length=1)
    format: Literal["json", "csv", "jsonl"]
    required_for_mode: bool = True
    sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    size_bytes: int | None = Field(default=None, ge=0)
    integrity_status: Literal["recorded_present", "missing", "checksum_mismatch", "not_written"]

    @model_validator(mode="after")
    def validate_path(self) -> Self:
        normalized = validate_safe_relative_artifact_path(self.artifact_path)
        if normalized != self.artifact_path:
            raise ValueError(f"artifact_path must be normalized relative POSIX: {normalized!r}")
        if self.integrity_status == "recorded_present" and (
            self.sha256 is None or self.size_bytes is None
        ):
            raise ValueError("recorded_present artifact requires both sha256 and size_bytes")
        return self


class PreRunProvenanceContext(BaseModel):
    """Immutable pre-execution snapshot bound to actual evaluation inputs before run."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    run_id: str = Field(min_length=1)
    started_at: datetime
    source: SourceProvenance
    dataset_binding: PreRunDatasetBinding
    prediction_input: PredictionInputProvenance
    model: ModelProvenance
    ontology: OntologyProvenance
    configuration: ConfigurationProvenance
    environment: EnvironmentProvenance
    retrospective: Literal[False] = False

    @model_validator(mode="after")
    def validate_utc(self) -> Self:
        _ensure_utc(self.started_at, field_name="started_at")
        return self


ExecutionMode = Literal["in_memory_no_artifacts", "archived_artifacts"]


class EvaluationManifest(BaseModel):
    """Complete immutable R5-05-06 evaluation run provenance & reproducibility manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    manifest_id: Literal["r5_05_eval_manifest_v1"] = R5_EVALUATION_MANIFEST_ID
    manifest_version: Literal["1.0.0"] = R5_EVALUATION_MANIFEST_VERSION
    run_id: str = Field(min_length=1)
    retrospective: bool = False
    execution_mode: ExecutionMode = "in_memory_no_artifacts"
    reproducibility_note: str = (
        "Unkeyed SHA-256 digests establish artifact integrity only and do not guarantee "
        "bit-identical stochastic reproducibility of externally hosted models."
    )
    source: SourceProvenance
    dataset: DatasetProvenance
    prediction_input: PredictionInputProvenance
    model: ModelProvenance
    ontology: OntologyProvenance
    protocol_contracts: ProtocolProvenance
    configuration: ConfigurationProvenance
    environment: EnvironmentProvenance
    lifecycle: RunLifecycleMetadata
    metrics: MetricsSummaryProvenance | None = None
    artifacts: list[ManifestArtifactReference] = Field(default_factory=list)
    provenance_limitations: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_cross_field_consistency(self) -> Self:
        roles = [art.artifact_role for art in self.artifacts]
        if len(roles) != len(set(roles)):
            raise ValueError("Manifest artifacts cannot contain duplicate artifact_role entries")
        paths = [art.artifact_path for art in self.artifacts]
        if len(paths) != len(set(paths)):
            raise ValueError("Manifest artifacts cannot contain duplicate artifact_path entries")
        if (
            self.dataset.expected_selected_sample_count != self.lifecycle.expected_sample_count
            or self.dataset.evaluated_sample_count != self.lifecycle.scored_sample_count
            or self.dataset.prediction_covered_count != self.lifecycle.prediction_covered_count
        ):
            raise ValueError("Dataset sample counts must agree identically with lifecycle counts")
        expected_inf = f"inf={self.configuration.scientific_config_sha256[:12]}"
        if expected_inf not in self.configuration.configuration_reference:
            raise ValueError(
                "configuration_reference must match scientific_config_sha256[:12] prefix"
            )
        expected_head = (
            f"model={self.model.model_name};"
            f"rev={self.model.model_revision or 'none'};"
            f"prompt={self.model.prompt_version or 'none'};"
        )
        if not self.configuration.configuration_reference.startswith(expected_head):
            raise ValueError(
                "configuration_reference model/revision/prompt must match sanitized ModelProvenance"
            )
        if self.execution_mode == "in_memory_no_artifacts":
            if self.artifacts:
                raise ValueError(
                    "in_memory_no_artifacts manifest cannot contain archived artifacts"
                )
        else:
            role_map = {art.artifact_role: art for art in self.artifacts}
            if self.lifecycle.status == "completed":
                rr_art = role_map.get("run_record_json")
                if rr_art is None:
                    raise ValueError(
                        "completed archived manifest requires a run_record_json artifact entry"
                    )
                if not rr_art.required_for_mode or rr_art.integrity_status != "recorded_present":
                    raise ValueError(
                        "completed archived manifest requires recorded_present run_record_json"
                    )
        if self.lifecycle.status == "completed":
            if self.metrics is None:
                raise ValueError("completed manifest requires populated metrics summary")
            for art in self.artifacts:
                if art.required_for_mode and art.integrity_status != "recorded_present":
                    raise ValueError(
                        f"completed manifest cannot leave required artifact {art.artifact_role!r} "
                        f"in state {art.integrity_status!r}"
                    )
        return self


ArtifactCheckStatus = Literal[
    "verified",
    "missing",
    "checksum_mismatch",
    "semantic_mismatch",
    "not_written",
    "unsafe_path",
]


class ArtifactCheckResult(BaseModel):
    """Per-artifact verification result across safety, bytes, and semantic identity."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    artifact_role: ArtifactRole
    artifact_path: str
    status: ArtifactCheckStatus
    expected_sha256: str | None = None
    actual_sha256: str | None = None
    detail: str = Field(min_length=1)


class ManifestVerificationReport(BaseModel):
    """Aggregated structural, byte-integrity, and semantic-identity verification result."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    manifest_run_id: str
    passed: bool
    structural_valid: bool
    artifacts_checked: int = Field(ge=0)
    results: list[ArtifactCheckResult] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


def validate_lifecycle_transition(current: RunLifecycleStatus, target: RunLifecycleStatus) -> None:
    """Enforce valid lifecycle transitions without undocumented backward jumps."""
    if target not in ALLOWED_LIFECYCLE_TRANSITIONS[current]:
        raise ScoringError(f"Illegal lifecycle transition from {current!r} to {target!r}")


def collect_source_provenance(repo_root: Path | None = None) -> SourceProvenance:
    """Capture Git commit, branch, detached HEAD, and dirty state without mutating Git."""
    cwd = str(repo_root or Path.cwd())
    try:
        head_res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        commit_sha = head_res.stdout.strip().lower()
        if not re.match(GIT_COMMIT_PATTERN, commit_sha):
            return SourceProvenance(
                availability_status="unavailable",
                limitation_note="Git HEAD commit SHA could not be verified.",
            )
        branch_res = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        raw_branch = branch_res.stdout.strip()
        is_detached = raw_branch == "HEAD"
        safe_branch = "HEAD" if is_detached else _sanitize_git_branch(raw_branch)

        status_res = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        is_dirty = bool(status_res.stdout.strip())
        note = (
            "Working tree contained uncommitted modifications at run start." if is_dirty else None
        )
        return SourceProvenance(
            git_commit=commit_sha,
            git_branch=safe_branch,
            is_detached_head=is_detached,
            is_dirty=is_dirty,
            availability_status="available",
            limitation_note=note,
        )
    except (OSError, subprocess.SubprocessError):
        return SourceProvenance(
            availability_status="unavailable",
            limitation_note="Git repository metadata unavailable in current execution environment.",
        )


def collect_environment_provenance(
    *,
    repo_root: Path | None = None,
    lockfile_path: Path | None = None,
) -> EnvironmentProvenance:
    """Collect sanitized evaluation runtime versions and uv.lock SHA-256 without env dumps."""
    packages: dict[str, str | None] = {}
    for pkg in _TRACKED_ENV_PACKAGES:
        try:
            packages[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            packages[pkg] = None

    candidate_lock = lockfile_path or ((repo_root or Path.cwd()) / "uv.lock")
    lock_sha: str | None = None
    lock_status: Literal["available", "unavailable"] = "unavailable"
    if candidate_lock.is_file() and not _is_sealed_path(candidate_lock):
        lock_sha = file_sha256(candidate_lock)
        lock_status = "available"

    return EnvironmentProvenance(
        environment_scope="evaluation_scoring_runtime",
        python_version=platform.python_version(),
        platform_system=platform.system(),
        platform_release=platform.release(),
        machine=platform.machine(),
        package_versions=packages,
        uv_lock_sha256=lock_sha,
        uv_lock_status=lock_status,
        limitation_note=(
            "Environment describes offline scoring runtime only, not prior inference runtime."
        ),
    )


def collect_ontology_provenance(
    *,
    ontology: Ontology | None = None,
    validator: OntologyValidator | None = None,
    ontology_path: Path | str | None = None,
    repo_root: Path | None = None,
) -> OntologyProvenance:
    """Collect ontology identity directly from the active runtime Ontology/OntologyValidator."""
    runtime_ontology = (
        validator.ontology
        if validator is not None
        else (ontology if ontology is not None else OntologyValidator().ontology)
    )
    provenance_src: Literal["runtime_validator_instance", "runtime_ontology_object"] = (
        "runtime_ontology_object"
        if validator is None and ontology is not None
        else "runtime_validator_instance"
    )
    content_hash = compute_ontology_content_sha256(runtime_ontology.model_dump(mode="json"))
    ent_types = tuple(e.name for e in runtime_ontology.entity_types)
    rel_types = tuple(r.name for r in runtime_ontology.relation_types)

    file_ref: str | None = None
    file_hash: str | None = None
    limitation: str | None = None
    binding_status: Literal[
        "verified_file_match",
        "runtime_instance_only",
        "runtime_differs_from_default_file",
    ] = "runtime_instance_only"

    if ontology_path is not None:
        ont_path = Path(ontology_path)
        if _is_sealed_path(ont_path):
            raise ScoringError("Sealed ontology path is prohibited")
        try:
            disk_ontology = load_ontology(ont_path)
        except OntologyLoadError as exc:
            raise ScoringError("Failed to verify declared ontology file") from exc
        if disk_ontology.model_dump(mode="json") != runtime_ontology.model_dump(mode="json"):
            raise ScoringError(
                "Runtime Ontology instance differs from declared ontology_path content"
            )
        file_ref = _safe_input_file_ref(ont_path, repo_root=repo_root)
        file_hash = file_sha256(ont_path)
        binding_status = "verified_file_match"
    elif DEFAULT_ONTOLOGY_PATH.is_file():
        try:
            default_ont = load_ontology(DEFAULT_ONTOLOGY_PATH)
        except OntologyLoadError:
            default_ont = None
        if default_ont is not None and (
            default_ont.model_dump(mode="json") == runtime_ontology.model_dump(mode="json")
        ):
            file_ref = _safe_input_file_ref(DEFAULT_ONTOLOGY_PATH, repo_root=repo_root)
            file_hash = file_sha256(DEFAULT_ONTOLOGY_PATH)
            binding_status = "verified_file_match"
        else:
            binding_status = "runtime_differs_from_default_file"
            limitation = (
                "Runtime ontology differs from default configs/ontology.yaml; "
                "file-level hash omitted to avoid attributing default file bytes."
            )
    else:
        limitation = "No bound ontology file verified; provenance reflects runtime object only."

    return OntologyProvenance(
        ontology_version=runtime_ontology.version,
        ontology_content_sha256=content_hash,
        provenance_source=provenance_src,
        file_binding_status=binding_status,
        ontology_file_ref=file_ref,
        ontology_file_sha256=file_hash,
        validator_class=type(validator).__name__ if validator is not None else "OntologyValidator",
        allowed_entity_types=ent_types,
        allowed_relation_types=rel_types,
        limitation_note=limitation,
    )


def load_authorized_gold_dataset_with_provenance(
    dataset_path: Path | str,
    *,
    allow_sealed: bool = False,
    external_metadata_path: Path | str | None = None,
    repo_root: Path | None = None,
) -> tuple[GoldDataset, PreRunDatasetBinding]:
    """Authorize path before reading, bind SHA-256 to exact loaded bytes, and validate Gold."""
    path = Path(dataset_path)
    gold_auth = authorize_evaluation_dataset(
        path, allow_sealed=allow_sealed, external_metadata_path=external_metadata_path
    )
    if not path.is_file():
        raise ScoringError("Authorized Gold dataset file does not exist")
    raw_bytes = _safe_file_bytes(path, purpose="Authorized Gold dataset")
    exact_sha256 = bytes_sha256(raw_bytes)
    try:
        gold_raw = json.loads(raw_bytes.decode("utf-8"))
        gold_dataset = GoldDataset.model_validate(gold_raw)
    except Exception as exc:
        raise ScoringError("Failed to parse authorized Gold dataset payload") from exc

    enforce_gold_eligibility(
        gold_dataset.eligibility, gold_dataset.contract_id, gold_dataset.contract_version
    )
    if gold_dataset.eligibility != gold_auth.eligibility:
        raise ScoringError("Loaded Gold eligibility mismatches authorized registry entry")
    if gold_auth.dataset_id is not None and gold_dataset.dataset_id != gold_auth.dataset_id:
        raise ScoringError("Loaded Gold dataset_id mismatches authorized registry entry")
    if (
        gold_auth.dataset_version is not None
        and gold_dataset.dataset_version != gold_auth.dataset_version
    ):
        raise ScoringError("Loaded Gold dataset_version mismatches authorized registry entry")

    validation = validate_gold_dataset(gold_dataset)
    if not validation.is_valid:
        raise ScoringError("Gold dataset contract validation failed")

    binding = PreRunDatasetBinding(
        contract_id=gold_dataset.contract_id,
        contract_version=gold_dataset.contract_version,
        dataset_id=gold_dataset.dataset_id,
        dataset_version=gold_dataset.dataset_version,
        split=gold_dataset.split,
        eligibility=gold_dataset.eligibility,
        binding_mode="authorized_file_bytes",
        authorization_status="authorized_registry",
        dataset_file_ref=_safe_input_file_ref(path, repo_root=repo_root),
        dataset_sha256=exact_sha256,
        checksum_status="verified_file",
        original_sample_count=len(gold_dataset.records),
        original_sample_set_sha256=compute_canonical_sample_set_sha256(
            [rec.sample_id for rec in gold_dataset.records]
        ),
        approved_lineage_ids=tuple(
            sorted({rec.lineage_parent_id for rec in gold_dataset.records if rec.lineage_parent_id})
        ),
    )
    return gold_dataset, binding


def collect_dataset_provenance(
    gold_dataset: GoldDataset,
    *,
    dataset_path: Path | str | None = None,
    external_metadata_path: Path | str | None = None,
    repo_root: Path | None = None,
) -> PreRunDatasetBinding:
    """Bind dataset provenance safely to verified file bytes or validated in-memory dataset."""
    enforce_gold_eligibility(
        gold_dataset.eligibility, gold_dataset.contract_id, gold_dataset.contract_version
    )
    validation = validate_gold_dataset(gold_dataset)
    if not validation.is_valid:
        raise ScoringError("Gold dataset contract validation failed")

    base_sample_sha = compute_canonical_sample_set_sha256(
        [rec.sample_id for rec in gold_dataset.records]
    )
    lineage_ids = tuple(
        sorted({rec.lineage_parent_id for rec in gold_dataset.records if rec.lineage_parent_id})
    )

    if dataset_path is None:
        return PreRunDatasetBinding(
            contract_id=gold_dataset.contract_id,
            contract_version=gold_dataset.contract_version,
            dataset_id=gold_dataset.dataset_id,
            dataset_version=gold_dataset.dataset_version,
            split=gold_dataset.split,
            eligibility=gold_dataset.eligibility,
            binding_mode="validated_in_memory_only",
            authorization_status="contract_validated_in_memory",
            dataset_file_ref=None,
            dataset_sha256=None,
            checksum_status="unavailable_in_memory_only",
            original_sample_count=len(gold_dataset.records),
            original_sample_set_sha256=base_sample_sha,
            approved_lineage_ids=lineage_ids,
            limitation_note=(
                "Evaluated GoldDataset supplied in memory only; file byte checksum not applicable."
            ),
        )

    loaded_ds, file_binding = load_authorized_gold_dataset_with_provenance(
        dataset_path,
        external_metadata_path=external_metadata_path,
        repo_root=repo_root,
    )
    if loaded_ds.model_dump(mode="json") != gold_dataset.model_dump(mode="json"):
        raise ScoringError(
            "Dataset content mismatch: supplied in-memory GoldDataset does not match authorized "
            "file bytes"
        )
    return file_binding


def _parse_prediction_bytes(raw_bytes: bytes, *, suffix: str) -> list[StudentPrediction | GraphIR]:
    """Parse authorized prediction payload strictly from the bound byte snapshot."""
    text = raw_bytes.decode("utf-8")
    if suffix.lower() == ".json":
        payload = json.loads(text)
        rows = payload if isinstance(payload, list) else [payload]
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    result: list[StudentPrediction | GraphIR] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Prediction row must be a JSON object")
        if "status" in row:
            result.append(StudentPrediction.model_validate(row))
        else:
            result.append(GraphIR.model_validate(row))
    return result


def load_offline_predictions_with_provenance(
    prediction_path: Path | str,
    *,
    expected_dataset_id: str | None = None,
    inference_run_id: str | None = None,
    inference_manifest_sha256: str | None = None,
    repo_root: Path | None = None,
) -> tuple[OfflinePredictionProvider, PredictionInputProvenance]:
    """Authorize path first, read one byte snapshot, hash it, and parse that exact snapshot."""
    path = Path(prediction_path)
    authorize_prediction_path(path, expected_dataset_id=expected_dataset_id)
    if not path.is_file():
        raise ScoringError("Authorized prediction artifact file does not exist")
    raw_bytes = _safe_file_bytes(path, purpose="Authorized prediction artifact")
    pred_sha = bytes_sha256(raw_bytes)
    try:
        parsed_records = _parse_prediction_bytes(raw_bytes, suffix=path.suffix)
    except Exception as exc:
        raise ScoringError("Failed to parse authorized prediction snapshot") from exc
    provider = OfflinePredictionProvider(parsed_records)
    # Private binding metadata intentionally lives on the provider instance,
    # not in the public harness model.  It lets capture_pre_run_provenance
    # reject pairing a verified digest with a different in-memory provider.
    provider._bound_prediction_sha256 = pred_sha  # type: ignore[attr-defined]
    provider._bound_prediction_snapshot = tuple(parsed_records)  # type: ignore[attr-defined]
    prov = PredictionInputProvenance(
        provider_kind="offline_file",
        provenance_scope="scoring_input_only",
        input_ref=_safe_input_file_ref(path, repo_root=repo_root),
        authorization_status="authorized_registry",
        prediction_sha256=pred_sha,
        checksum_status="verified_file",
        inference_provenance_available=(
            inference_run_id is not None or inference_manifest_sha256 is not None
        ),
        inference_run_id=_sanitize_trusted_identifier(inference_run_id, kind="inf_run"),
        inference_manifest_sha256=inference_manifest_sha256,
        limitation_note=(
            None
            if (inference_run_id or inference_manifest_sha256)
            else "Prediction provenance covers authorized offline input snapshot only; "
            "upstream inference environment metadata unavailable."
        ),
    )
    return provider, prov


def collect_prediction_input_provenance(
    provider: PredictionProvider | None = None,
    *,
    prediction_path: Path | str | None = None,
    expected_dataset_id: str | None = None,
    inference_run_id: str | None = None,
    inference_manifest_sha256: str | None = None,
    repo_root: Path | None = None,
) -> PredictionInputProvenance:
    """Capture prediction input identity honestly without claiming verified_file on lazy paths."""
    if isinstance(provider, OfflinePredictionProvider) or prediction_path is not None:
        raw_path_str = (
            str(prediction_path)
            if prediction_path is not None
            else (
                provider.source_reference
                if isinstance(provider, OfflinePredictionProvider)
                else None
            )
        )
        if raw_path_str is not None:
            p = Path(raw_path_str)
            authorize_prediction_path(p, expected_dataset_id=expected_dataset_id)
            if not p.is_file():
                raise ScoringError("Authorized prediction artifact file does not exist")
            return PredictionInputProvenance(
                provider_kind="offline_file",
                provenance_scope="scoring_input_only",
                input_ref=_safe_input_file_ref(p, repo_root=repo_root),
                authorization_status="authorized_registry",
                prediction_sha256=None,
                checksum_status="unavailable_unverified",
                inference_provenance_available=(
                    inference_run_id is not None or inference_manifest_sha256 is not None
                ),
                inference_run_id=_sanitize_trusted_identifier(inference_run_id, kind="inf_run"),
                inference_manifest_sha256=inference_manifest_sha256,
                limitation_note=(
                    "Offline prediction file is not bound to an eager parsed byte snapshot "
                    "(lazy path consumption cannot rule out TOCTOU or ABA file mutation); "
                    "use load_offline_predictions_with_provenance to bind consumed bytes."
                ),
            )
        return PredictionInputProvenance(
            provider_kind="offline_file",
            provenance_scope="mock_synthetic",
            authorization_status="not_file_backed",
            checksum_status="not_applicable_in_memory",
            inference_provenance_available=False,
            limitation_note="In-memory OfflinePredictionProvider sequence without disk artifact.",
        )

    provider_cls = type(provider).__name__ if provider is not None else "None"
    if provider_cls == "MockPredictionProvider":
        return PredictionInputProvenance(
            provider_kind="mock",
            provenance_scope="mock_synthetic",
            authorization_status="not_file_backed",
            checksum_status="not_applicable_in_memory",
            inference_provenance_available=False,
            limitation_note="Synthetic MockPredictionProvider in-memory fixture.",
        )
    if provider_cls == "SafeExtractionProvider":
        return PredictionInputProvenance(
            provider_kind="safe_extractor",
            provenance_scope="offline_extractor",
            authorization_status="not_file_backed",
            checksum_status="not_applicable_in_memory",
            inference_provenance_available=True,
            limitation_note="In-process deterministic/offline SafeExtractionProvider.",
        )
    return PredictionInputProvenance(
        provider_kind="unknown",
        provenance_scope="unknown",
        authorization_status="not_file_backed",
        checksum_status="not_applicable_in_memory",
        inference_provenance_available=False,
        limitation_note="Custom prediction provider without declared artifact binding.",
    )


def collect_model_provenance(
    config: EvaluationRunConfig,
    *,
    adapter_id: str | None = None,
    adapter_sha256: str | None = None,
    tokenizer_revision: str | None = None,
    index_identity: str | None = None,
) -> ModelProvenance:
    """Record explicit model/prompt identity and mark absent revisions unavailable."""
    safe_name = _sanitize_model_name(config.model_name)
    safe_rev = _sanitize_revision_or_prompt(config.model_revision, kind="model_rev")
    safe_prompt = _sanitize_revision_or_prompt(config.prompt_version, kind="prompt_ver")
    return ModelProvenance(
        model_name=safe_name,
        model_revision=safe_rev,
        model_revision_status="provided" if safe_rev is not None else "unavailable",
        prompt_version=safe_prompt,
        prompt_status="provided" if safe_prompt is not None else "unavailable",
        adapter_id=_sanitize_trusted_identifier(adapter_id, kind="adapter"),
        adapter_sha256=adapter_sha256,
        tokenizer_revision=_sanitize_trusted_identifier(tokenizer_revision, kind="tokenizer"),
        index_identity=_sanitize_trusted_identifier(index_identity, kind="index_id"),
    )


def collect_configuration_provenance(
    config: EvaluationRunConfig,
    *,
    allowed_scenarios: Collection[str] | None = None,
    allowed_strata: Collection[str] | None = None,
    approved_strata: Collection[str] = (),
) -> ConfigurationProvenance:
    """Build manifest-safe configuration provenance with full 64-hex identity digest."""
    eff_scenarios = (
        DEFAULT_ALLOWED_SCENARIOS | frozenset(allowed_scenarios)
        if allowed_scenarios is not None
        else DEFAULT_ALLOWED_SCENARIOS
    )
    eff_strata = (
        DEFAULT_ALLOWED_STRATA | frozenset(allowed_strata)
        if allowed_strata is not None
        else DEFAULT_ALLOWED_STRATA
    )
    approved_stratum_set = frozenset(approved_strata)
    safe_model = _sanitize_model_name(config.model_name)
    safe_rev = _sanitize_revision_or_prompt(config.model_revision, kind="model_rev")
    safe_prompt = _sanitize_revision_or_prompt(config.prompt_version, kind="prompt_ver")
    config_ref = build_safe_configuration_reference(
        config,
        safe_model_name=safe_model,
        safe_model_revision=safe_rev,
        safe_prompt_version=safe_prompt,
        allowed_scenarios=eff_scenarios,
        allowed_strata=eff_strata,
        approved_strata=approved_stratum_set,
    )
    sci_sha = compute_scientific_config_sha256(config.inference_config)
    full_sha = compute_full_config_identity_sha256(config)
    safe_sc = safe_metadata_tag(
        config.scenario,
        allowed=eff_scenarios,
        approved_exact_set=frozenset(),
        kind="scenario",
    )
    safe_st = safe_metadata_tag(
        config.stratum,
        allowed=eff_strata,
        approved_exact_set=approved_stratum_set,
        kind="stratum",
    )
    return ConfigurationProvenance(
        configuration_reference=config_ref,
        scientific_config_sha256=sci_sha,
        full_config_identity_sha256=full_sha,
        scenario=safe_sc,
        stratum=safe_st,
        config_created_at=_ensure_utc(config.created_at, field_name="config.created_at"),
    )


def capture_pre_run_provenance(
    config: EvaluationRunConfig,
    gold_dataset: GoldDataset,
    *,
    dataset_path: Path | str | None = None,
    external_metadata_path: Path | str | None = None,
    dataset_binding: PreRunDatasetBinding | None = None,
    provider: PredictionProvider | None = None,
    prediction_path: Path | str | None = None,
    prediction_provenance: PredictionInputProvenance | None = None,
    ontology: Ontology | None = None,
    validator: OntologyValidator | None = None,
    ontology_path: Path | str | None = None,
    adapter_id: str | None = None,
    adapter_sha256: str | None = None,
    tokenizer_revision: str | None = None,
    index_identity: str | None = None,
    allowed_scenarios: Collection[str] | None = None,
    allowed_strata: Collection[str] | None = None,
    repo_root: Path | None = None,
    started_at: datetime | None = None,
) -> PreRunProvenanceContext:
    """Capture immutable provenance BEFORE evaluation begins so later edits cannot drift."""
    actual_start = _ensure_utc(started_at or datetime.now(timezone.utc), field_name="started_at")
    assert actual_start is not None
    binding = dataset_binding or collect_dataset_provenance(
        gold_dataset,
        dataset_path=dataset_path,
        external_metadata_path=external_metadata_path,
        repo_root=repo_root,
    )
    if config.dataset_id != binding.dataset_id or config.dataset_version != binding.dataset_version:
        raise ScoringError("EvaluationRunConfig dataset identity mismatches bound GoldDataset")
    if config.split != binding.split or config.eligibility != binding.eligibility:
        raise ScoringError("EvaluationRunConfig split/eligibility mismatches bound GoldDataset")

    if prediction_provenance is not None:
        if prediction_provenance.checksum_status == "verified_file":
            if not isinstance(provider, OfflinePredictionProvider):
                raise ScoringError(
                    "Verified prediction provenance requires the eager OfflinePredictionProvider "
                    "snapshot returned by the loader"
                )
            if provider._predictions is None:
                raise ScoringError(
                    "Cannot bind verified prediction_provenance to unloaded lazy "
                    "OfflinePredictionProvider"
                )
            bound_sha = getattr(provider, "_bound_prediction_sha256", None)
            if (
                not isinstance(bound_sha, str)
                or bound_sha != prediction_provenance.prediction_sha256
            ):
                raise ScoringError(
                    "Verified prediction provenance is not bound to this provider snapshot"
                )
    pred_prov = prediction_provenance or collect_prediction_input_provenance(
        provider,
        prediction_path=prediction_path,
        expected_dataset_id=gold_dataset.dataset_id,
        repo_root=repo_root,
    )
    source_prov = collect_source_provenance(repo_root=repo_root)
    ont_prov = collect_ontology_provenance(
        ontology=ontology,
        validator=validator,
        ontology_path=ontology_path,
        repo_root=repo_root,
    )
    model_prov = collect_model_provenance(
        config,
        adapter_id=adapter_id,
        adapter_sha256=adapter_sha256,
        tokenizer_revision=tokenizer_revision,
        index_identity=index_identity,
    )
    cfg_prov = collect_configuration_provenance(
        config,
        allowed_scenarios=allowed_scenarios,
        allowed_strata=allowed_strata,
        approved_strata=binding.approved_lineage_ids,
    )
    env_prov = collect_environment_provenance(repo_root=repo_root)

    return PreRunProvenanceContext(
        run_id=config.run_id,
        started_at=actual_start,
        source=source_prov,
        dataset_binding=binding,
        prediction_input=pred_prov,
        model=model_prov,
        ontology=ont_prov,
        configuration=cfg_prov,
        environment=env_prov,
    )


def _build_artifact_references(
    *,
    artifact_paths: Mapping[ArtifactRole, Path] | None,
    base_dir: Path | None,
    required_roles: Iterable[ArtifactRole],
) -> list[ManifestArtifactReference]:
    required_set = set(required_roles)
    supplied = dict(artifact_paths or {})
    all_roles: list[ArtifactRole] = sorted(
        set(supplied.keys()) | required_set,
        key=lambda r: str(r),
    )
    refs: list[ManifestArtifactReference] = []
    seen_rel_paths: dict[str, ArtifactRole] = {}
    seen_resolved_paths: dict[Path, ArtifactRole] = {}
    for role in all_roles:
        fmt: Literal["json", "csv", "jsonl"] = "csv" if role.endswith("_csv") else "json"
        if role not in supplied:
            placeholder_name = f"{role}.{fmt}"
            if placeholder_name in seen_rel_paths:
                raise ScoringError(
                    "Duplicate artifact reference path across distinct roles is prohibited"
                )
            seen_rel_paths[placeholder_name] = role
            refs.append(
                ManifestArtifactReference(
                    artifact_role=role,
                    artifact_path=placeholder_name,
                    format=fmt,
                    required_for_mode=(role in required_set),
                    integrity_status="not_written",
                )
            )
            continue

        path = supplied[role]
        root_dir = base_dir if base_dir is not None else path.parent
        safe_rel = to_safe_relative_artifact_path(path, base_dir=root_dir)
        raw_candidate = path if path.is_absolute() else (root_dir / path)
        if raw_candidate.is_symlink():
            raise ScoringError("Symlink alias artifact paths are prohibited")
        resolved = raw_candidate.resolve()
        if safe_rel in seen_rel_paths or resolved in seen_resolved_paths:
            raise ScoringError(
                "Duplicate or aliased artifact path across distinct artifact roles is prohibited"
            )
        seen_rel_paths[safe_rel] = role
        seen_resolved_paths[resolved] = role

        if not raw_candidate.is_file():
            refs.append(
                ManifestArtifactReference(
                    artifact_role=role,
                    artifact_path=safe_rel,
                    format=fmt,
                    required_for_mode=(role in required_set),
                    integrity_status="missing",
                )
            )
            continue
        artifact_bytes = _safe_file_bytes(raw_candidate, purpose="Artifact")
        refs.append(
            ManifestArtifactReference(
                artifact_role=role,
                artifact_path=safe_rel,
                format=fmt,
                required_for_mode=(role in required_set),
                sha256=bytes_sha256(artifact_bytes),
                size_bytes=len(artifact_bytes),
                integrity_status="recorded_present",
            )
        )
    return refs


def _config_refs_consistent(
    candidate_ref: str | None,
    *,
    manifest_safe_ref: str,
    model_prov: ModelProvenance,
) -> bool:
    """Verify ErrorAnalysis/artifact configuration_reference matches manifest safely."""
    if candidate_ref is None:
        return True
    if candidate_ref == manifest_safe_ref:
        return True
    parts = candidate_ref.split(";")
    manifest_parts = manifest_safe_ref.split(";")
    if len(parts) != len(manifest_parts) or len(parts) < 5:
        return False
    if parts[3:] != manifest_parts[3:]:
        return False
    m_part, r_part, p_part = parts[0], parts[1], parts[2]
    if not (
        m_part.startswith("model=") and r_part.startswith("rev=") and p_part.startswith("prompt=")
    ):
        return False
    raw_model = m_part[len("model=") :]
    raw_rev_val = r_part[len("rev=") :]
    raw_prompt_val = p_part[len("prompt=") :]
    expected_model = _sanitize_model_name(raw_model)
    expected_rev = (
        None
        if raw_rev_val == "none"
        else _sanitize_revision_or_prompt(raw_rev_val, kind="model_rev")
    )
    expected_prompt = (
        None
        if raw_prompt_val == "none"
        else _sanitize_revision_or_prompt(raw_prompt_val, kind="prompt_ver")
    )
    return (
        expected_model == model_prov.model_name
        and expected_rev == model_prov.model_revision
        and expected_prompt == model_prov.prompt_version
    )


def finalize_evaluation_manifest(
    pre_run: PreRunProvenanceContext,
    run_record: RunRecord,
    *,
    error_analysis: ErrorAnalysisReport | None = None,
    error_aggregation: ErrorAggregationReport | None = None,
    effective_sample_ids: Iterable[str] | None = None,
    has_predicate_filter: bool = False,
    artifact_paths: Mapping[ArtifactRole, Path] | None = None,
    artifact_base_dir: Path | None = None,
    required_artifact_roles: Iterable[ArtifactRole] = (),
    completed_at: datetime | None = None,
    forced_incomplete: bool = False,
) -> EvaluationManifest:
    """Finalize an EvaluationManifest solely from PreRunProvenanceContext + execution outputs."""
    del error_aggregation  # Reserved for optional summary linkage without altering manifest scope
    cfg = run_record.config
    report = run_record.report
    if run_record.run_id != pre_run.run_id or cfg.run_id != pre_run.run_id:
        raise ScoringError("RunRecord run_id conflicts with PreRunProvenanceContext.run_id")

    binding = pre_run.dataset_binding
    if (
        report.dataset_id != binding.dataset_id
        or report.dataset_version != binding.dataset_version
        or report.split != binding.split
        or cfg.eligibility != binding.eligibility
    ):
        raise ScoringError("RunRecord dataset metadata conflicts with PreRunProvenanceContext")

    if (
        compute_scientific_config_sha256(cfg.inference_config)
        != pre_run.configuration.scientific_config_sha256
        or compute_full_config_identity_sha256(cfg)
        != pre_run.configuration.full_config_identity_sha256
    ):
        raise ScoringError(
            "RunRecord execution configuration conflicts with PreRunProvenanceContext "
            "configuration identity"
        )

    if error_analysis is not None:
        if error_analysis.run_id != pre_run.run_id:
            raise ScoringError("ErrorAnalysisReport.run_id conflicts with manifest run_id")
        if (
            error_analysis.dataset_id != binding.dataset_id
            or error_analysis.dataset_version != binding.dataset_version
            or error_analysis.split != binding.split
        ):
            raise ScoringError("ErrorAnalysisReport dataset identity mismatches manifest")
        if error_analysis.configuration_reference and not _config_refs_consistent(
            error_analysis.configuration_reference,
            manifest_safe_ref=pre_run.configuration.configuration_reference,
            model_prov=pre_run.model,
        ):
            raise ScoringError(
                "ErrorAnalysisReport.configuration_reference mismatches manifest configuration"
            )

    report_sample_ids = [s.sample_id for s in report.samples]
    if len(report_sample_ids) != len(set(report_sample_ids)):
        raise ScoringError("Duplicate sample_id entries present in EvaluationReport.samples")
    if len(report_sample_ids) != report.total_expected:
        raise ScoringError("EvaluationReport.total_expected disagrees with len(report.samples)")

    if effective_sample_ids is not None:
        eff_list = list(effective_sample_ids)
        if len(eff_list) != len(set(eff_list)) or set(eff_list) != set(report_sample_ids):
            raise ScoringError(
                "Effective filtered sample population disagrees with EvaluationReport.samples"
            )

    if cfg.sample_ids is not None:
        if len(cfg.sample_ids) != len(set(cfg.sample_ids)) or set(cfg.sample_ids) != set(
            report_sample_ids
        ):
            raise ScoringError("EvaluationRunConfig.sample_ids disagrees with evaluated samples")

    config_subset_ref: str | None = None
    if cfg.sample_ids is not None:
        config_subset_ref = (
            f"subset={len(cfg.sample_ids)}:"
            f"{compute_canonical_sample_set_sha256(list(cfg.sample_ids))[:12]}"
        )

    actual_completed = _ensure_utc(
        completed_at or datetime.now(timezone.utc), field_name="completed_at"
    )
    assert actual_completed is not None
    if actual_completed < pre_run.started_at:
        raise ScoringError("completed_at timestamp cannot precede pre_run.started_at")
    duration = (actual_completed - pre_run.started_at).total_seconds()

    sc = report.status_counts
    missing_count = sc.get(PredictionOutcome.MISSING_PREDICTION.value, 0)
    gen_err_count = sc.get(PredictionOutcome.GENERATION_ERROR.value, 0)
    malformed_count = sc.get(PredictionOutcome.MALFORMED_JSON.value, 0)
    schema_fail_count = sc.get(PredictionOutcome.SCHEMA_FAILURE.value, 0)
    ont_invalid_count = sc.get(PredictionOutcome.ONTOLOGY_INVALID.value, 0)
    scored_count = len(report.samples)
    covered_count = scored_count - missing_count

    supplied_req = set(required_artifact_roles)
    is_archived = bool(artifact_paths) or bool(supplied_req)
    execution_mode: ExecutionMode = (
        "archived_artifacts" if is_archived else "in_memory_no_artifacts"
    )
    effective_required: set[ArtifactRole] = (
        supplied_req | {"run_record_json"} if is_archived else set()
    )
    artifacts = _build_artifact_references(
        artifact_paths=artifact_paths,
        base_dir=artifact_base_dir,
        required_roles=effective_required,
    )
    missing_required_artifact = any(
        art.required_for_mode and art.integrity_status != "recorded_present" for art in artifacts
    )

    is_incomplete = (
        forced_incomplete
        or report.total_expected == 0
        or scored_count < report.total_expected
        or report.incomplete_run
        or missing_count > 0
        or missing_required_artifact
    )
    lifecycle_status: RunLifecycleStatus = "incomplete" if is_incomplete else "completed"

    if scored_count == 0:
        pred_health: PredictionHealthStatus = "not_evaluated"
    elif report.failed_inference_count == 0 and ont_invalid_count == 0:
        pred_health = "all_succeeded"
    elif report.parse_success_count == 0:
        pred_health = "all_predictions_failed"
    else:
        pred_health = "partial_prediction_failures"

    notes: list[str] = []
    if report.incomplete_run or missing_count > 0:
        notes.append("Evaluation report contains missing predictions (incomplete_run=True).")
    if missing_required_artifact:
        notes.append("One or more required output artifacts were not present on finalization.")
    if report.failed_inference_count > 0:
        notes.append("Run scored sample-level generation/parse failures as strict failures.")

    dataset_prov = DatasetProvenance(
        contract_id=binding.contract_id,
        contract_version=binding.contract_version,
        dataset_id=binding.dataset_id,
        dataset_version=binding.dataset_version,
        split=binding.split,
        eligibility=binding.eligibility,
        binding_mode=binding.binding_mode,
        authorization_status=binding.authorization_status,
        dataset_file_ref=binding.dataset_file_ref,
        dataset_sha256=binding.dataset_sha256,
        checksum_status=binding.checksum_status,
        original_sample_count=binding.original_sample_count,
        expected_selected_sample_count=report.total_expected,
        evaluated_sample_count=scored_count,
        prediction_covered_count=covered_count,
        is_subset=(
            report.total_expected < binding.original_sample_count
            or cfg.sample_ids is not None
            or cfg.scenario is not None
            or cfg.stratum is not None
            or has_predicate_filter
        ),
        filter_criteria={
            "has_sample_ids": cfg.sample_ids is not None,
            "has_scenario_filter": cfg.scenario is not None,
            "has_stratum_filter": cfg.stratum is not None,
            "has_predicate_filter": has_predicate_filter,
        },
        canonical_selected_sample_set_sha256=compute_canonical_sample_set_sha256(report_sample_ids),
        config_subset_ref=config_subset_ref,
        limitation_note=binding.limitation_note,
    )

    micro_summary = {
        k: v.f1 if v.f1 is not None else v.accuracy for k, v in sorted(report.micro_metrics.items())
    }
    metrics_prov = MetricsSummaryProvenance(
        generation_success_rate=report.generation_success_rate,
        parse_success_rate=report.parse_success_rate,
        ontology_valid_rate=report.ontology_valid_rate,
        ontology_valid_given_parse=report.ontology_valid_given_parse,
        successful_coverage=report.successful_coverage,
        macro_f1_strict_f1=report.macro_f1_strict_v1.f1,
        macro_f1_conditional_f1=report.macro_f1_conditional_success_v1.f1,
        micro_metrics_summary=micro_summary,
        error_analysis_id=error_analysis.analysis_id if error_analysis is not None else None,
        unique_incident_count=(
            error_analysis.unique_incident_count if error_analysis is not None else None
        ),
        confirmed_incident_count=(
            error_analysis.confirmed_incident_count if error_analysis is not None else None
        ),
        unverifiable_incident_count=(
            error_analysis.unverifiable_incident_count if error_analysis is not None else None
        ),
    )

    limitations: list[str] = [
        item
        for item in (
            pre_run.source.limitation_note,
            binding.limitation_note,
            pre_run.prediction_input.limitation_note,
            pre_run.ontology.limitation_note,
            pre_run.environment.limitation_note,
        )
        if item
    ]
    if pre_run.model.model_revision_status == "unavailable":
        limitations.append("Model revision unavailable; model_name alone does not prove weights.")

    return EvaluationManifest(
        run_id=pre_run.run_id,
        retrospective=False,
        execution_mode=execution_mode,
        source=pre_run.source,
        dataset=dataset_prov,
        prediction_input=pre_run.prediction_input,
        model=pre_run.model,
        ontology=pre_run.ontology,
        protocol_contracts=ProtocolProvenance(
            error_taxonomy_id=R5_ERROR_TAXONOMY_ID if error_analysis is not None else None,
            error_taxonomy_version=(
                R5_ERROR_TAXONOMY_VERSION if error_analysis is not None else None
            ),
        ),
        configuration=pre_run.configuration,
        environment=pre_run.environment,
        lifecycle=RunLifecycleMetadata(
            status=lifecycle_status,
            prediction_health=pred_health,
            started_at=pre_run.started_at,
            completed_at=actual_completed,
            duration_seconds=duration,
            timestamp_status="live_captured",
            expected_sample_count=report.total_expected,
            scored_sample_count=scored_count,
            prediction_covered_count=covered_count,
            missing_prediction_count=missing_count,
            generation_success_count=report.generation_success_count,
            parse_success_count=report.parse_success_count,
            ontology_valid_count=report.ontology_valid_count,
            failed_inference_count=report.failed_inference_count,
            generation_failure_count=gen_err_count,
            malformed_json_count=malformed_count,
            schema_failure_count=schema_fail_count,
            ontology_invalid_count=ont_invalid_count,
            incomplete_report_flag=report.incomplete_run,
            failure_stage="none",
            failure_reason_code=None,
            status_notes=tuple(notes),
        ),
        metrics=metrics_prov,
        artifacts=artifacts,
        provenance_limitations=tuple(dict.fromkeys(limitations)),
    )


def build_failed_evaluation_manifest(
    config: EvaluationRunConfig,
    *,
    failure_stage: FailureStage,
    failure_reason_code: str,
    pre_run: PreRunProvenanceContext | None = None,
    gold_dataset: GoldDataset | None = None,
    started_at: datetime | None = None,
    completed_at: datetime | None = None,
) -> EvaluationManifest:
    """Construct an explicit failed manifest without fabricating metrics or completion."""
    if failure_stage == "none":
        raise ScoringError("Failed manifest requires explicit failure_stage != 'none'")
    safe_reason = _normalize_failure_reason(failure_reason_code)
    if safe_reason is None:
        raise ScoringError("Failed manifest requires non-empty failure_reason_code")

    actual_completed = _ensure_utc(
        completed_at or datetime.now(timezone.utc), field_name="completed_at"
    )
    actual_start = _ensure_utc(
        pre_run.started_at if pre_run is not None else started_at, field_name="started_at"
    )
    duration: float | None = None
    if actual_start is not None and actual_completed is not None:
        if actual_completed < actual_start:
            raise ScoringError("completed_at cannot precede started_at")
        duration = (actual_completed - actual_start).total_seconds()

    if pre_run is not None:
        src = pre_run.source
        b = pre_run.dataset_binding
        ds_prov = DatasetProvenance(
            contract_id=b.contract_id,
            contract_version=b.contract_version,
            dataset_id=b.dataset_id,
            dataset_version=b.dataset_version,
            split=b.split,
            eligibility=b.eligibility,
            binding_mode=b.binding_mode,
            authorization_status=b.authorization_status,
            dataset_file_ref=b.dataset_file_ref,
            dataset_sha256=b.dataset_sha256,
            checksum_status=b.checksum_status,
            original_sample_count=b.original_sample_count,
            expected_selected_sample_count=0,
            evaluated_sample_count=0,
            prediction_covered_count=0,
            is_subset=False,
            canonical_selected_sample_set_sha256=None,
            limitation_note=b.limitation_note,
        )
        pred_in = pre_run.prediction_input
        mdl = pre_run.model
        ont = pre_run.ontology
        cfg_prov = pre_run.configuration
        env = pre_run.environment
    else:
        src = SourceProvenance(
            availability_status="unavailable",
            limitation_note="Evaluation failed prior to source capture.",
        )
        is_sealed = config.eligibility == "SEALED_RESTRICTED"
        ds_prov = DatasetProvenance(
            contract_id=GOLD_CONTRACT_ID,
            contract_version=GOLD_CONTRACT_VERSION,
            dataset_id=config.dataset_id,
            dataset_version=config.dataset_version,
            split=config.split,
            eligibility=config.eligibility,
            binding_mode="unavailable_restricted" if is_sealed else "validated_in_memory_only",
            authorization_status=(
                "rejected_sealed" if is_sealed else "contract_validated_in_memory"
            ),
            dataset_sha256=None,
            checksum_status=(
                "unavailable_restricted" if is_sealed else "unavailable_in_memory_only"
            ),
            original_sample_count=len(gold_dataset.records) if gold_dataset is not None else 0,
            expected_selected_sample_count=0,
            evaluated_sample_count=0,
            prediction_covered_count=0,
            is_subset=False,
            canonical_selected_sample_set_sha256=None,
            limitation_note="Run failed prior to dataset evaluation.",
        )
        pred_in = PredictionInputProvenance(
            provider_kind="unknown",
            provenance_scope="unknown",
            authorization_status="rejected_sealed" if is_sealed else "not_file_backed",
            checksum_status=("unavailable_restricted" if is_sealed else "not_applicable_in_memory"),
            limitation_note="Run failed prior to prediction evaluation.",
        )
        mdl = collect_model_provenance(config)
        ont = OntologyProvenance(
            ontology_version="unknown",
            ontology_content_sha256=None,
            provenance_source="retrospective_unavailable",
            file_binding_status="unavailable",
            limitation_note="Run failed prior to ontology inspection.",
        )
        cfg_prov = collect_configuration_provenance(config)
        env = collect_environment_provenance()

    return EvaluationManifest(
        run_id=config.run_id,
        retrospective=False,
        source=src,
        dataset=ds_prov,
        prediction_input=pred_in,
        model=mdl,
        ontology=ont,
        protocol_contracts=ProtocolProvenance(),
        configuration=cfg_prov,
        environment=env,
        lifecycle=RunLifecycleMetadata(
            status="failed",
            prediction_health="not_evaluated",
            started_at=actual_start,
            completed_at=actual_completed,
            duration_seconds=duration,
            timestamp_status=(
                "live_captured" if actual_start is not None else "failed_before_completion"
            ),
            expected_sample_count=0,
            scored_sample_count=0,
            prediction_covered_count=0,
            missing_prediction_count=0,
            generation_success_count=0,
            parse_success_count=0,
            ontology_valid_count=0,
            failed_inference_count=0,
            generation_failure_count=0,
            malformed_json_count=0,
            schema_failure_count=0,
            ontology_invalid_count=0,
            incomplete_report_flag=True,
            failure_stage=failure_stage,
            failure_reason_code=safe_reason,
            status_notes=("Evaluation terminated in failed state before completion.",),
        ),
        metrics=None,
        artifacts=[],
        provenance_limitations=(f"Evaluation failed at stage {failure_stage!r}.",),
    )


def build_retrospective_evaluation_manifest(
    run_record: RunRecord,
    *,
    error_analysis: ErrorAnalysisReport | None = None,
    artifact_paths: Mapping[ArtifactRole, Path] | None = None,
    artifact_base_dir: Path | None = None,
) -> EvaluationManifest:
    """Reconstruct a manifest from a historical RunRecord without claiming live pre-run capture."""
    cfg = run_record.config
    report = run_record.report
    if run_record.run_id != cfg.run_id:
        raise ScoringError("RunRecord.run_id mismatches RunRecord.config.run_id")

    sample_ids = [s.sample_id for s in report.samples]
    sc = report.status_counts
    missing_count = sc.get(PredictionOutcome.MISSING_PREDICTION.value, 0)
    covered_count = len(sample_ids) - missing_count

    retro_archived = bool(artifact_paths)
    retro_mode: ExecutionMode = "archived_artifacts" if retro_archived else "in_memory_no_artifacts"
    artifacts = _build_artifact_references(
        artifact_paths=artifact_paths,
        base_dir=artifact_base_dir,
        required_roles=("run_record_json",) if retro_archived else (),
    )
    missing_req = any(
        art.required_for_mode and art.integrity_status != "recorded_present" for art in artifacts
    )
    is_incomplete = (
        report.total_expected == 0
        or len(sample_ids) < report.total_expected
        or report.incomplete_run
        or missing_count > 0
        or missing_req
    )
    lifecycle_status: RunLifecycleStatus = "incomplete" if is_incomplete else "completed"
    pred_health: PredictionHealthStatus = (
        "not_evaluated"
        if not sample_ids
        else (
            "all_succeeded"
            if report.failed_inference_count == 0
            and sc.get(PredictionOutcome.ONTOLOGY_INVALID.value, 0) == 0
            else (
                "all_predictions_failed"
                if report.parse_success_count == 0
                else "partial_prediction_failures"
            )
        )
    )
    executed_utc = _ensure_utc(run_record.executed_at, field_name="executed_at")

    return EvaluationManifest(
        run_id=run_record.run_id,
        retrospective=True,
        execution_mode=retro_mode,
        source=SourceProvenance(
            availability_status="unavailable",
            limitation_note=(
                "Retrospective manifest built from historical RunRecord; live git commit/dirty "
                "state was not captured before execution."
            ),
        ),
        dataset=DatasetProvenance(
            contract_id=GOLD_CONTRACT_ID,
            contract_version=GOLD_CONTRACT_VERSION,
            dataset_id=report.dataset_id,
            dataset_version=report.dataset_version,
            split=report.split,
            eligibility=cfg.eligibility,
            binding_mode="retrospective_unverified",
            authorization_status="contract_validated_in_memory",
            dataset_sha256=None,
            checksum_status="unavailable_retrospective",
            original_sample_count=len(sample_ids),
            expected_selected_sample_count=report.total_expected,
            evaluated_sample_count=len(sample_ids),
            prediction_covered_count=covered_count,
            is_subset=(
                cfg.sample_ids is not None or cfg.scenario is not None or cfg.stratum is not None
            ),
            filter_criteria={
                "has_sample_ids": cfg.sample_ids is not None,
                "has_scenario_filter": cfg.scenario is not None,
                "has_stratum_filter": cfg.stratum is not None,
                "has_predicate_filter": False,
            },
            canonical_selected_sample_set_sha256=compute_canonical_sample_set_sha256(sample_ids),
            limitation_note=(
                "Retrospective RunRecord does not preserve original dataset bytes SHA-256."
            ),
        ),
        prediction_input=PredictionInputProvenance(
            provider_kind="retrospective_run_record",
            provenance_scope="retrospective_only",
            authorization_status="not_file_backed",
            checksum_status="unavailable_retrospective",
            inference_provenance_available=False,
            limitation_note="Retrospective reconstruction from RunRecord; input bytes unavailable.",
        ),
        model=collect_model_provenance(cfg),
        ontology=OntologyProvenance(
            ontology_version="unknown",
            ontology_content_sha256=None,
            provenance_source="retrospective_unavailable",
            file_binding_status="unavailable",
            limitation_note=(
                "Retrospective RunRecord lacks bound runtime ontology snapshot; "
                "default file was not assumed."
            ),
        ),
        protocol_contracts=ProtocolProvenance(
            protocol_id=report.protocol_id,
            protocol_version=report.protocol_version,
            scoring_version=report.scoring_version,
            error_taxonomy_id=R5_ERROR_TAXONOMY_ID if error_analysis is not None else None,
            error_taxonomy_version=(
                R5_ERROR_TAXONOMY_VERSION if error_analysis is not None else None
            ),
        ),
        configuration=collect_configuration_provenance(cfg),
        environment=EnvironmentProvenance(
            environment_scope="retrospective_unavailable",
            uv_lock_status="unavailable",
            limitation_note=(
                "Retrospective reconstruction cannot observe historical execution environment."
            ),
        ),
        lifecycle=RunLifecycleMetadata(
            status=lifecycle_status,
            prediction_health=pred_health,
            started_at=None,
            completed_at=executed_utc,
            duration_seconds=None,
            timestamp_status="retrospective_executed_at_only",
            expected_sample_count=report.total_expected,
            scored_sample_count=len(sample_ids),
            prediction_covered_count=covered_count,
            missing_prediction_count=missing_count,
            generation_success_count=report.generation_success_count,
            parse_success_count=report.parse_success_count,
            ontology_valid_count=report.ontology_valid_count,
            failed_inference_count=report.failed_inference_count,
            generation_failure_count=sc.get(PredictionOutcome.GENERATION_ERROR.value, 0),
            malformed_json_count=sc.get(PredictionOutcome.MALFORMED_JSON.value, 0),
            schema_failure_count=sc.get(PredictionOutcome.SCHEMA_FAILURE.value, 0),
            ontology_invalid_count=sc.get(PredictionOutcome.ONTOLOGY_INVALID.value, 0),
            incomplete_report_flag=report.incomplete_run,
            failure_stage="none",
            failure_reason_code=None,
            status_notes=(
                "started_at omitted intentionally in retrospective mode rather than fabricated.",
            ),
        ),
        metrics=MetricsSummaryProvenance(
            generation_success_rate=report.generation_success_rate,
            parse_success_rate=report.parse_success_rate,
            ontology_valid_rate=report.ontology_valid_rate,
            ontology_valid_given_parse=report.ontology_valid_given_parse,
            successful_coverage=report.successful_coverage,
            macro_f1_strict_f1=report.macro_f1_strict_v1.f1,
            macro_f1_conditional_f1=report.macro_f1_conditional_success_v1.f1,
            micro_metrics_summary={
                k: v.f1 if v.f1 is not None else v.accuracy
                for k, v in sorted(report.micro_metrics.items())
            },
            error_analysis_id=error_analysis.analysis_id if error_analysis is not None else None,
            unique_incident_count=(
                error_analysis.unique_incident_count if error_analysis is not None else None
            ),
            confirmed_incident_count=(
                error_analysis.confirmed_incident_count if error_analysis is not None else None
            ),
            unverifiable_incident_count=(
                error_analysis.unverifiable_incident_count if error_analysis is not None else None
            ),
        ),
        artifacts=artifacts,
        provenance_limitations=(
            "Retrospective manifest reconstructed post-hoc; source/env/file checksums unavailable.",
        ),
    )


def _float_close(a: Any, b: Any, *, tol: float = 1e-12) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return False
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return False
    return abs(float(a) - float(b)) <= tol


def _sanitize_diagnostic_text(value: str) -> str:
    """Keep verifier diagnostics useful without echoing arbitrary payloads."""
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", value)
    cleaned = re.sub(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]+", "<redacted_auth>", cleaned)
    cleaned = re.sub(r"(?i)\b(?:sk|hf|ghp|glpat)-[A-Za-z0-9._-]+", "<redacted_secret>", cleaned)
    cleaned = re.sub(r"(?i)(?:/users/|/home/|/private/|/etc/)[^ ;,]+", "<redacted_path>", cleaned)
    return cleaned[:160]


def _sanitize_validation_errors(exc: ValidationError) -> list[str]:
    """Extract safe validation error descriptions without echoing raw input values."""
    messages: list[str] = []
    for err in exc.errors(include_url=False, include_context=False):
        loc = ".".join(str(part) for part in err.get("loc", ())) or "manifest"
        err_type = str(err.get("type", "validation_error"))
        raw_msg = _sanitize_diagnostic_text(str(err.get("msg", "validation failed")))
        if "model" in raw_msg and "=" in raw_msg:
            safe_msg = "model/config field invariant failed"
        elif any(p in raw_msg.casefold() for p in ("<redacted_", "<redacted")):
            safe_msg = "redacted invariant failure"
        else:
            safe_msg = raw_msg
        messages.append(f"Structural validation failed at {loc} ({err_type}): {safe_msg}")
    return messages or ["Manifest structural validation failed"]


def validate_evaluation_manifest(
    manifest: EvaluationManifest,
    *,
    run_record: RunRecord | None = None,
    error_analysis: ErrorAnalysisReport | None = None,
) -> EvaluationManifest:
    """Perform Layer 1 structural & cross-object validation without inspecting disk files."""
    validated = EvaluationManifest.model_validate(manifest.model_dump(mode="python"))
    if run_record is not None:
        if validated.run_id != run_record.run_id or run_record.config.run_id != validated.run_id:
            raise ScoringError("Manifest run_id conflicts with RunRecord identity")
        if (
            compute_full_config_identity_sha256(run_record.config)
            != validated.configuration.full_config_identity_sha256
        ):
            raise ScoringError("Manifest configuration identity conflicts with RunRecord.config")
        rep = run_record.report
        if (
            validated.dataset.dataset_id != rep.dataset_id
            or validated.dataset.dataset_version != rep.dataset_version
            or validated.dataset.split != rep.split
        ):
            raise ScoringError("Manifest dataset identity conflicts with RunRecord.report")
        if validated.lifecycle.expected_sample_count != rep.total_expected:
            raise ScoringError("Manifest expected_sample_count conflicts with RunRecord.report")
        sample_ids = [s.sample_id for s in rep.samples]
        if validated.dataset.canonical_selected_sample_set_sha256 != (
            compute_canonical_sample_set_sha256(sample_ids)
        ):
            raise ScoringError("Manifest selected sample-set digest conflicts with RunRecord")
    if error_analysis is not None:
        if error_analysis.run_id != validated.run_id:
            raise ScoringError("Manifest run_id conflicts with ErrorAnalysisReport.run_id")
        if error_analysis.configuration_reference and not _config_refs_consistent(
            error_analysis.configuration_reference,
            manifest_safe_ref=validated.configuration.configuration_reference,
            model_prov=validated.model,
        ):
            raise ScoringError(
                "Manifest configuration_reference conflicts with ErrorAnalysisReport"
            )
    return validated


def _check_run_record_semantics(manifest: EvaluationManifest, data: Any) -> str | None:
    if not isinstance(data, dict):
        return "run_record_json_not_object"
    if data.get("run_id") != manifest.run_id:
        return "semantic_run_id_mismatch"
    cfg_obj = data.get("config")
    rep_obj = data.get("report")
    if not isinstance(cfg_obj, dict) or cfg_obj.get("run_id") != manifest.run_id:
        return "semantic_config_run_id_mismatch"
    try:
        parsed_cfg = EvaluationRunConfig.model_validate(cfg_obj)
    except Exception:
        return "semantic_config_invalid"
    if (
        compute_scientific_config_sha256(parsed_cfg.inference_config)
        != manifest.configuration.scientific_config_sha256
        or compute_full_config_identity_sha256(parsed_cfg)
        != manifest.configuration.full_config_identity_sha256
    ):
        return "semantic_config_identity_mismatch"
    if not isinstance(rep_obj, dict) or (
        rep_obj.get("dataset_id") != manifest.dataset.dataset_id
        or rep_obj.get("dataset_version") != manifest.dataset.dataset_version
        or rep_obj.get("split") != manifest.dataset.split
        or rep_obj.get("total_expected") != manifest.lifecycle.expected_sample_count
    ):
        return "semantic_dataset_mismatch"

    samples = rep_obj.get("samples")
    if not isinstance(samples, list) or len(samples) != manifest.lifecycle.scored_sample_count:
        return "semantic_scored_sample_count_mismatch"
    sample_ids = [s.get("sample_id") for s in samples if isinstance(s, dict)]
    if len(sample_ids) != len(samples) or any(not isinstance(sid, str) for sid in sample_ids):
        return "semantic_sample_list_invalid"
    if manifest.dataset.canonical_selected_sample_set_sha256 != compute_canonical_sample_set_sha256(
        sample_ids
    ):
        return "semantic_sample_set_digest_mismatch"

    lc = manifest.lifecycle
    if (
        rep_obj.get("generation_success_count") != lc.generation_success_count
        or rep_obj.get("parse_success_count") != lc.parse_success_count
        or rep_obj.get("ontology_valid_count") != lc.ontology_valid_count
        or rep_obj.get("failed_inference_count") != lc.failed_inference_count
        or bool(rep_obj.get("incomplete_run")) != lc.incomplete_report_flag
    ):
        return "semantic_lifecycle_count_mismatch"

    sc = rep_obj.get("status_counts")
    if not isinstance(sc, dict):
        return "semantic_status_counts_missing"
    if (
        sc.get(PredictionOutcome.MISSING_PREDICTION.value, 0) != lc.missing_prediction_count
        or sc.get(PredictionOutcome.GENERATION_ERROR.value, 0) != lc.generation_failure_count
        or sc.get(PredictionOutcome.MALFORMED_JSON.value, 0) != lc.malformed_json_count
        or sc.get(PredictionOutcome.SCHEMA_FAILURE.value, 0) != lc.schema_failure_count
        or sc.get(PredictionOutcome.ONTOLOGY_INVALID.value, 0) != lc.ontology_invalid_count
    ):
        return "semantic_status_counts_mismatch"

    if (
        rep_obj.get("protocol_id") != manifest.protocol_contracts.protocol_id
        or rep_obj.get("protocol_version") != manifest.protocol_contracts.protocol_version
        or rep_obj.get("scoring_version") != manifest.protocol_contracts.scoring_version
    ):
        return "semantic_protocol_version_mismatch"

    if manifest.metrics is not None:
        m = manifest.metrics
        if not (
            _float_close(rep_obj.get("generation_success_rate"), m.generation_success_rate)
            and _float_close(rep_obj.get("parse_success_rate"), m.parse_success_rate)
            and _float_close(rep_obj.get("ontology_valid_rate"), m.ontology_valid_rate)
            and _float_close(
                rep_obj.get("ontology_valid_given_parse"), m.ontology_valid_given_parse
            )
            and _float_close(rep_obj.get("successful_coverage"), m.successful_coverage)
        ):
            return "semantic_rate_metric_mismatch"
        strict_obj = rep_obj.get("macro_f1_strict_v1")
        cond_obj = rep_obj.get("macro_f1_conditional_success_v1")
        if not isinstance(strict_obj, dict) or not _float_close(
            strict_obj.get("f1"), m.macro_f1_strict_f1
        ):
            return "semantic_macro_f1_strict_mismatch"
        if not isinstance(cond_obj, dict) or not _float_close(
            cond_obj.get("f1"), m.macro_f1_conditional_f1
        ):
            return "semantic_macro_f1_conditional_mismatch"
        micro_obj = rep_obj.get("micro_metrics")
        if not isinstance(micro_obj, dict):
            return "semantic_micro_metrics_missing"
        expected_micro = {
            k: (v.get("f1") if v.get("f1") is not None else v.get("accuracy"))
            for k, v in micro_obj.items()
            if isinstance(v, dict)
        }
        if set(expected_micro.keys()) != set(m.micro_metrics_summary.keys()):
            return "semantic_micro_metric_keys_mismatch"
        for k, exp_val in expected_micro.items():
            if not _float_close(exp_val, m.micro_metrics_summary.get(k)):
                return "semantic_micro_metric_value_mismatch"
    return None


def _check_semantic_artifact(
    manifest: EvaluationManifest,
    role: ArtifactRole,
    path: Path,
    *,
    raw_bytes: bytes | None = None,
) -> str | None:
    """Layer 3 cross-artifact semantic check; returns None on match or safe mismatch reason."""
    try:
        payload_bytes = (
            raw_bytes if raw_bytes is not None else _safe_file_bytes(path, purpose="Artifact")
        )

        def load_json() -> Any:
            return json.loads(payload_bytes.decode("utf-8"))

        if role == "run_record_json":
            return _check_run_record_semantics(manifest, load_json())
        if role == "detailed_errors_json":
            data = load_json()
            if not isinstance(data, dict) or data.get("run_id") != manifest.run_id:
                return "semantic_run_id_mismatch"
            if (
                data.get("dataset_id") != manifest.dataset.dataset_id
                or data.get("dataset_version") != manifest.dataset.dataset_version
                or data.get("split") != manifest.dataset.split
            ):
                return "semantic_dataset_mismatch"
            if not _config_refs_consistent(
                data.get("configuration_reference"),
                manifest_safe_ref=manifest.configuration.configuration_reference,
                model_prov=manifest.model,
            ):
                return "semantic_config_ref_mismatch"
            if manifest.metrics is not None and manifest.metrics.error_analysis_id is not None:
                if data.get("analysis_id") != manifest.metrics.error_analysis_id:
                    return "semantic_error_analysis_id_mismatch"
                if (
                    data.get("unique_incident_count") != manifest.metrics.unique_incident_count
                    or data.get("confirmed_incident_count")
                    != manifest.metrics.confirmed_incident_count
                    or data.get("unverifiable_incident_count")
                    != manifest.metrics.unverifiable_incident_count
                ):
                    return "semantic_error_incident_counts_mismatch"
        elif role == "aggregated_errors_json":
            data = load_json()
            if not isinstance(data, dict):
                return "semantic_aggregation_not_object"
            if (
                data.get("taxonomy_id") != manifest.protocol_contracts.error_taxonomy_id
                or data.get("taxonomy_version")
                != manifest.protocol_contracts.error_taxonomy_version
            ):
                return "semantic_taxonomy_mismatch"
            if manifest.run_id not in (data.get("run_ids") or []):
                return "semantic_run_id_absent"
        elif role == "unavailable_dimensions_json":
            data = load_json()
            if not isinstance(data, dict):
                return "semantic_unavailable_dimensions_not_object"
            if (
                data.get("taxonomy_id") != manifest.protocol_contracts.error_taxonomy_id
                or data.get("taxonomy_version")
                != manifest.protocol_contracts.error_taxonomy_version
            ):
                return "semantic_taxonomy_mismatch"
            if manifest.run_id not in (data.get("run_ids") or []):
                return "semantic_run_id_absent"
        elif role == "detailed_errors_csv":
            reader = csv.DictReader(io.StringIO(payload_bytes.decode("utf-8")))
            if reader.fieldnames != list(DETAILED_ERROR_CSV_COLUMNS):
                return "semantic_csv_header_mismatch"
            for row in reader:
                if row.get("run_id") != manifest.run_id:
                    return "semantic_csv_run_id_mismatch"
                if (
                    row.get("dataset_id") != manifest.dataset.dataset_id
                    or row.get("dataset_version") != manifest.dataset.dataset_version
                    or row.get("split") != manifest.dataset.split
                ):
                    return "semantic_csv_dataset_mismatch"
                if not _config_refs_consistent(
                    row.get("configuration_reference"),
                    manifest_safe_ref=manifest.configuration.configuration_reference,
                    model_prov=manifest.model,
                ):
                    return "semantic_csv_config_ref_mismatch"
        elif role in {"aggregated_errors_csv", "unavailable_dimensions_csv"}:
            expected_cols = (
                list(AGGREGATED_ERROR_CSV_COLUMNS)
                if role == "aggregated_errors_csv"
                else list(UNAVAILABLE_DIMENSION_CSV_COLUMNS)
            )
            reader = csv.DictReader(io.StringIO(payload_bytes.decode("utf-8")))
            if reader.fieldnames != expected_cols:
                return "semantic_csv_header_mismatch"
            for row in reader:
                if (
                    row.get("taxonomy_id") != manifest.protocol_contracts.error_taxonomy_id
                    or row.get("taxonomy_version")
                    != manifest.protocol_contracts.error_taxonomy_version
                ):
                    return "semantic_taxonomy_mismatch"
                run_ids_val = json.loads(row.get("run_ids") or "[]")
                if manifest.run_id not in run_ids_val:
                    return "semantic_run_id_absent"
        elif role == "error_cases_json":
            data = load_json()
            if not isinstance(data, list):
                return "semantic_error_cases_not_list"
            for item in data:
                if not isinstance(item, dict):
                    return "semantic_error_case_invalid"
                EvaluationErrorCase.model_validate(item)
    except Exception:
        return "semantic_parse_failed"
    return None


def verify_manifest_artifacts(
    manifest: EvaluationManifest | Mapping[str, Any],
    *,
    base_dir: Path,
    check_semantic_identity: bool = True,
    raise_on_failure: bool = False,
) -> ManifestVerificationReport:
    """Verify invariants (L1), byte SHA-256 integrity (L2), and semantic identity (L3)."""
    errors: list[str] = []
    manifest_run_id = _safe_run_id_for_report(
        manifest.run_id if isinstance(manifest, EvaluationManifest) else None
    )
    try:
        if not isinstance(manifest, EvaluationManifest):
            manifest = EvaluationManifest.model_validate(manifest)
        validate_evaluation_manifest(manifest)
        structural_ok = True
    except ScoringError as exc:
        structural_ok = False
        errors.append(_sanitize_diagnostic_text(str(exc)))
    except ValidationError as exc:
        structural_ok = False
        errors.extend(_sanitize_validation_errors(exc))

    if not structural_ok:
        report = ManifestVerificationReport(
            manifest_run_id=manifest_run_id,
            passed=False,
            structural_valid=False,
            artifacts_checked=0,
            results=[],
            errors=errors,
        )
        if raise_on_failure:
            raise ScoringError(
                "; ".join(errors) if errors else "Manifest structural validation failed"
            )
        return report

    base_root = base_dir.resolve()
    results: list[ArtifactCheckResult] = []
    seen_resolved: dict[Path, ArtifactRole] = {}

    for art in manifest.artifacts:
        try:
            safe_rel = validate_safe_relative_artifact_path(art.artifact_path)
            raw_candidate = base_dir / safe_rel
            if _is_sealed_path(raw_candidate):
                raise ScoringError("Sealed artifact path rejected")
            if raw_candidate.is_symlink():
                raise ScoringError("Symlink artifact paths are prohibited")
            resolved = raw_candidate.resolve()
            if _is_sealed_path(resolved):
                raise ScoringError("Sealed resolved target rejected")
            if not resolved.is_relative_to(base_root):
                raise ScoringError("Symlink or path escapes base directory")
            if resolved in seen_resolved:
                raise ScoringError("Duplicate or aliased resolved path across artifact roles")
            seen_resolved[resolved] = art.artifact_role
        except ScoringError as exc:
            msg = f"Unsafe artifact reference for role {art.artifact_role}: {exc}"
            errors.append(msg)
            results.append(
                ArtifactCheckResult(
                    artifact_role=art.artifact_role,
                    artifact_path=art.artifact_path,
                    status="unsafe_path",
                    expected_sha256=art.sha256,
                    detail="unsafe_artifact_path",
                )
            )
            continue

        if art.integrity_status == "not_written" and not art.required_for_mode:
            results.append(
                ArtifactCheckResult(
                    artifact_role=art.artifact_role,
                    artifact_path=art.artifact_path,
                    status="not_written",
                    detail="Optional artifact not written for this run.",
                )
            )
            continue

        if not resolved.is_file() or resolved.is_symlink():
            errors.append(f"Missing artifact for role {art.artifact_role}")
            results.append(
                ArtifactCheckResult(
                    artifact_role=art.artifact_role,
                    artifact_path=art.artifact_path,
                    status="missing",
                    expected_sha256=art.sha256,
                    detail="artifact_file_missing",
                )
            )
            continue

        try:
            snapshot_bytes = _safe_file_bytes(resolved, purpose="Artifact")
        except ScoringError as exc:
            errors.append(_sanitize_diagnostic_text(str(exc)))
            results.append(
                ArtifactCheckResult(
                    artifact_role=art.artifact_role,
                    artifact_path=art.artifact_path,
                    status="unsafe_path",
                    expected_sha256=art.sha256,
                    detail="artifact_snapshot_unavailable",
                )
            )
            continue
        actual_sha = bytes_sha256(snapshot_bytes)
        actual_size = len(snapshot_bytes)
        if (art.sha256 is not None and actual_sha != art.sha256) or (
            art.size_bytes is not None and actual_size != art.size_bytes
        ):
            errors.append(f"Checksum or size mismatch for role {art.artifact_role}")
            results.append(
                ArtifactCheckResult(
                    artifact_role=art.artifact_role,
                    artifact_path=art.artifact_path,
                    status="checksum_mismatch",
                    expected_sha256=art.sha256,
                    actual_sha256=actual_sha,
                    detail="sha256_or_size_mismatch",
                )
            )
            continue

        if check_semantic_identity:
            sem_err = _check_semantic_artifact(
                manifest, art.artifact_role, resolved, raw_bytes=snapshot_bytes
            )
            if sem_err is not None:
                errors.append(f"Semantic identity mismatch for {art.artifact_role}: {sem_err}")
                results.append(
                    ArtifactCheckResult(
                        artifact_role=art.artifact_role,
                        artifact_path=art.artifact_path,
                        status="semantic_mismatch",
                        expected_sha256=art.sha256,
                        actual_sha256=actual_sha,
                        detail=sem_err,
                    )
                )
                continue

        results.append(
            ArtifactCheckResult(
                artifact_role=art.artifact_role,
                artifact_path=art.artifact_path,
                status="verified",
                expected_sha256=art.sha256,
                actual_sha256=actual_sha,
                detail="verified_integrity_and_identity",
            )
        )

    passed = structural_ok and not errors
    report = ManifestVerificationReport(
        manifest_run_id=manifest.run_id,
        passed=passed,
        structural_valid=structural_ok,
        artifacts_checked=len(results),
        results=results,
        errors=errors,
    )
    if raise_on_failure and not passed:
        raise ScoringError("; ".join(errors) if errors else "Manifest verification failed")
    return report


def export_evaluation_manifest_json(manifest: EvaluationManifest, output_path: Path) -> Path:
    """Validate and atomically write an EvaluationManifest to UTF-8 JSON."""
    if _is_sealed_path(output_path):
        raise ScoringError("Cannot write evaluation manifest to a sealed path")
    validated = validate_evaluation_manifest(manifest)
    atomic_write_json(output_path, validated)
    return output_path


def load_evaluation_manifest_json(manifest_path: Path) -> EvaluationManifest:
    """Load and structurally validate an EvaluationManifest JSON file."""
    if _is_sealed_path(manifest_path):
        raise ScoringError("Cannot read evaluation manifest from a sealed path")
    if not manifest_path.is_file():
        raise ScoringError("Evaluation manifest file does not exist")
    try:
        raw = json.loads(
            _safe_file_bytes(manifest_path, purpose="Evaluation manifest").decode("utf-8")
        )
        return validate_evaluation_manifest(EvaluationManifest.model_validate(raw))
    except ScoringError:
        raise
    except Exception as exc:
        raise ScoringError("Invalid evaluation manifest JSON") from exc


__all__ = [
    "ALLOWED_LIFECYCLE_TRANSITIONS",
    "ArtifactCheckResult",
    "ArtifactCheckStatus",
    "ArtifactRole",
    "ConfigurationProvenance",
    "DatasetProvenance",
    "EnvironmentProvenance",
    "EvaluationManifest",
    "ExecutionMode",
    "FailureStage",
    "ManifestArtifactReference",
    "ManifestVerificationReport",
    "MetricsSummaryProvenance",
    "ModelProvenance",
    "OntologyProvenance",
    "PreRunDatasetBinding",
    "PreRunProvenanceContext",
    "PredictionHealthStatus",
    "PredictionInputProvenance",
    "ProtocolProvenance",
    "R5_EVALUATION_MANIFEST_ID",
    "R5_EVALUATION_MANIFEST_VERSION",
    "RunLifecycleMetadata",
    "RunLifecycleStatus",
    "SourceProvenance",
    "build_failed_evaluation_manifest",
    "build_retrospective_evaluation_manifest",
    "capture_pre_run_provenance",
    "collect_configuration_provenance",
    "collect_dataset_provenance",
    "collect_environment_provenance",
    "collect_model_provenance",
    "collect_ontology_provenance",
    "collect_prediction_input_provenance",
    "collect_source_provenance",
    "export_evaluation_manifest_json",
    "finalize_evaluation_manifest",
    "load_authorized_gold_dataset_with_provenance",
    "load_evaluation_manifest_json",
    "load_offline_predictions_with_provenance",
    "to_safe_relative_artifact_path",
    "validate_evaluation_manifest",
    "validate_lifecycle_transition",
    "validate_safe_relative_artifact_path",
    "verify_manifest_artifacts",
]
