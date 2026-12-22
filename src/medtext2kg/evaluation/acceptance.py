"""Hermetic R5-05 integration orchestration and scientific acceptance gates.

This module composes the accepted R5-05 contracts.  It deliberately does not
perform inference or grant authority to arbitrary caller supplied metadata.
Hermetic runs are software integration evidence only; scientific runs require
an approval anchor supplied by a separately trusted owner workflow.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from medtext2kg.evaluation.authorization import (
    authorize_evaluation_dataset,
    authorize_prediction_path,
)
from medtext2kg.evaluation.error_aggregation import (
    AggregatedErrorGroup,
    ErrorAggregationReport,
    aggregate_error_analyses,
    export_error_analysis_bundle,
)
from medtext2kg.evaluation.error_analysis import ErrorAnalyzer
from medtext2kg.evaluation.error_taxonomy import VerificationStatus
from medtext2kg.evaluation.gold_contract import GOLD_CONTRACT_ID, GOLD_CONTRACT_VERSION
from medtext2kg.evaluation.harness import EvaluationHarness, OfflinePredictionProvider
from medtext2kg.evaluation.models import EvaluationRunConfig, RunRecord
from medtext2kg.evaluation.paired_statistics import (
    PairedMicroF1Count,
    paired_micro_f1_cluster_bootstrap,
)
from medtext2kg.evaluation.provenance import (
    ArtifactRole,
    capture_pre_run_provenance,
    export_evaluation_manifest_json,
    finalize_evaluation_manifest,
    load_authorized_gold_dataset_with_provenance,
    load_evaluation_manifest_json,
    load_offline_predictions_with_provenance,
    validate_evaluation_manifest,
    verify_manifest_artifacts,
)
from medtext2kg.evaluation.scientific_scoring import (
    ScientificEvaluationReport,
    ScientificMethodology,
)
from medtext2kg.evaluation.scoring import (
    R5_EVALUATION_PROTOCOL_ID,
    R5_EVALUATION_PROTOCOL_VERSION,
    ScoringError,
    paired_inference,
    wilson_interval,
)
from medtext2kg.student.io import atomic_write_json, bytes_sha256
from medtext2kg.student.models import StudentPrediction, StudentPredictionStatus
from medtext2kg.validation.ontology_validator import OntologyValidator

ACCEPTANCE_RESULT_ID = "r5_05_07_acceptance_result_v1"
ACCEPTANCE_RESULT_VERSION = "1.0.0"
PROTOCOL_DOCUMENT = Path("docs/r5/r5_05_02_scientific_evaluation_protocol_v1.md")
METRIC_MATRIX_DOCUMENT = Path("docs/r5/r5_05_02_metric_definition_matrix_v1.md")
PROTOCOL_DOCUMENT_ENV = "R5_ACCEPTANCE_PROTOCOL_DOCUMENT"
PROTOCOL_DOCUMENT_SHA256_ENV = "R5_ACCEPTANCE_PROTOCOL_DOCUMENT_SHA256"
METRIC_MATRIX_DOCUMENT_ENV = "R5_ACCEPTANCE_METRIC_MATRIX_DOCUMENT"
METRIC_MATRIX_DOCUMENT_SHA256_ENV = "R5_ACCEPTANCE_METRIC_MATRIX_DOCUMENT_SHA256"
SOFTWARE_VERDICT = "R5_05_07_SOFTWARE_INTEGRATION_COMPLETE_PENDING_INDEPENDENT_REVIEW"
SCIENTIFIC_BLOCKED = "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PLAN_ID_RE = re.compile(r"^[a-z][a-z0-9_\-]{2,63}$")

REQUIRED_METRICS: tuple[str, ...] = (
    "generation_success_rate",
    "parse_success_rate",
    "ontology_valid_rate_v1",
    "entity_full_f1_v1",
    "relation_full_f1_v1",
    "concept_id_exact_accuracy_v1",
    "negation_exact_accuracy_v1",
    "temporality_exact_accuracy_v1",
    "macro_f1_strict_v1",
    "macro_f1_conditional_success_v1",
)
APPLICABILITY_STATES: tuple[str, ...] = (
    "APPLICABLE",
    "NOT_APPLICABLE",
    "NOT_EVALUABLE",
    "NOT_EVALUABLE_DUE_TO_INFERENCE_FAILURE",
)
DENOMINATOR_RULES: tuple[str, ...] = (
    "operational_rates_use_all_expected_sample_ids",
    "failed_predictions_remain_in_strict_denominators",
    "successful_empty_graph_is_a_prediction",
    "unavailable_gold_is_not_zero",
)
STATISTICS_POLICY = "wilson_binary_only_parent_cluster_bootstrap_seed_42_holm_0.05"
PROTOCOL_SPECIFICATION_ID = "r5_05_scientific_evaluation_protocol_spec_v1"

TRACK_A_SOURCE_SCOPE: tuple[str, ...] = (
    "scripts/run_r5_05_acceptance.py",
    "src/medtext2kg/evaluation/__init__.py",
    "src/medtext2kg/evaluation/acceptance.py",
    "tests/test_r5_05_07_integration.py",
)
TRACK_A_PROTECTED_SOURCE_IDENTITIES: dict[str, str] = {
    "scripts/score_r5_evaluation.py": (
        "9ee61e1e85d5b418487e560f48dca3b9f4aac72389f19f7d9b413c0ca30fec71"
    ),
    "src/medtext2kg/evaluation/_config_identity.py": (
        "35188bde0819eab9200f07166abfef1f0349195673dfc55917d1ab8243812894"
    ),
    "src/medtext2kg/evaluation/error_analysis.py": (
        "d3abb6d08f276547159e4c495ddca644cf9d77b2e69a4709f43ee7d448617366"
    ),
    "src/medtext2kg/evaluation/provenance.py": (
        "1d396e803b0a09137549fcf62763a773fd5ff200acb2582e199e220c62cf2f1a"
    ),
    "tests/test_r5_05_06_provenance.py": (
        "dbbfac9e5a6cb20f7e2067a2385bccb43c8c1c7a8188223f2d9b85ce09f368c8"
    ),
}
TRACK_A_SOURCE_SNAPSHOT_SCOPE: tuple[str, ...] = tuple(
    sorted((*TRACK_A_SOURCE_SCOPE, *TRACK_A_PROTECTED_SOURCE_IDENTITIES))
)


def _canonical_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _protocol_specification_payload() -> dict[str, Any]:
    return {
        "specification_id": PROTOCOL_SPECIFICATION_ID,
        "protocol_id": R5_EVALUATION_PROTOCOL_ID,
        "protocol_version": R5_EVALUATION_PROTOCOL_VERSION,
        "metric_identifiers": REQUIRED_METRICS,
        "denominator_rules": DENOMINATOR_RULES,
        "applicability_states": APPLICABILITY_STATES,
        "statistical_policy": STATISTICS_POLICY,
    }


PROTOCOL_SPECIFICATION_SHA256 = _canonical_digest(_protocol_specification_payload())


def _canonical_plan_payload(plan: "AcceptancePlan") -> dict[str, Any]:
    """Return the non-self-referential acceptance-plan identity payload.

    Approval and plan digest fields are deliberately excluded.  Paths are
    canonicalized before hashing so the identity binds the exact artifacts
    that the executor is allowed to open, rather than a caller-controlled
    spelling of those paths.
    """

    payload = plan.model_dump(
        mode="json", exclude={"plan_identity_sha256", "approval_record_sha256"}
    )
    payload["permitted_artifact_paths"] = tuple(
        sorted(str(Path(path).expanduser().resolve()) for path in plan.permitted_artifact_paths)
    )
    return payload


def compute_acceptance_plan_identity(plan: "AcceptancePlan") -> str:
    """Compute the deterministic identity bound by an independent trust anchor."""

    return _canonical_digest(_canonical_plan_payload(plan))


class AcceptanceMode(StrEnum):
    HERMETIC = "hermetic"
    SCIENTIFIC = "scientific"


class AcceptanceStatus(StrEnum):
    COMPLETED = "completed"
    BLOCKED = "blocked"
    FAILED = "failed"


class AcceptanceFailure(RuntimeError):
    """Safe, machine-readable acceptance failure without raw payload echoing."""

    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        self.message = message
        super().__init__(code)


class TrustedApprovalRecord(BaseModel):
    """Owner-bound approval evidence loaded from a separately trusted file."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    approval_record_id: str = Field(min_length=1, max_length=128)
    approval_scope: Literal["scientific_acceptance"]
    approval_status: Literal["APPROVED"]
    approved_plan_identity_sha256: str = Field(pattern=_SHA256_RE.pattern)
    protocol_id: str = Field(min_length=1)
    protocol_version: str = Field(min_length=1)
    protocol_document_sha256: str = Field(pattern=_SHA256_RE.pattern)
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    eligibility: str = Field(min_length=1)
    dataset_sha256: str = Field(pattern=_SHA256_RE.pattern)
    prediction_sha256: str = Field(pattern=_SHA256_RE.pattern)
    model_name: str = Field(min_length=1)
    model_revision: str | None = None
    prompt_version: str | None = None
    adapter_id: str | None = None
    adapter_sha256: str | None = Field(default=None, pattern=_SHA256_RE.pattern)
    tokenizer_revision: str | None = None
    ontology_identity: str = Field(min_length=1)
    index_identity: str = Field(min_length=1)
    permitted_artifact_paths: tuple[str, ...] = ()
    # Populated only after hashing raw record bytes; never serialized into the record.
    content_sha256: str | None = Field(default=None, pattern=_SHA256_RE.pattern)


class ComparisonInput(BaseModel):
    """A predeclared p-value family member; ``None`` means not applicable."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    comparison_id: str = Field(min_length=1, max_length=128)
    p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    applicable: bool = True
    left_model: str | None = None
    right_model: str | None = None
    metric: str = "semantic_exact_match"
    left_rows: tuple[Any, ...] | None = None
    right_rows: tuple[Any, ...] | None = None
    parent_ids: dict[str, str] | None = None
    resamples: int = Field(default=10_000, ge=1, le=1_000_000)
    seed: int = 42


class HolmComparison(BaseModel):
    """Deterministic Holm-Bonferroni output for one family member."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    comparison_id: str
    p_value: float | None = None
    adjusted_p_value: float | None = None
    status: Literal["APPLICABLE", "NOT_APPLICABLE"]
    reject_at_alpha: bool = False


class ProtocolValidation(BaseModel):
    """Structural protocol result, intentionally separate from owner approval."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    protocol_id: str
    protocol_version: str
    specification_id: str = PROTOCOL_SPECIFICATION_ID
    specification_sha256: str = Field(pattern=_SHA256_RE.pattern)
    document_sha256: str | None = Field(default=None, pattern=_SHA256_RE.pattern)
    document_status: Literal["DRAFT_PENDING_OWNER_APPROVAL", "APPROVED", "UNKNOWN"]
    structural_valid: bool
    owner_approved: bool = False
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class AcceptancePlan(BaseModel):
    """Typed plan for one acceptance execution.

    ``owner_approved`` is intentionally not a field.  Unknown fields are
    rejected, so a caller cannot self-authorize by adding that flag to JSON/YAML.
    Scientific mode additionally requires ``trusted_approval_anchor`` passed to
    :func:`validate_acceptance_plan` from a separately trusted channel.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    plan_id: str = Field(pattern=_PLAN_ID_RE.pattern)
    mode: AcceptanceMode
    synthetic_fixture: bool = False
    protocol_id: Literal["r5_05_scientific_evaluation_protocol_v1"] = R5_EVALUATION_PROTOCOL_ID
    protocol_version: Literal["1.0.1"] = R5_EVALUATION_PROTOCOL_VERSION
    protocol_document: str = Field(
        default_factory=lambda: str(configured_protocol_input_paths()[0])
    )
    protocol_document_sha256: str | None = Field(
        default_factory=lambda: os.environ.get(PROTOCOL_DOCUMENT_SHA256_ENV),
        pattern=_SHA256_RE.pattern,
    )
    protocol_status: Literal["DRAFT_PENDING_OWNER_APPROVAL", "APPROVED"] = (
        "DRAFT_PENDING_OWNER_APPROVAL"
    )
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    split: Literal["train", "validation", "test"]
    eligibility: str = Field(min_length=1)
    contract_id: Literal["r5_05_gold_validation_contract_v1"] = GOLD_CONTRACT_ID
    contract_version: Literal["1.0.0"] = GOLD_CONTRACT_VERSION
    dataset_sha256: str | None = Field(default=None, pattern=_SHA256_RE.pattern)
    prediction_sha256: str | None = Field(default=None, pattern=_SHA256_RE.pattern)
    model_name: str = Field(min_length=1)
    model_revision: str | None = None
    prompt_version: str | None = None
    adapter_id: str | None = None
    adapter_sha256: str | None = Field(default=None, pattern=_SHA256_RE.pattern)
    tokenizer_revision: str | None = None
    index_identity: str | None = None
    ontology_identity: str | None = None
    permitted_artifact_paths: tuple[str, ...] = ()
    inference_config: dict[str, Any] = Field(default_factory=dict)
    required_metrics: tuple[str, ...] = REQUIRED_METRICS
    denominator_rules: tuple[str, ...] = DENOMINATOR_RULES
    applicability_states: tuple[str, ...] = APPLICABILITY_STATES
    statistical_policy: str = STATISTICS_POLICY
    plan_identity_sha256: str | None = Field(default=None, pattern=_SHA256_RE.pattern)
    approval_record_sha256: str | None = Field(default=None, pattern=_SHA256_RE.pattern)
    scientific_methodology: ScientificMethodology | None = None

    @model_validator(mode="after")
    def validate_mode_contract(self) -> "AcceptancePlan":
        if self.mode is AcceptanceMode.HERMETIC:
            if not self.synthetic_fixture:
                raise ValueError("hermetic acceptance requires synthetic_fixture=true")
            if self.eligibility != "ELIGIBLE_VALIDATION":
                raise ValueError("hermetic fixtures must use the eligible-validation contract")
            if self.protocol_status != "DRAFT_PENDING_OWNER_APPROVAL":
                raise ValueError("hermetic mode must preserve the draft protocol status")
        else:
            if self.synthetic_fixture:
                raise ValueError("scientific acceptance cannot use synthetic fixtures")
            if self.eligibility != "ELIGIBLE_VALIDATION":
                raise ValueError("scientific acceptance requires ELIGIBLE_VALIDATION")
            if self.protocol_status != "APPROVED":
                raise ValueError("scientific acceptance requires an approved protocol plan")
            if self.dataset_sha256 is None or self.prediction_sha256 is None:
                raise ValueError("scientific acceptance requires exact input snapshot hashes")
            if self.approval_record_sha256 is None:
                raise ValueError("scientific acceptance requires an approval record identity")
            if self.scientific_methodology is None:
                raise ValueError("scientific acceptance requires predeclared methodology")
        if tuple(self.required_metrics) != tuple(REQUIRED_METRICS):
            raise ValueError("required_metrics must match the R5-05 v1.0.1 integration set")
        if tuple(self.denominator_rules) != tuple(DENOMINATOR_RULES):
            raise ValueError("denominator_rules must match the R5-05 v1.0.1 contract")
        if tuple(self.applicability_states) != tuple(APPLICABILITY_STATES):
            raise ValueError("applicability_states must match the R5-05 metric semantics")
        if self.statistical_policy != STATISTICS_POLICY:
            raise ValueError("unsupported statistical policy")
        return self


class AcceptanceArtifact(BaseModel):
    """Exact identity of an input or generated artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    role: str
    path: str
    sha256: str = Field(pattern=_SHA256_RE.pattern)
    size_bytes: int = Field(ge=0)


class SourceFileIdentity(BaseModel):
    """Safe repository-relative source path and exact byte identity."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    path: str = Field(min_length=1)
    sha256: str = Field(pattern=_SHA256_RE.pattern)


class SourceContentSnapshot(BaseModel):
    """Deterministic content identity for the bounded Track A source scope."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    scope: tuple[str, ...]
    files: tuple[SourceFileIdentity, ...]
    aggregate_sha256: str = Field(pattern=_SHA256_RE.pattern)
    verification_status: Literal["verified", "unverified"]


class AcceptanceResult(BaseModel):
    """Machine-readable software result; scientific verdict is never inferred."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    result_id: Literal["r5_05_07_acceptance_result_v1"] = ACCEPTANCE_RESULT_ID
    result_version: Literal["1.0.0"] = ACCEPTANCE_RESULT_VERSION
    mode: AcceptanceMode
    status: AcceptanceStatus
    software_verdict: str
    scientific_verdict: Literal["R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"] = SCIENTIFIC_BLOCKED
    source_commit: str | None = None
    run_id: str | None = None
    protocol: ProtocolValidation | None = None
    dataset: AcceptanceArtifact | None = None
    predictions: AcceptanceArtifact | None = None
    selected_sample_set_sha256: str | None = Field(default=None, pattern=_SHA256_RE.pattern)
    metrics: dict[str, Any] = Field(default_factory=dict)
    scientific_scoring: dict[str, Any] = Field(default_factory=dict)
    statistics: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, AcceptanceArtifact] = Field(default_factory=dict)
    manifest_verification: dict[str, Any] = Field(default_factory=dict)
    run_lifecycle: dict[str, Any] = Field(default_factory=dict)
    prediction_outcomes: dict[str, int] = Field(default_factory=dict)
    source_snapshot: dict[str, Any] = Field(default_factory=dict)
    scientific_provenance: dict[str, Any] = Field(default_factory=dict)
    regression_evidence: dict[str, Any] = Field(default_factory=dict)
    failure_code: str | None = None


def _sha256_file(path: Path) -> tuple[str, int]:
    if not path.is_file() or path.is_symlink():
        raise AcceptanceFailure("INPUT_NOT_REGULAR_FILE")
    raw = path.read_bytes()
    return bytes_sha256(raw), len(raw)


def load_trusted_approval_record(path: str | Path) -> TrustedApprovalRecord:
    """Load and hash an approval record supplied through a trusted local boundary."""

    record_path = Path(path)
    if not record_path.is_file() or record_path.is_symlink():
        raise AcceptanceFailure("TRUSTED_APPROVAL_RECORD_UNAVAILABLE")
    try:
        raw = record_path.read_bytes()
        payload = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AcceptanceFailure("TRUSTED_APPROVAL_RECORD_INVALID") from exc
    if not isinstance(payload, dict) or "content_sha256" in payload:
        raise AcceptanceFailure("TRUSTED_APPROVAL_RECORD_SELF_REFERENCE")
    try:
        record = TrustedApprovalRecord.model_validate(payload)
    except ValidationError as exc:
        raise AcceptanceFailure("TRUSTED_APPROVAL_RECORD_INVALID") from exc
    return record.model_copy(update={"content_sha256": hashlib.sha256(raw).hexdigest()})


def capture_source_content_snapshot(
    repo_root: str | Path | None = None,
    *,
    source_scope: Sequence[str] = TRACK_A_SOURCE_SNAPSHOT_SCOPE,
    protected_identities: Mapping[str, str] = TRACK_A_PROTECTED_SOURCE_IDENTITIES,
) -> SourceContentSnapshot:
    """Hash only the declared Track A files and verified protected dependencies."""

    root = Path(repo_root or Path.cwd()).resolve()
    identities: list[SourceFileIdentity] = []
    try:
        for relative in tuple(sorted(source_scope)):
            raw_candidate = root / relative
            candidate = raw_candidate.resolve()
            if not candidate.is_relative_to(root) or raw_candidate.is_symlink():
                raise AcceptanceFailure("SOURCE_SNAPSHOT_PATH_UNSAFE")
            if not candidate.is_file():
                raise AcceptanceFailure("SOURCE_SNAPSHOT_UNAVAILABLE")
            digest, _ = _sha256_file(candidate)
            expected = protected_identities.get(relative)
            if expected is not None and digest != expected:
                raise AcceptanceFailure("SOURCE_PROTECTED_IDENTITY_MISMATCH")
            identities.append(SourceFileIdentity(path=relative, sha256=digest))
    except AcceptanceFailure:
        raise
    except OSError as exc:
        raise AcceptanceFailure("SOURCE_SNAPSHOT_UNAVAILABLE") from exc
    identities_tuple = tuple(sorted(identities, key=lambda item: item.path))
    aggregate = _canonical_digest(
        {"files": [item.model_dump(mode="json") for item in identities_tuple]}
    )
    return SourceContentSnapshot(
        scope=tuple(sorted(source_scope)),
        files=identities_tuple,
        aggregate_sha256=aggregate,
        verification_status="verified",
    )


def _safe_protocol_status(
    raw: str,
) -> Literal["DRAFT_PENDING_OWNER_APPROVAL", "APPROVED", "UNKNOWN"]:
    normalized = raw.strip().casefold()
    if "draft" in normalized and "pending" in normalized:
        return "DRAFT_PENDING_OWNER_APPROVAL"
    if normalized == "approved":
        return "APPROVED"
    return "UNKNOWN"


def configured_protocol_input_paths() -> tuple[Path, Path]:
    """Return the configured protocol inputs after checking any supplied hashes.

    Release acceptance can provide the two owner-held protocol documents from
    outside the source archive. The configuration is all-or-none and both
    external files must match their declared SHA-256 values.
    """
    values = {
        PROTOCOL_DOCUMENT_ENV: os.environ.get(PROTOCOL_DOCUMENT_ENV),
        PROTOCOL_DOCUMENT_SHA256_ENV: os.environ.get(PROTOCOL_DOCUMENT_SHA256_ENV),
        METRIC_MATRIX_DOCUMENT_ENV: os.environ.get(METRIC_MATRIX_DOCUMENT_ENV),
        METRIC_MATRIX_DOCUMENT_SHA256_ENV: os.environ.get(METRIC_MATRIX_DOCUMENT_SHA256_ENV),
    }
    if all(value is None for value in values.values()):
        return PROTOCOL_DOCUMENT, METRIC_MATRIX_DOCUMENT
    if not all(values.values()):
        raise AcceptanceFailure("PROTOCOL_EXTERNAL_INPUT_CONFIGURATION_INCOMPLETE")

    paths = (
        Path(values[PROTOCOL_DOCUMENT_ENV] or ""),
        Path(values[METRIC_MATRIX_DOCUMENT_ENV] or ""),
    )
    hashes = (
        values[PROTOCOL_DOCUMENT_SHA256_ENV] or "",
        values[METRIC_MATRIX_DOCUMENT_SHA256_ENV] or "",
    )
    for path, expected_sha256 in zip(paths, hashes, strict=True):
        if not _SHA256_RE.fullmatch(expected_sha256):
            raise AcceptanceFailure("PROTOCOL_EXTERNAL_INPUT_SHA256_INVALID")
        if path.is_symlink() or not path.is_file():
            raise AcceptanceFailure("PROTOCOL_EXTERNAL_INPUT_UNAVAILABLE")
        try:
            actual_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise AcceptanceFailure("PROTOCOL_EXTERNAL_INPUT_UNAVAILABLE") from exc
        if actual_sha256 != expected_sha256:
            raise AcceptanceFailure("PROTOCOL_EXTERNAL_INPUT_CHECKSUM_MISMATCH")
    return paths


def validate_protocol_document(
    path: str | Path | None = None,
    *,
    expected_sha256: str | None = None,
    metric_matrix_path: str | Path | None = None,
    metric_matrix_expected_sha256: str | None = None,
) -> ProtocolValidation:
    """Validate the pinned R5 protocol header and required contract vocabulary."""
    configured_inputs = bool(
        os.environ.get(PROTOCOL_DOCUMENT_ENV)
        or os.environ.get(PROTOCOL_DOCUMENT_SHA256_ENV)
        or os.environ.get(METRIC_MATRIX_DOCUMENT_ENV)
        or os.environ.get(METRIC_MATRIX_DOCUMENT_SHA256_ENV)
    )
    if path is None:
        document_path, configured_matrix_path = configured_protocol_input_paths()
        if configured_inputs:
            expected_sha256 = expected_sha256 or os.environ.get(PROTOCOL_DOCUMENT_SHA256_ENV)
            metric_matrix_expected_sha256 = metric_matrix_expected_sha256 or os.environ.get(
                METRIC_MATRIX_DOCUMENT_SHA256_ENV
            )
    else:
        document_path = Path(path)
        configured_matrix_path = document_path.with_name(METRIC_MATRIX_DOCUMENT.name)
    try:
        raw = document_path.read_bytes()
    except (OSError, UnicodeError) as exc:
        raise AcceptanceFailure("PROTOCOL_DOCUMENT_UNAVAILABLE") from exc
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise AcceptanceFailure("PROTOCOL_DOCUMENT_CHECKSUM_MISMATCH")
    text = raw.decode("utf-8")
    metric_matrix = (
        Path(metric_matrix_path) if metric_matrix_path is not None else configured_matrix_path
    )
    if metric_matrix.is_file() and not metric_matrix.is_symlink():
        try:
            matrix_raw = metric_matrix.read_bytes()
            matrix_digest = hashlib.sha256(matrix_raw).hexdigest()
            if (
                metric_matrix_expected_sha256 is not None
                and matrix_digest != metric_matrix_expected_sha256
            ):
                raise AcceptanceFailure("METRIC_MATRIX_CHECKSUM_MISMATCH")
            text += "\n" + matrix_raw.decode("utf-8")
        except AcceptanceFailure:
            raise
        except (OSError, UnicodeError) as exc:
            if metric_matrix_expected_sha256 is not None:
                raise AcceptanceFailure("METRIC_MATRIX_UNAVAILABLE") from exc
    elif metric_matrix_expected_sha256 is not None:
        raise AcceptanceFailure("METRIC_MATRIX_UNAVAILABLE")
    id_match = re.search(r"^\| Protocol ID \| `([^`]+)` \|$", text, re.MULTILINE)
    version_match = re.search(r"^\| Version \| `([^`]+)` \|$", text, re.MULTILINE)
    status_match = re.search(r"^\| Status \| `([^`]+)` \|$", text, re.MULTILINE)
    errors: list[str] = []
    protocol_id = id_match.group(1) if id_match else ""
    version = version_match.group(1) if version_match else ""
    status = _safe_protocol_status(status_match.group(1) if status_match else "")
    if protocol_id != R5_EVALUATION_PROTOCOL_ID:
        errors.append("protocol_id_mismatch")
    if version != R5_EVALUATION_PROTOCOL_VERSION:
        errors.append("protocol_version_mismatch")
    if status == "UNKNOWN":
        errors.append("protocol_status_missing_or_unknown")
    for metric in REQUIRED_METRICS:
        if metric not in text:
            errors.append(f"metric_missing:{metric}")
    for rule in (
        "expected sample IDs",
        "NOT_APPLICABLE",
        "NOT_EVALUABLE",
        "Wilson",
        "McNemar",
        "Holm",
    ):
        if rule not in text:
            errors.append(f"protocol_rule_missing:{rule}")
    return ProtocolValidation(
        protocol_id=protocol_id or R5_EVALUATION_PROTOCOL_ID,
        protocol_version=version or R5_EVALUATION_PROTOCOL_VERSION,
        specification_id=PROTOCOL_SPECIFICATION_ID,
        specification_sha256=PROTOCOL_SPECIFICATION_SHA256,
        document_sha256=digest,
        document_status=status,
        structural_valid=not errors,
        owner_approved=False,
        errors=tuple(errors),
        warnings=(
            "owner approval is separate from structural validation",
            "Markdown lexical checks do not authenticate arbitrary document semantics",
        ),
    )


def _verify_trusted_approval_binding(
    plan: AcceptancePlan,
    record: TrustedApprovalRecord,
) -> None:
    """Verify approval-record content, not merely caller-supplied digest strings."""

    computed_plan_identity = compute_acceptance_plan_identity(plan)
    if plan.plan_identity_sha256 != computed_plan_identity:
        raise AcceptanceFailure("ACCEPTANCE_PLAN_IDENTITY_MISMATCH")
    if record.content_sha256 != plan.approval_record_sha256:
        raise AcceptanceFailure("APPROVAL_RECORD_CHECKSUM_MISMATCH")
    if record.approved_plan_identity_sha256 != computed_plan_identity:
        raise AcceptanceFailure("APPROVAL_PLAN_IDENTITY_MISMATCH")
    expected_paths = tuple(
        sorted(str(Path(path).expanduser().resolve()) for path in plan.permitted_artifact_paths)
    )
    record_paths = tuple(
        sorted(str(Path(path).expanduser().resolve()) for path in record.permitted_artifact_paths)
    )
    comparisons: tuple[tuple[Any, Any], ...] = (
        (record.protocol_id, plan.protocol_id),
        (record.protocol_version, plan.protocol_version),
        (record.protocol_document_sha256, plan.protocol_document_sha256),
        (record.dataset_id, plan.dataset_id),
        (record.dataset_version, plan.dataset_version),
        (record.eligibility, plan.eligibility),
        (record.dataset_sha256, plan.dataset_sha256),
        (record.prediction_sha256, plan.prediction_sha256),
        (record.model_name, plan.model_name),
        (record.model_revision, plan.model_revision),
        (record.prompt_version, plan.prompt_version),
        (record.adapter_id, plan.adapter_id),
        (record.adapter_sha256, plan.adapter_sha256),
        (record.tokenizer_revision, plan.tokenizer_revision),
        (record.ontology_identity, plan.ontology_identity),
        (record.index_identity, plan.index_identity),
        (record_paths, expected_paths),
    )
    if any(left != right for left, right in comparisons):
        raise AcceptanceFailure("APPROVAL_SCOPE_MISMATCH")


def validate_acceptance_plan(
    plan: AcceptancePlan,
    *,
    trusted_approval_anchor: str | None = None,
    trusted_plan_identity: str | None = None,
    trusted_approval_record_path: str | Path | None = None,
    protocol_validation: ProtocolValidation | None = None,
) -> ProtocolValidation:
    """Validate a plan without treating plan content as an authority grant."""
    configured_protocol_path, configured_matrix_path = configured_protocol_input_paths()
    uses_configured_protocol = (
        Path(plan.protocol_document).expanduser().resolve()
        == configured_protocol_path.expanduser().resolve()
    )

    def validate_plan_document() -> ProtocolValidation:
        return validate_protocol_document(
            plan.protocol_document,
            expected_sha256=plan.protocol_document_sha256,
            metric_matrix_path=configured_matrix_path if uses_configured_protocol else None,
            metric_matrix_expected_sha256=(
                os.environ.get(METRIC_MATRIX_DOCUMENT_SHA256_ENV)
                if uses_configured_protocol
                else None
            ),
        )

    protocol = protocol_validation or validate_plan_document()
    if protocol_validation is not None:
        checked = validate_plan_document()
        if protocol != checked:
            raise AcceptanceFailure("PROTOCOL_VALIDATION_IDENTITY_MISMATCH")
    if not protocol.structural_valid:
        raise AcceptanceFailure("PROTOCOL_STRUCTURAL_VALIDATION_FAILED")
    if (
        protocol.protocol_id != plan.protocol_id
        or protocol.protocol_version != plan.protocol_version
    ):
        raise AcceptanceFailure("PROTOCOL_IDENTITY_MISMATCH")
    if protocol.specification_id != PROTOCOL_SPECIFICATION_ID or (
        protocol.specification_sha256 != PROTOCOL_SPECIFICATION_SHA256
    ):
        raise AcceptanceFailure("PROTOCOL_SPECIFICATION_IDENTITY_MISMATCH")
    if plan.mode is AcceptanceMode.HERMETIC:
        if protocol.document_status != "DRAFT_PENDING_OWNER_APPROVAL":
            raise AcceptanceFailure("HERMETIC_PROTOCOL_STATUS_MISMATCH")
        return protocol
    if protocol.document_status != "APPROVED":
        raise AcceptanceFailure("PROTOCOL_OWNER_APPROVAL_REQUIRED")
    if plan.protocol_document_sha256 is None:
        raise AcceptanceFailure("PROTOCOL_DOCUMENT_CHECKSUM_REQUIRED")
    if not plan.permitted_artifact_paths:
        raise AcceptanceFailure("PERMITTED_ARTIFACT_PATHS_REQUIRED")
    if not plan.ontology_identity or not plan.index_identity:
        raise AcceptanceFailure("ONTOLOGY_OR_INDEX_IDENTITY_REQUIRED")
    if trusted_approval_record_path is None:
        raise AcceptanceFailure("TRUSTED_APPROVAL_RECORD_REQUIRED")
    record = load_trusted_approval_record(trusted_approval_record_path)
    if trusted_approval_anchor is not None:
        if not _SHA256_RE.fullmatch(trusted_approval_anchor):
            raise AcceptanceFailure("OWNER_APPROVAL_ANCHOR_INVALID")
        if trusted_approval_anchor != record.content_sha256:
            raise AcceptanceFailure("OWNER_APPROVAL_ANCHOR_MISMATCH")
    if trusted_plan_identity is not None:
        if not _SHA256_RE.fullmatch(trusted_plan_identity):
            raise AcceptanceFailure("TRUSTED_PLAN_IDENTITY_INVALID")
        if trusted_plan_identity != record.approved_plan_identity_sha256:
            raise AcceptanceFailure("TRUSTED_PLAN_IDENTITY_MISMATCH")
    _verify_trusted_approval_binding(plan, record)
    # The manifest v1 contract truthfully remains draft-status. Approval is
    # represented in this separate acceptance envelope, never by mutating it.
    return protocol.model_copy(update={"owner_approved": True})


def _comparison_sort_key(item: ComparisonInput) -> tuple[float, str]:
    return (item.p_value if item.p_value is not None else 2.0, item.comparison_id)


def holm_bonferroni(
    comparisons: Sequence[ComparisonInput], *, alpha: float = 0.05
) -> tuple[HolmComparison, ...]:
    """Apply deterministic Holm correction, preserving input order and ties."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one")
    applicable = [item for item in comparisons if item.applicable and item.p_value is not None]
    if len({item.comparison_id for item in comparisons}) != len(comparisons):
        raise ValueError("comparison IDs must be unique")
    ordered = sorted(applicable, key=_comparison_sort_key)
    adjusted_by_id: dict[str, float] = {}
    running_max = 0.0
    total = len(ordered)
    for rank, item in enumerate(ordered):
        assert item.p_value is not None
        running_max = max(running_max, min(1.0, (total - rank) * item.p_value))
        adjusted_by_id[item.comparison_id] = running_max
    return tuple(
        HolmComparison(
            comparison_id=item.comparison_id,
            p_value=item.p_value,
            adjusted_p_value=adjusted_by_id.get(item.comparison_id),
            status=("APPLICABLE" if item.comparison_id in adjusted_by_id else "NOT_APPLICABLE"),
            reject_at_alpha=(
                adjusted_by_id.get(item.comparison_id, 1.0) <= alpha
                if item.comparison_id in adjusted_by_id
                else False
            ),
        )
        for item in comparisons
    )


def _statistical_report(
    run_record: RunRecord,
    *,
    comparisons: Sequence[ComparisonInput] = (),
) -> dict[str, Any]:
    report = run_record.report
    binary: dict[str, Any] = {}
    for metric_name in ("generation_success_rate", "parse_success_rate", "ontology_valid_rate_v1"):
        metric = report.operational_metrics.get(metric_name)
        if metric is None:
            continue
        binary[metric_name] = {
            "successes": metric.counts.tp,
            "total": metric.denominator,
            "wilson_ci95": wilson_interval(metric.counts.tp, metric.denominator),
            "method": "wilson_95_binary_proportion",
            "independent_units": metric.denominator,
        }
    paired_results: list[dict[str, Any]] = []
    holm_inputs_by_id: dict[str, ComparisonInput] = {
        item.comparison_id: item for item in comparisons
    }
    for comparison in comparisons:
        if not comparison.applicable:
            paired_results.append(
                {
                    "comparison_id": comparison.comparison_id,
                    "status": "NOT_APPLICABLE",
                    "method": "not_executed",
                    "limitations": ["Comparison was predeclared as not applicable."],
                }
            )
            continue
        if comparison.left_rows is None or comparison.right_rows is None:
            paired_results.append(
                {
                    "comparison_id": comparison.comparison_id,
                    "status": (
                        "EXTERNAL_PRECOMPUTED_UNVERIFIED"
                        if comparison.p_value is not None
                        else "NOT_APPLICABLE"
                    ),
                    "method": "not_executed",
                    "p_value": comparison.p_value,
                    "limitations": ["No paired observations were supplied to this offline run."],
                }
            )
            continue
        try:
            first_row = comparison.left_rows[0] if comparison.left_rows else None
            if isinstance(first_row, PairedMicroF1Count):
                if not all(isinstance(row, PairedMicroF1Count) for row in comparison.right_rows):
                    raise ScoringError(
                        "paired micro-F1 comparisons require count rows on both sides"
                    )
                paired_micro = paired_micro_f1_cluster_bootstrap(
                    comparison.left_rows,
                    comparison.right_rows,
                    resamples=comparison.resamples,
                    seed=comparison.seed,
                )
                paired_dump = paired_micro.model_dump(mode="json")
                paired_dump.update(
                    {
                        "comparison_id": comparison.comparison_id,
                        "status": paired_micro.status,
                        "observations": len(comparison.left_rows),
                        "cluster_count": paired_micro.cluster_count,
                    }
                )
                paired_results.append(paired_dump)
                continue
            paired = paired_inference(
                comparison.left_rows,
                comparison.right_rows,
                left_model=comparison.left_model or "left",
                right_model=comparison.right_model or "right",
                metric=comparison.metric,
                parent_ids=comparison.parent_ids,
                resamples=comparison.resamples,
                seed=comparison.seed,
            )
        except (ScoringError, ValueError) as exc:
            paired_results.append(
                {
                    "comparison_id": comparison.comparison_id,
                    "status": "UNSUPPORTED",
                    "method": "not_executed",
                    "observations": len(comparison.left_rows),
                    "limitations": [f"paired inference rejected inputs: {type(exc).__name__}"],
                }
            )
            continue
        paired_dump = paired.model_dump(mode="json")
        paired_dump.update(
            {
                "comparison_id": comparison.comparison_id,
                "status": "APPLICABLE",
                "observations": len(comparison.left_rows),
                "cluster_count": paired.cluster_count,
                "limitations": (
                    []
                    if paired.method in {"exact_mcnemar", "cluster_bootstrap"}
                    else ["Inferential uncertainty is unknown for incomplete parent lineage."]
                ),
            }
        )
        paired_results.append(paired_dump)
        if paired.exact_two_sided_p_value is not None:
            holm_inputs_by_id[comparison.comparison_id] = comparison.model_copy(
                update={"p_value": paired.exact_two_sided_p_value}
            )
    holm_inputs = tuple(holm_inputs_by_id.values())
    return {
        "binary_rates": binary,
        "f1_intervals": "NOT_APPLICABLE",
        "paired_comparisons": paired_results or "NOT_APPLICABLE",
        "holm": [item.model_dump(mode="json") for item in holm_bonferroni(holm_inputs)],
        "holm_policy": "predeclared_family_only",
        "parent_cluster_count": report.parent_cluster_count,
        "parent_cluster_policy": (
            "NOT_APPLICABLE_SINGLE_RUN"
            if report.parent_cluster_count <= 1
            else "cluster_bootstrap_seed_42"
        ),
    }


def _prediction_records(provider: OfflinePredictionProvider) -> Iterable[StudentPrediction]:
    values = getattr(provider, "_predictions", None)
    if isinstance(values, Mapping):
        values = values.values()
    for item in values or ():
        if isinstance(item, StudentPrediction):
            yield item


def verify_runtime_ontology_parity(
    provider: OfflinePredictionProvider,
    validator: OntologyValidator,
) -> None:
    """Reject stale or contradictory stored StudentPrediction validation results."""
    for prediction in _prediction_records(provider):
        if prediction.graph is None:
            if prediction.status in {
                StudentPredictionStatus.VALID,
                StudentPredictionStatus.ONTOLOGY_INVALID,
            }:
                raise AcceptanceFailure("ONTOLOGY_VALIDATION_PAYLOAD_MISSING")
            continue
        runtime = validator.validate(prediction.graph)
        if prediction.validation is None or prediction.validation.model_dump(
            mode="json"
        ) != runtime.model_dump(mode="json"):
            raise AcceptanceFailure("ONTOLOGY_VALIDATION_IDENTITY_MISMATCH")
        if prediction.status is StudentPredictionStatus.VALID and not runtime.is_valid:
            raise AcceptanceFailure("ONTOLOGY_VALIDITY_STATUS_MISMATCH")
        if prediction.status is StudentPredictionStatus.ONTOLOGY_INVALID and runtime.is_valid:
            raise AcceptanceFailure("ONTOLOGY_INVALID_STATUS_MISMATCH")


def _artifact(path: Path, role: str) -> AcceptanceArtifact:
    digest, size = _sha256_file(path)
    # Reports carry only a basename; the manifest separately records a safe
    # relative artifact path.  Absolute local paths are not acceptance data.
    return AcceptanceArtifact(role=role, path=path.name, sha256=digest, size_bytes=size)


def _bounded_rate(numerator: int, denominator: int | None) -> float | None:
    if denominator is None or denominator <= 0:
        return None
    return min(1.0, max(0.0, numerator / denominator))


def _safe_aggregate_error_analyses(analysis: Any) -> tuple[ErrorAggregationReport, str | None]:
    """Aggregate error output while preserving strict, bounded denominators.

    R5-05-05 aggregation is reused first.  A malformed category slice must
    not turn an otherwise valid evaluation into an opaque execution failure;
    the fallback emits a conservative overall group and an explicit
    limitation, never silently relabeling the output as a full aggregate.
    """

    try:
        return aggregate_error_analyses(analysis), None
    except (ValidationError, ValueError, TypeError) as exc:
        errors = list(analysis.errors)
        summaries = list(analysis.sample_summaries)
        categories: dict[str, int] = {}
        for error in errors:
            category = error.primary_category.value
            categories[category] = categories.get(category, 0) + 1
        confirmed = sum(1 for item in errors if item.is_confirmed_error)
        unverifiable = len(errors) - confirmed
        semantic_samples = sum(1 for item in summaries if item.has_semantic_error)
        available = "available" if analysis.applicable_samples else "partial"
        total = analysis.total_analyzed_samples
        parsed = analysis.parsed_applicable_samples
        cond = _bounded_rate(confirmed, parsed or analysis.applicable_samples)
        overall = AggregatedErrorGroup(
            group_dimension="overall",
            group_key="all",
            evaluation_availability=available,
            limitation_note=(
                "Detailed aggregation fallback used after a protected category denominator "
                f"validation error ({type(exc).__name__}); category slices are unavailable."
            ),
            dataset_ids=[analysis.dataset_id],
            dataset_versions=[analysis.dataset_version],
            splits=[analysis.split],
            eligibilities=[analysis.eligibility],
            configuration_references=(
                [analysis.configuration_reference] if analysis.configuration_reference else []
            ),
            total_samples_denominator=total,
            applicable_samples_denominator=analysis.applicable_samples,
            parsed_applicable_samples_denominator=parsed,
            unavailable_sample_count=analysis.unavailable_gold_samples,
            operational_failure_count=analysis.operational_failure_samples,
            samples_with_errors_count=analysis.samples_with_errors,
            samples_with_semantic_errors_count=semantic_samples,
            unique_incident_count=analysis.unique_incident_count,
            confirmed_incident_count=confirmed,
            unverifiable_incident_count=unverifiable,
            primary_incident_count=confirmed,
            secondary_assignment_count=0,
            category_assignment_count=analysis.category_assignment_count,
            confirmed_assignment_count=analysis.confirmed_assignment_count,
            unverifiable_assignment_count=analysis.unverifiable_assignment_count,
            automatic_unverified_count=sum(
                1 for item in errors if item.verification_status is VerificationStatus.UNVERIFIED
            ),
            human_verified_count=sum(
                1 for item in errors if item.verification_status is VerificationStatus.VERIFIED
            ),
            category_counts=categories,
            primary_category_counts=categories,
            error_rate_over_expected=_bounded_rate(confirmed, total),
            semantic_error_rate_over_parsed_applicable=_bounded_rate(semantic_samples, parsed),
            conditional_affected_sample_rate=cond,
            verified_error_rate=_bounded_rate(
                sum(
                    1 for item in errors if item.verification_status is VerificationStatus.VERIFIED
                ),
                analysis.unique_incident_count,
            ),
            incidents_per_expected_sample=_bounded_rate(confirmed, total),
            incidents_per_applicable_sample=_bounded_rate(confirmed, parsed),
        )
        return (
            ErrorAggregationReport(
                run_ids=[analysis.run_id],
                overall=overall,
                unavailable_dimensions=list(analysis.unavailable_dimensions),
                comparability_warnings=[
                    "Fallback overall aggregation used; category-level denominators require review."
                ],
            ),
            "error_aggregation_fallback",
        )


def _load_regression_evidence(path: Path | None) -> dict[str, Any]:
    """Load optional sanitized regression evidence without inventing results."""

    if path is None:
        return {
            "status": "NOT_PROVIDED",
            "authenticity": "not_authenticated_external_evidence",
            "commands": [],
            "results": [],
            "exclusions": [],
            "limitations": ["No regression command evidence was supplied to this run."],
        }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AcceptanceFailure("REGRESSION_EVIDENCE_INVALID") from exc
    if not isinstance(payload, dict):
        raise AcceptanceFailure("REGRESSION_EVIDENCE_INVALID")
    allowed = {"status", "commands", "results", "warnings", "exclusions", "environment"}

    def sanitize(value: Any) -> Any:
        if isinstance(value, str):
            value = re.sub(r"/(?:Users|private|tmp|var)/[^\s'\"]+", "<path>", value)
            value = re.sub(
                r"(?i)((?:secret|token|password|api[_-]?key))=\S+",
                r"\1=<redacted>",
                value,
            )
            return value[:2_000]
        if isinstance(value, list):
            return [sanitize(item) for item in value[:200]]
        if isinstance(value, dict):
            return {str(key)[:128]: sanitize(item) for key, item in list(value.items())[:200]}
        return value

    sanitized: dict[str, Any] = {key: sanitize(payload.get(key, [])) for key in allowed}
    sanitized["authenticity"] = "not_authenticated_external_evidence"
    sanitized["source_file"] = path.name
    return sanitized


def _write_human_report(result: AcceptanceResult, path: Path) -> None:
    protocol_evidence = (
        "PASS" if result.protocol and result.protocol.structural_valid else "NOT_RUN"
    )
    snapshot_evidence = "PASS" if result.dataset and result.predictions else "NOT_RUN"
    execution_evidence = "PASS" if result.status is AcceptanceStatus.COMPLETED else "NOT_RUN"
    manifest_evidence = "PASS" if result.manifest_verification.get("passed") else "NOT_RUN"
    lines = [
        "# R5-05-07 Track A Acceptance Report",
        "",
        f"- mode: `{result.mode.value}`",
        f"- status: `{result.status.value}`",
        f"- software verdict: `{result.software_verdict}`",
        f"- scientific verdict: `{result.scientific_verdict}`",
        f"- source commit: `{result.source_commit or 'UNAVAILABLE'}`",
        f"- dirty worktree: `{result.source_snapshot.get('is_dirty', 'UNAVAILABLE')}`",
        f"- source snapshot identity: `{result.source_snapshot.get('identity', 'UNAVAILABLE')}`",
        "- source content verification: "
        f"`{result.source_snapshot.get('content_verification', 'UNAVAILABLE')}`",
        f"- source scope files: `{len(result.source_snapshot.get('files', []))}`",
        f"- run ID: `{result.run_id or 'NOT_RUN'}`",
        f"- lifecycle: `{result.run_lifecycle.get('status', 'NOT_RUN')}`",
        f"- prediction health: `{result.run_lifecycle.get('prediction_health', 'NOT_RUN')}`",
        "",
        "Scientific acceptance remains blocked unless a separate owner-approved "
        "validation plan and independent dataset are supplied.",
        "",
        "## Software integration evidence",
        "",
        f"- protocol structural validation: `{protocol_evidence}`",
        f"- authorized snapshot binding: `{snapshot_evidence}`",
        f"- EvaluationHarness execution: `{execution_evidence}`",
        f"- manifest structural/byte/semantic verification: `{manifest_evidence}`",
        "- scientific provenance envelope: "
        f"`{result.scientific_provenance.get('execution_status', 'NOT_RUN')}`",
        f"- generated artifact count: `{len(result.artifacts)}`",
        "- statistical scope: binary Wilson intervals only; F1 intervals and single-run "
        "paired comparisons are `NOT_APPLICABLE`",
        f"- regression evidence: `{result.regression_evidence.get('status', 'NOT_PROVIDED')}`",
        "",
        "## Artifact identities",
        "",
        "| Role | Path | SHA-256 | Size |",
        "| --- | --- | --- | ---: |",
    ]
    artifacts = [item for item in (result.dataset, result.predictions) if item is not None]
    artifacts.extend(result.artifacts.values())
    for item in artifacts:
        lines.append(f"| {item.role} | `{item.path}` | `{item.sha256}` | {item.size_bytes} |")
    if result.failure_code:
        lines.extend(["", f"- failure code: `{result.failure_code}`"])
    if result.regression_evidence:
        lines.extend(
            [
                "",
                "## Regression evidence",
                "",
                "Evidence is reported as supplied to this run and is not cryptographically "
                "authenticated by this acceptance envelope.",
                f"- status: `{result.regression_evidence.get('status', 'UNKNOWN')}`",
                f"- commands: `{len(result.regression_evidence.get('commands', []))}`",
                f"- results: `{len(result.regression_evidence.get('results', []))}`",
                f"- exclusions: `{len(result.regression_evidence.get('exclusions', []))}`",
            ]
        )
    lines.extend(["", "No scientific performance claim is made by this Track A result.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _base_result(mode: AcceptanceMode, *, failure_code: str | None = None) -> AcceptanceResult:
    return AcceptanceResult(
        mode=mode,
        status=AcceptanceStatus.BLOCKED if failure_code else AcceptanceStatus.FAILED,
        software_verdict=(
            "R5_05_07_SOFTWARE_INTEGRATION_INCOMPLETE" if failure_code else "NOT_RUN"
        ),
        failure_code=failure_code,
    )


def execute_acceptance(
    plan: AcceptancePlan,
    *,
    gold_path: Path,
    prediction_path: Path,
    output_dir: Path,
    trusted_approval_anchor: str | None = None,
    trusted_plan_identity: str | None = None,
    trusted_approval_record_path: Path | None = None,
    repo_root: Path | None = None,
    comparisons: Sequence[ComparisonInput] = (),
    regression_evidence_path: Path | None = None,
    scientific_authorization: object | None = None,
) -> AcceptanceResult:
    """Execute one authorized offline integration run and write its evidence."""
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_names = (
        "acceptance_result.json",
        "acceptance_report.md",
        "run_record.json",
        "error_cases.json",
        "detailed_errors.json",
        "detailed_errors.csv",
        "aggregated_errors.json",
        "aggregated_errors.csv",
        "unavailable_dimensions.json",
        "unavailable_dimensions.csv",
        "evaluation_manifest.json",
        "scientific_provenance_envelope.json",
        "scientific_scoring_report.json",
    )
    if any((output_dir / name).exists() for name in output_names):
        return _base_result(plan.mode, failure_code="OUTPUT_EXISTS")
    result_path = output_dir / "acceptance_result.json"
    report_path = output_dir / "acceptance_report.md"
    regression_evidence: dict[str, Any] = {}
    try:
        regression_evidence = _load_regression_evidence(regression_evidence_path)
        for candidate in (gold_path, prediction_path):
            if candidate.is_symlink():
                raise AcceptanceFailure("INPUT_SYMLINK_REJECTED")
            if candidate.resolve().is_relative_to(output_dir):
                raise AcceptanceFailure("INPUT_OUTPUT_COLLISION")
        protocol = validate_acceptance_plan(
            plan,
            trusted_approval_anchor=trusted_approval_anchor,
            trusted_plan_identity=trusted_plan_identity,
            trusted_approval_record_path=trusted_approval_record_path,
        )
        if plan.mode is AcceptanceMode.SCIENTIFIC and comparisons:
            # A comparison requires separately authorized prediction snapshots
            # for every participating condition.  The single-snapshot acceptance
            # boundary must not treat caller-supplied rows or aggregate scores as
            # trusted evidence, so multi-condition comparison is fail-closed here.
            raise AcceptanceFailure("SCIENTIFIC_COMPARISON_AUTHORIZATION_REQUIRED")
        source_snapshot = capture_source_content_snapshot(repo_root)
        scientific_source_snapshot = None
        if plan.mode is AcceptanceMode.SCIENTIFIC:
            if scientific_authorization is None:
                raise AcceptanceFailure("SCIENTIFIC_ACCEPTANCE_REQUIRES_OWNER_DATA_EXECUTION")
            from medtext2kg.evaluation.scientific_readiness import (
                capture_track_b_source_snapshot,
                verify_scientific_execution_authorization,
            )

            scientific_source_snapshot = capture_track_b_source_snapshot(repo_root)
            verify_scientific_execution_authorization(
                scientific_authorization,
                plan=plan,
                source_snapshot=scientific_source_snapshot,
            )
        else:
            if not plan.dataset_id.casefold().startswith("synthetic"):
                raise AcceptanceFailure("HERMETIC_DATASET_NOT_EXPLICITLY_SYNTHETIC")
            if plan.index_identity:
                raise AcceptanceFailure("INDEX_IDENTITY_UNVERIFIED")

        permitted = {
            str(Path(path).expanduser().resolve()) for path in plan.permitted_artifact_paths
        }
        actual_inputs = {
            str(gold_path.expanduser().resolve()),
            str(prediction_path.expanduser().resolve()),
        }
        if permitted and actual_inputs != permitted:
            raise AcceptanceFailure("AUTHORIZED_ARTIFACT_PATH_MISMATCH")

        auth = authorize_evaluation_dataset(gold_path)
        if auth.dataset_id != plan.dataset_id or auth.dataset_version != plan.dataset_version:
            raise AcceptanceFailure("DATASET_REGISTRY_IDENTITY_MISMATCH")
        if auth.eligibility != plan.eligibility:
            raise AcceptanceFailure("DATASET_REGISTRY_ELIGIBILITY_MISMATCH")
        pred_auth = authorize_prediction_path(prediction_path, expected_dataset_id=plan.dataset_id)
        if pred_auth.dataset_id != plan.dataset_id:
            raise AcceptanceFailure("PREDICTION_REGISTRY_IDENTITY_MISMATCH")
        if pred_auth.eligibility != plan.eligibility:
            raise AcceptanceFailure("PREDICTION_REGISTRY_ELIGIBILITY_MISMATCH")

        gold, binding = load_authorized_gold_dataset_with_provenance(gold_path, repo_root=repo_root)
        provider, prediction_provenance = load_offline_predictions_with_provenance(
            prediction_path, expected_dataset_id=gold.dataset_id, repo_root=repo_root
        )
        if gold.dataset_id != plan.dataset_id or gold.dataset_version != plan.dataset_version:
            raise AcceptanceFailure("DATASET_PAYLOAD_IDENTITY_MISMATCH")
        if gold.split != plan.split:
            raise AcceptanceFailure("DATASET_SPLIT_IDENTITY_MISMATCH")
        if (
            binding.dataset_sha256
            and plan.dataset_sha256
            and binding.dataset_sha256 != plan.dataset_sha256
        ):
            raise AcceptanceFailure("DATASET_SNAPSHOT_CHECKSUM_MISMATCH")
        if (
            prediction_provenance.prediction_sha256
            and plan.prediction_sha256
            and prediction_provenance.prediction_sha256 != plan.prediction_sha256
        ):
            raise AcceptanceFailure("PREDICTION_SNAPSHOT_CHECKSUM_MISMATCH")

        validator = OntologyValidator()
        verify_runtime_ontology_parity(provider, validator)
        config = EvaluationRunConfig(
            model_name=plan.model_name,
            model_revision=plan.model_revision,
            prompt_version=plan.prompt_version,
            dataset_id=gold.dataset_id,
            dataset_version=gold.dataset_version,
            split=gold.split,
            eligibility=gold.eligibility,
            inference_config=plan.inference_config,
        )
        pre_run = capture_pre_run_provenance(
            config,
            gold,
            dataset_binding=binding,
            provider=provider,
            prediction_provenance=prediction_provenance,
            validator=validator,
            adapter_id=plan.adapter_id,
            adapter_sha256=plan.adapter_sha256,
            tokenizer_revision=plan.tokenizer_revision,
            index_identity=plan.index_identity,
            repo_root=repo_root,
        )
        harness = EvaluationHarness()
        run_record = harness.run_evaluation(gold, provider, config)
        scientific_report: ScientificEvaluationReport | None = None
        scientific_scoring_path: Path | None = None
        if plan.scientific_methodology is not None:
            scientific_report = harness.run_scientific_evaluation(
                gold,
                provider,
                plan.scientific_methodology.evaluation_scope,
            )
            scientific_scoring_path = output_dir / "scientific_scoring_report.json"
            atomic_write_json(scientific_scoring_path, scientific_report)
        analysis = ErrorAnalyzer().analyze(gold, run_record)
        aggregation, aggregation_note = _safe_aggregate_error_analyses(analysis)

        output_dir.mkdir(parents=True, exist_ok=True)
        run_path = output_dir / "run_record.json"
        error_cases_path = output_dir / "error_cases.json"
        try:
            atomic_write_json(run_path, run_record)
            from medtext2kg.evaluation.harness import export_error_cases

            export_error_cases(run_record.report, output_path=error_cases_path)
            bundle = export_error_analysis_bundle(analysis, output_dir, aggregation=aggregation)
        except (OSError, ScoringError, ValueError, ValidationError, RuntimeError) as exc:
            raise AcceptanceFailure("ARTIFACT_EXPORT_FAILED") from exc
        artifact_paths: dict[ArtifactRole, Path] = {
            "run_record_json": run_path,
            "error_cases_json": error_cases_path,
            **{role: path for role, path in bundle.items()},
        }
        if scientific_scoring_path is not None:
            artifact_paths["scientific_scoring_json"] = scientific_scoring_path
        try:
            manifest = finalize_evaluation_manifest(
                pre_run,
                run_record,
                error_analysis=analysis,
                error_aggregation=aggregation,
                artifact_paths=artifact_paths,
                artifact_base_dir=output_dir,
                required_artifact_roles=tuple(artifact_paths),
            )
        except (OSError, ScoringError, ValueError, ValidationError, RuntimeError) as exc:
            raise AcceptanceFailure("MANIFEST_FINALIZATION_FAILED") from exc
        manifest_path = output_dir / "evaluation_manifest.json"
        try:
            export_evaluation_manifest_json(manifest, manifest_path)
            loaded_manifest = load_evaluation_manifest_json(manifest_path)
            validate_evaluation_manifest(
                loaded_manifest,
                run_record=run_record,
                error_analysis=analysis,
            )
        except (OSError, ScoringError, ValueError, ValidationError, RuntimeError) as exc:
            raise AcceptanceFailure("MANIFEST_VERIFICATION_FAILED") from exc
        verification = verify_manifest_artifacts(loaded_manifest, base_dir=output_dir)
        if not verification.passed:
            raise AcceptanceFailure("MANIFEST_VERIFICATION_FAILED")
        final_source_snapshot = capture_source_content_snapshot(repo_root)
        if final_source_snapshot.aggregate_sha256 != source_snapshot.aggregate_sha256:
            raise AcceptanceFailure("SOURCE_CONTENT_CHANGED_DURING_EXECUTION")
        if plan.mode is AcceptanceMode.SCIENTIFIC:
            from medtext2kg.evaluation.scientific_readiness import (
                capture_track_b_source_snapshot,
                verify_scientific_execution_authorization,
            )

            final_scientific_source_snapshot = capture_track_b_source_snapshot(repo_root)
            if (
                scientific_source_snapshot is None
                or final_scientific_source_snapshot != scientific_source_snapshot
            ):
                raise AcceptanceFailure("SOURCE_CONTENT_CHANGED_DURING_EXECUTION")
            verify_scientific_execution_authorization(
                scientific_authorization,
                plan=plan,
                source_snapshot=final_scientific_source_snapshot,
            )

        lifecycle_completed = loaded_manifest.lifecycle.status == "completed"

        source_commit = pre_run.source.git_commit
        artifact_results = {role: _artifact(path, role) for role, path in artifact_paths.items()}
        artifact_results["manifest_json"] = _artifact(manifest_path, "manifest_json")
        scientific_envelope = None
        scientific_envelope_path = output_dir / "scientific_provenance_envelope.json"
        if plan.mode is AcceptanceMode.SCIENTIFIC:
            from medtext2kg.evaluation.scientific_readiness import (
                PredictionSnapshotProvenance,
                ScientificExecutionAuthorization,
                ScientificProvenanceEnvelope,
                build_scientific_provenance_envelope,
                verify_scientific_provenance_envelope,
            )

            if not isinstance(scientific_authorization, ScientificExecutionAuthorization):
                raise AcceptanceFailure("SCIENTIFIC_AUTHORIZATION_REQUIRED")
            if prediction_provenance.prediction_sha256 is None:
                raise AcceptanceFailure("PREDICTION_SNAPSHOT_CHECKSUM_MISSING")
            prediction_snapshot = PredictionSnapshotProvenance(
                dataset_id=gold.dataset_id,
                dataset_version=gold.dataset_version,
                selected_sample_set_sha256=(
                    loaded_manifest.dataset.canonical_selected_sample_set_sha256
                ),
                prediction_sha256=prediction_provenance.prediction_sha256,
                model_name=plan.model_name,
                model_revision=plan.model_revision,
                adapter_id=plan.adapter_id,
                adapter_sha256=plan.adapter_sha256,
                tokenizer_revision=plan.tokenizer_revision,
                prompt_version=plan.prompt_version,
                inference_config_sha256=_canonical_digest(plan.inference_config),
                run_id=run_record.run_id,
                sample_count=len(gold.records),
                status_counts=dict(run_record.report.status_counts),
            )
            artifact_identity_payload = [
                item.model_dump(mode="json")
                for item in sorted(artifact_results.values(), key=lambda item: item.role)
            ]
            scientific_envelope = build_scientific_provenance_envelope(
                protocol_id=plan.protocol_id,
                protocol_version=plan.protocol_version,
                protocol_document_sha256=plan.protocol_document_sha256 or "0" * 64,
                protocol_specification_sha256=protocol.specification_sha256,
                plan_identity_sha256=plan.plan_identity_sha256 or "0" * 64,
                dataset=gold,
                freeze_manifest=None,
                freeze_identity_sha256=scientific_authorization.freeze_identity_sha256,
                dataset_sha256=scientific_authorization.dataset_sha256,
                prediction=prediction_snapshot,
                model_name=plan.model_name,
                inference_config=plan.inference_config,
                ontology_identity=plan.ontology_identity or "UNAVAILABLE",
                index_identity=plan.index_identity or "UNAVAILABLE",
                statistical_policy=plan.statistical_policy,
                source_content_aggregate_sha256=(
                    scientific_source_snapshot.aggregate_sha256
                    if scientific_source_snapshot is not None
                    else scientific_authorization.source_content_aggregate_sha256
                ),
                scientific_scoring_version=(
                    plan.scientific_methodology.scoring_version
                    if plan.scientific_methodology is not None
                    else None
                ),
                evaluation_scope_identity=(
                    plan.scientific_methodology.evaluation_scope.identity
                    if plan.scientific_methodology is not None
                    else None
                ),
                evaluation_scope_version=(
                    plan.scientific_methodology.evaluation_scope.scope_version
                    if plan.scientific_methodology is not None
                    else None
                ),
                evaluation_metric_identities=(
                    plan.scientific_methodology.metric_identities
                    if plan.scientific_methodology is not None
                    else ()
                ),
                methodology_identity_sha256=(
                    plan.scientific_methodology.identity
                    if plan.scientific_methodology is not None
                    else None
                ),
                approval_record_sha256=scientific_authorization.approval_record_sha256,
                approval_status="APPROVED",
                run_id=run_record.run_id,
                execution_status="COMPLETED" if lifecycle_completed else "BLOCKED",
                lifecycle_status=loaded_manifest.lifecycle.status,
                manifest_sha256=_artifact(manifest_path, "manifest_json").sha256,
                artifact_bundle_sha256=_canonical_digest(artifact_identity_payload),
                scientific_verdict=SCIENTIFIC_BLOCKED,
                model_revision=plan.model_revision,
                adapter_id=plan.adapter_id,
                adapter_sha256=plan.adapter_sha256,
                tokenizer_revision=plan.tokenizer_revision,
                prompt_version=plan.prompt_version,
            )
            atomic_write_json(scientific_envelope_path, scientific_envelope)
            try:
                reloaded_envelope = ScientificProvenanceEnvelope.model_validate_json(
                    scientific_envelope_path.read_text(encoding="utf-8")
                )
            except (OSError, UnicodeError, ValidationError) as exc:
                raise AcceptanceFailure("SCIENTIFIC_PROVENANCE_FINALIZATION_FAILED") from exc
            if reloaded_envelope != scientific_envelope:
                raise AcceptanceFailure("SCIENTIFIC_PROVENANCE_VERIFICATION_FAILED")
            envelope_valid, envelope_errors = verify_scientific_provenance_envelope(
                reloaded_envelope,
                expected_plan_identity_sha256=plan.plan_identity_sha256,
                expected_run_id=run_record.run_id,
                expected_manifest_sha256=_artifact(manifest_path, "manifest_json").sha256,
                expected_artifact_bundle_sha256=scientific_envelope.artifact_bundle_sha256,
                expected_approval_record_sha256=scientific_authorization.approval_record_sha256,
                expected_source_content_aggregate_sha256=(
                    scientific_source_snapshot.aggregate_sha256
                    if scientific_source_snapshot is not None
                    else scientific_authorization.source_content_aggregate_sha256
                ),
                expected_methodology_identity_sha256=(
                    plan.scientific_methodology.identity
                    if plan.scientific_methodology is not None
                    else None
                ),
            )
            if not envelope_valid:
                raise AcceptanceFailure(
                    "SCIENTIFIC_PROVENANCE_VERIFICATION_FAILED:" + ",".join(envelope_errors)
                )
            artifact_results["scientific_provenance_envelope_json"] = _artifact(
                scientific_envelope_path, "scientific_provenance_envelope_json"
            )
        metric_results: dict[str, Any] = {
            "protocol_id": run_record.report.protocol_id,
            "protocol_version": run_record.report.protocol_version,
            "scoring_version": run_record.report.scoring_version,
            "entity_full_f1_v1": run_record.report.micro_metrics["entity_full_f1_v1"].model_dump(
                mode="json"
            ),
            "relation_full_f1_v1": run_record.report.micro_metrics[
                "relation_full_f1_v1"
            ].model_dump(mode="json"),
        }
        scientific_metric_results = (
            scientific_report.model_dump(mode="json") if scientific_report is not None else {}
        )
        if scientific_report is not None:
            metric_results["scientific_scoring"] = scientific_metric_results
        for metric_name in (
            "concept_id_exact_accuracy_v1",
            "negation_exact_accuracy_v1",
            "temporality_exact_accuracy_v1",
            "context_complete_f1_v1",
        ):
            metric = run_record.report.micro_metrics.get(metric_name)
            if metric is None:
                metric = getattr(run_record.report, "context_metrics", {}).get(metric_name)
            if metric is not None:
                metric_results[metric_name] = metric.model_dump(mode="json")
        result = AcceptanceResult(
            mode=plan.mode,
            status=(
                AcceptanceStatus.COMPLETED if lifecycle_completed else AcceptanceStatus.BLOCKED
            ),
            software_verdict=(
                SOFTWARE_VERDICT
                if lifecycle_completed
                else "R5_05_07_SOFTWARE_INTEGRATION_INCOMPLETE"
            ),
            source_commit=source_commit,
            run_id=run_record.run_id,
            protocol=protocol,
            dataset=_artifact(gold_path, "gold_dataset_snapshot"),
            predictions=_artifact(prediction_path, "prediction_snapshot"),
            selected_sample_set_sha256=loaded_manifest.dataset.canonical_selected_sample_set_sha256,
            metrics={
                **metric_results,
                "error_analysis": {
                    "unique_incident_count": analysis.unique_incident_count,
                    "confirmed_incident_count": analysis.confirmed_incident_count,
                    "unverifiable_incident_count": analysis.unverifiable_incident_count,
                },
            },
            scientific_scoring=scientific_metric_results,
            statistics={
                **_statistical_report(run_record, comparisons=comparisons),
                "configuration_identity": {
                    "scientific_config_sha256": pre_run.configuration.scientific_config_sha256,
                    "full_config_identity_sha256": (
                        pre_run.configuration.full_config_identity_sha256
                    ),
                    "configuration_reference": pre_run.configuration.configuration_reference,
                },
                "error_taxonomy": {
                    "id": aggregation.taxonomy_id,
                    "version": aggregation.taxonomy_version,
                },
                "dataset_identity": {
                    "id": loaded_manifest.dataset.dataset_id,
                    "version": loaded_manifest.dataset.dataset_version,
                    "selected_sample_set_sha256": (
                        loaded_manifest.dataset.canonical_selected_sample_set_sha256
                    ),
                },
            },
            artifacts=artifact_results,
            manifest_verification=verification.model_dump(mode="json"),
            run_lifecycle=loaded_manifest.lifecycle.model_dump(mode="json"),
            prediction_outcomes=dict(run_record.report.status_counts),
            source_snapshot={
                "identity": source_snapshot.aggregate_sha256,
                "git_metadata_identity": _canonical_digest(pre_run.source.model_dump(mode="json")),
                "content_identity": source_snapshot.aggregate_sha256,
                "scope": list(source_snapshot.scope),
                "files": [item.model_dump(mode="json") for item in source_snapshot.files],
                "content_verification": source_snapshot.verification_status,
                "git_commit": pre_run.source.git_commit,
                "is_dirty": pre_run.source.is_dirty,
                "availability_status": pre_run.source.availability_status,
            },
            scientific_provenance=(
                scientific_envelope.model_dump(mode="json") if scientific_envelope else {}
            ),
            regression_evidence=regression_evidence,
            failure_code=None if lifecycle_completed else "EVALUATION_INCOMPLETE",
        )
        if aggregation_note:
            result = result.model_copy(
                update={
                    "statistics": {
                        **result.statistics,
                        "error_aggregation": {
                            "status": "FALLBACK_OVERALL_ONLY",
                            "limitation": aggregation_note,
                        },
                    }
                }
            )
    except AcceptanceFailure as exc:
        result = _base_result(plan.mode, failure_code=exc.code)
    except ValidationError:
        result = _base_result(plan.mode, failure_code="WORKFLOW_VALIDATION_FAILED")
    except (ScoringError, OSError, ValueError) as exc:
        message = str(exc).casefold()
        if "sealed" in message:
            failure_code = "SEALED_INPUT_REJECTED"
        elif "not registered" in message or "unregistered" in message:
            failure_code = "UNAUTHORIZED_INPUT"
        elif "eligibility" in message:
            failure_code = "INPUT_ELIGIBILITY_REJECTED"
        elif "final" in message and "manifest" in message:
            failure_code = "MANIFEST_FINALIZATION_FAILED"
        elif "manifest" in message:
            failure_code = "MANIFEST_VERIFICATION_FAILED"
        elif "export" in message or "artifact" in message:
            failure_code = "ARTIFACT_EXPORT_FAILED"
        else:
            failure_code = "ACCEPTANCE_EXECUTION_FAILED"
        result = _base_result(plan.mode, failure_code=failure_code)

    if regression_evidence:
        result = result.model_copy(update={"regression_evidence": regression_evidence})
    atomic_write_json(result_path, result)
    _write_human_report(result, report_path)
    return result


def load_acceptance_plan(path: str | Path) -> AcceptancePlan:
    """Load JSON/YAML into the strict plan schema; unknown approval flags fail closed."""
    import yaml

    try:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return AcceptancePlan.model_validate(payload)
    except Exception as exc:
        raise AcceptanceFailure("ACCEPTANCE_PLAN_INVALID") from exc


__all__ = [
    "ACCEPTANCE_RESULT_ID",
    "ACCEPTANCE_RESULT_VERSION",
    "APPLICABILITY_STATES",
    "AcceptanceArtifact",
    "AcceptanceFailure",
    "AcceptanceMode",
    "AcceptancePlan",
    "AcceptanceResult",
    "AcceptanceStatus",
    "ComparisonInput",
    "DENOMINATOR_RULES",
    "HolmComparison",
    "ProtocolValidation",
    "REQUIRED_METRICS",
    "SCIENTIFIC_BLOCKED",
    "STATISTICS_POLICY",
    "configured_protocol_input_paths",
    "execute_acceptance",
    "holm_bonferroni",
    "load_acceptance_plan",
    "validate_acceptance_plan",
    "validate_protocol_document",
    "verify_runtime_ontology_parity",
]
