"""Authorized, artifact-backed multi-condition scientific comparison.

This module consumes completed scientific condition runs.  It never accepts
caller-provided aggregate counts as evidence: counts are reconstructed from
verified scientific scoring reports whose manifests and provenance envelopes
bind the same frozen Gold population and methodology.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from medtext2kg.evaluation.paired_statistics import (
    PairedMicroF1BootstrapResult,
    PairedMicroF1Count,
    paired_micro_f1_cluster_bootstrap,
)
from medtext2kg.evaluation.provenance import (
    EvaluationManifest,
    load_evaluation_manifest_json,
    verify_manifest_artifacts,
)
from medtext2kg.evaluation.scientific_readiness import (
    ScientificProvenanceEnvelope,
    TrackBSourceIdentityError,
    capture_track_b_source_snapshot,
    verify_scientific_provenance_envelope,
)
from medtext2kg.evaluation.scientific_scoring import (
    SCIENTIFIC_SCORING_IMPLEMENTATION_VERSION,
    ScientificEvaluationReport,
)
from medtext2kg.student.io import atomic_write_json, bytes_sha256

COMPARISON_VERSION = "r5_05_07_scientific_comparison_v1"
COMPARISON_ARTIFACT_VERSION = "r5_05_07_scientific_comparison_artifacts_v1"
PRIMARY_COMPARISON_IDS = (
    "A_vs_B_entity_end_to_end_micro_f1",
    "A_vs_B_relation_end_to_end_micro_f1",
    "B_vs_C1_entity_end_to_end_micro_f1",
    "B_vs_C1_relation_end_to_end_micro_f1",
)
PRIMARY_CONDITIONS = ("A", "B", "C1")
METRIC_ENTITY = "scientific_entity_end_to_end_micro_f1_v1"
METRIC_RELATION = "scientific_relation_end_to_end_micro_f1_v1"
_SHA256 = r"^[0-9a-f]{64}$"
_ISSUED_COMPARISON_GRANTS: dict[str, tuple[str, ...]] = {}


class ScientificComparisonError(ValueError):
    """Comparison evidence, authorization, or applicability is invalid."""


def _canonical_digest(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def _read_regular(path: Path, *, purpose: str) -> bytes:
    try:
        info = path.lstat()
    except OSError as exc:
        raise ScientificComparisonError(f"{purpose} unavailable") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise ScientificComparisonError(f"{purpose} must be a regular non-symlink file")
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as source:
            descriptor = None
            return source.read()
    except OSError as exc:
        raise ScientificComparisonError(f"{purpose} cannot be read safely") from exc
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass


class ScientificConditionRun(BaseModel):
    """Verified scientific run evidence; no untrusted rows or aggregate scores."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    condition_id: str = Field(pattern=r"^(A|B|C1|C2)$")
    run_id: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    model_revision: str | None = None
    adapter_id: str | None = None
    adapter_sha256: str | None = Field(default=None, pattern=_SHA256)
    tokenizer_revision: str | None = None
    prompt_version: str | None = None
    ontology_identity: str = Field(min_length=1)
    index_identity: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    dataset_sha256: str = Field(pattern=_SHA256)
    freeze_identity_sha256: str = Field(pattern=_SHA256)
    selected_sample_set_sha256: str = Field(pattern=_SHA256)
    prediction_sha256: str = Field(pattern=_SHA256)
    protocol_document_sha256: str = Field(pattern=_SHA256)
    protocol_specification_sha256: str = Field(pattern=_SHA256)
    methodology_identity_sha256: str = Field(pattern=_SHA256)
    evaluation_scope_identity: str = Field(pattern=_SHA256)
    evaluation_scope_version: str = Field(min_length=1)
    metric_identities: tuple[str, ...]
    source_content_aggregate_sha256: str = Field(pattern=_SHA256)
    scientific_scoring_version: str = SCIENTIFIC_SCORING_IMPLEMENTATION_VERSION
    scoring_report_sha256: str = Field(pattern=_SHA256)
    manifest_sha256: str = Field(pattern=_SHA256)
    provenance_sha256: str = Field(pattern=_SHA256)
    artifact_bundle_sha256: str | None = Field(default=None, pattern=_SHA256)
    report: ScientificEvaluationReport
    manifest: EvaluationManifest
    provenance: ScientificProvenanceEnvelope


@dataclass(frozen=True)
class LoadedScientificConditionRun:
    """Verified condition evidence plus private paths used for revalidation."""

    evidence: ScientificConditionRun
    scoring_path: Path
    manifest_path: Path
    provenance_path: Path


class ScientificComparisonSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    comparison_id: str
    left_condition: str = Field(pattern=r"^(A|B|C1|C2)$")
    right_condition: str = Field(pattern=r"^(A|B|C1|C2)$")
    metric: Literal[
        "scientific_entity_end_to_end_micro_f1_v1",
        "scientific_relation_end_to_end_micro_f1_v1",
    ]


class ScientificComparisonPlan(BaseModel):
    """Immutable comparison methodology and common population contract."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    comparison_id: str = Field(min_length=1)
    comparison_version: str = COMPARISON_VERSION
    protocol_id: str = Field(min_length=1)
    protocol_version: str = Field(min_length=1)
    protocol_document_sha256: str = Field(pattern=_SHA256)
    protocol_specification_sha256: str = Field(pattern=_SHA256)
    methodology_identity_sha256: str = Field(pattern=_SHA256)
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    dataset_sha256: str = Field(pattern=_SHA256)
    freeze_identity_sha256: str = Field(pattern=_SHA256)
    selected_sample_set_sha256: str = Field(pattern=_SHA256)
    evaluation_scope_identity: str = Field(pattern=_SHA256)
    evaluation_scope_version: str = Field(min_length=1)
    metric_identities: tuple[str, ...]
    parent_cluster_mapping_identity: str = Field(min_length=1)
    comparison_family_identity: str = Field(min_length=1)
    participating_conditions: tuple[str, ...] = PRIMARY_CONDITIONS
    comparisons: tuple[ScientificComparisonSpec, ...] = ()
    source_content_aggregate_sha256: str = Field(pattern=_SHA256)
    bootstrap_resamples: int = Field(default=10_000, ge=1, le=1_000_000)
    bootstrap_seed: int = 42
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    minimum_usable_replicates: int = Field(default=1_000, ge=1)
    minimum_usable_replicate_proportion: float = Field(default=0.95, gt=0.0, le=1.0)
    plan_identity_sha256: str | None = Field(default=None, pattern=_SHA256)
    approval_record_sha256: str | None = Field(default=None, pattern=_SHA256)

    @model_validator(mode="after")
    def validate_plan(self) -> "ScientificComparisonPlan":
        if self.participating_conditions != PRIMARY_CONDITIONS:
            raise ScientificComparisonError(
                "primary comparison requires exactly A, B, and C1; C2 is a separate ablation"
            )
        if self.minimum_usable_replicate_proportion < 0.95:
            raise ScientificComparisonError("comparison requires at least 95% usable replicates")
        if len({item.comparison_id for item in self.comparisons}) != len(self.comparisons):
            raise ScientificComparisonError("comparison IDs must be unique")
        if {item.comparison_id for item in self.comparisons} != set(PRIMARY_COMPARISON_IDS):
            raise ScientificComparisonError(
                "comparison family must contain the four primary comparisons"
            )
        return self

    @property
    def identity(self) -> str:
        payload = self.model_dump(
            mode="json", exclude={"plan_identity_sha256", "approval_record_sha256"}
        )
        return _canonical_digest(payload)


class TrustedComparisonApprovalRecord(BaseModel):
    """Raw trusted comparison approval record; content hash is never self-authored."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    approval_record_id: str = Field(min_length=1)
    approval_scope: Literal["scientific_comparison"]
    approval_status: Literal["APPROVED"]
    approved_plan_identity_sha256: str = Field(pattern=_SHA256)
    methodology_identity_sha256: str = Field(pattern=_SHA256)
    comparison_family_identity: str = Field(min_length=1)
    condition_ids: tuple[str, ...]
    content_sha256: str | None = Field(default=None, pattern=_SHA256)


class ScientificComparisonAuthorization(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    grant_id: Literal["r5_05_07_scientific_comparison_grant_v1"] = (
        "r5_05_07_scientific_comparison_grant_v1"
    )
    grant_token: str = Field(pattern=_SHA256)
    plan_identity_sha256: str = Field(pattern=_SHA256)
    approval_record_sha256: str = Field(pattern=_SHA256)
    methodology_identity_sha256: str = Field(pattern=_SHA256)
    condition_run_ids: tuple[str, ...]
    condition_evidence_sha256: tuple[str, ...]
    scientific_verdict: Literal["R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"] = (
        "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"
    )


class ScientificComparisonMetricResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    comparison_id: str
    left_condition: str
    right_condition: str
    metric: str
    left_counts: dict[str, int]
    right_counts: dict[str, int]
    left_precision: float | None
    right_precision: float | None
    left_recall: float | None
    right_recall: float | None
    left_micro_f1: float | None
    right_micro_f1: float | None
    delta_right_minus_left: float | None
    eligible_sample_count: int
    parent_cluster_count: int
    gold_support: int
    coverage: float | None
    bootstrap: PairedMicroF1BootstrapResult


class ScientificComparisonReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    report_id: Literal["r5_05_07_scientific_comparison_report_v1"] = (
        "r5_05_07_scientific_comparison_report_v1"
    )
    report_version: str = COMPARISON_VERSION
    execution_status: Literal["COMPLETED", "BLOCKED"]
    scientific_verdict: Literal["R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"] = (
        "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"
    )
    comparison_id: str
    plan_identity_sha256: str
    methodology_identity_sha256: str
    protocol_document_sha256: str
    protocol_specification_sha256: str
    dataset_id: str
    dataset_version: str
    dataset_sha256: str
    freeze_identity_sha256: str
    selected_sample_set_sha256: str
    evaluation_scope_identity: str
    evaluation_scope_version: str
    comparison_family_identity: str
    source_content_aggregate_sha256: str
    condition_run_ids: tuple[str, ...]
    condition_evidence_sha256: tuple[str, ...]
    comparisons: tuple[ScientificComparisonMetricResult, ...]
    statistical_limitations: tuple[str, ...]


class ScientificComparisonArtifactManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_id: Literal["r5_05_07_scientific_comparison_manifest_v1"] = (
        "r5_05_07_scientific_comparison_manifest_v1"
    )
    manifest_version: str = COMPARISON_ARTIFACT_VERSION
    report_sha256: str = Field(pattern=_SHA256)
    counts_sha256: str = Field(pattern=_SHA256)
    plan_identity_sha256: str = Field(pattern=_SHA256)
    authorization_grant_sha256: str = Field(pattern=_SHA256)


class ScientificComparisonProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provenance_id: Literal["r5_05_07_scientific_comparison_provenance_v1"] = (
        "r5_05_07_scientific_comparison_provenance_v1"
    )
    provenance_version: str = COMPARISON_ARTIFACT_VERSION
    comparison_report_sha256: str = Field(pattern=_SHA256)
    comparison_manifest_sha256: str = Field(pattern=_SHA256)
    counts_sha256: str = Field(pattern=_SHA256)
    plan_identity_sha256: str = Field(pattern=_SHA256)
    authorization_grant_sha256: str = Field(pattern=_SHA256)
    condition_run_ids: tuple[str, ...]
    scientific_verdict: Literal["R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"] = (
        "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"
    )


@dataclass(frozen=True)
class ScientificComparisonExecution:
    report: ScientificComparisonReport
    manifest: ScientificComparisonArtifactManifest
    provenance: ScientificComparisonProvenance
    report_path: Path
    counts_path: Path
    manifest_path: Path
    provenance_path: Path


def _load_trusted_comparison_approval(path: Path) -> TrustedComparisonApprovalRecord:
    raw = _read_regular(path, purpose="trusted comparison approval")
    try:
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict) or "content_sha256" in payload:
            raise ScientificComparisonError("comparison approval self-reference")
        record = TrustedComparisonApprovalRecord.model_validate(payload)
    except ScientificComparisonError:
        raise
    except Exception as exc:
        raise ScientificComparisonError("comparison approval is invalid") from exc
    return record.model_copy(update={"content_sha256": bytes_sha256(raw)})


def load_verified_condition_run(
    condition_id: str,
    *,
    scoring_report_path: str | Path,
    manifest_path: str | Path,
    provenance_path: str | Path,
) -> LoadedScientificConditionRun:
    """Load and verify one completed condition run from exact artifact bytes."""
    if condition_id not in {"A", "B", "C1", "C2"}:
        raise ScientificComparisonError("unsupported condition identity")
    report_file = Path(scoring_report_path)
    manifest_file = Path(manifest_path)
    provenance_file = Path(provenance_path)
    report_raw = _read_regular(report_file, purpose="scientific scoring report")
    manifest_raw = _read_regular(manifest_file, purpose="condition manifest")
    provenance_raw = _read_regular(provenance_file, purpose="condition provenance")
    try:
        report = ScientificEvaluationReport.model_validate_json(report_raw)
        manifest = load_evaluation_manifest_json(manifest_file)
        provenance = ScientificProvenanceEnvelope.model_validate_json(provenance_raw)
    except Exception as exc:
        raise ScientificComparisonError("condition evidence is structurally invalid") from exc
    artifact_check = verify_manifest_artifacts(manifest, base_dir=manifest_file.parent)
    if not artifact_check.passed:
        raise ScientificComparisonError("condition manifest artifact verification failed")
    report_ref = next(
        (item for item in manifest.artifacts if item.artifact_role == "scientific_scoring_json"),
        None,
    )
    if report_ref is None or report_ref.sha256 != bytes_sha256(report_raw):
        raise ScientificComparisonError("condition scoring report is not manifest-bound")
    manifest_sha = bytes_sha256(manifest_raw)
    if provenance.manifest_sha256 != manifest_sha:
        raise ScientificComparisonError("condition provenance manifest identity mismatch")
    if provenance.execution_status != "COMPLETED" or provenance.lifecycle_status != "completed":
        raise ScientificComparisonError("condition run is not completed")
    if provenance.approval_status != "APPROVED":
        raise ScientificComparisonError("condition approval is not approved")
    if provenance.run_id != manifest.run_id:
        raise ScientificComparisonError("condition run identity mismatch")
    if manifest.dataset.dataset_sha256 != provenance.dataset_sha256:
        raise ScientificComparisonError("condition dataset checksum mismatch")
    if (
        manifest.dataset.canonical_selected_sample_set_sha256
        != provenance.selected_sample_set_sha256
    ):
        raise ScientificComparisonError("condition selected sample-set mismatch")
    if manifest.prediction_input.prediction_sha256 != provenance.prediction_sha256:
        raise ScientificComparisonError("condition prediction checksum mismatch")
    if manifest.model.model_name != provenance.model_name:
        raise ScientificComparisonError("condition model identity mismatch")
    if manifest.model.model_revision != provenance.model_revision:
        raise ScientificComparisonError("condition model revision mismatch")
    if provenance.scientific_verdict != "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED":
        raise ScientificComparisonError("condition scientific verdict is not blocked")
    if provenance.evaluation_scope_identity != report.scope_identity:
        raise ScientificComparisonError("condition scope identity mismatch")
    envelope_valid, envelope_errors = verify_scientific_provenance_envelope(
        provenance,
        expected_run_id=provenance.run_id,
        expected_manifest_sha256=manifest_sha,
        expected_artifact_bundle_sha256=provenance.artifact_bundle_sha256,
        expected_approval_record_sha256=provenance.approval_record_sha256,
        expected_source_content_aggregate_sha256=provenance.source_content_aggregate_sha256,
        expected_methodology_identity_sha256=provenance.methodology_identity_sha256,
    )
    if not envelope_valid:
        raise ScientificComparisonError(
            "condition provenance envelope verification failed: " + ",".join(envelope_errors)
        )
    if tuple(provenance.evaluation_metric_identities) != tuple(report.metric_identities):
        raise ScientificComparisonError("condition metric identity mismatch")
    if provenance.methodology_identity_sha256 is None:
        raise ScientificComparisonError("condition methodology identity is missing")
    evidence = ScientificConditionRun(
        condition_id=condition_id,
        run_id=provenance.run_id or manifest.run_id,
        model_name=provenance.model_name,
        model_revision=provenance.model_revision,
        adapter_id=provenance.adapter_id,
        adapter_sha256=provenance.adapter_sha256,
        tokenizer_revision=provenance.tokenizer_revision,
        prompt_version=provenance.prompt_version,
        ontology_identity=provenance.ontology_identity,
        index_identity=provenance.index_identity,
        dataset_id=provenance.dataset_id,
        dataset_version=provenance.dataset_version,
        dataset_sha256=provenance.dataset_sha256,
        freeze_identity_sha256=provenance.freeze_identity_sha256,
        selected_sample_set_sha256=provenance.selected_sample_set_sha256,
        prediction_sha256=provenance.prediction_sha256,
        protocol_document_sha256=provenance.protocol_document_sha256,
        protocol_specification_sha256=provenance.protocol_specification_sha256,
        methodology_identity_sha256=provenance.methodology_identity_sha256,
        evaluation_scope_identity=provenance.evaluation_scope_identity,
        evaluation_scope_version=provenance.evaluation_scope_version or "unknown",
        metric_identities=tuple(report.metric_identities),
        source_content_aggregate_sha256=provenance.source_content_aggregate_sha256,
        scientific_scoring_version=provenance.scientific_scoring_version or report.scoring_version,
        scoring_report_sha256=bytes_sha256(report_raw),
        manifest_sha256=manifest_sha,
        provenance_sha256=bytes_sha256(provenance_raw),
        artifact_bundle_sha256=provenance.artifact_bundle_sha256,
        report=report,
        manifest=manifest,
        provenance=provenance,
    )
    return LoadedScientificConditionRun(evidence, report_file, manifest_file, provenance_file)


def _verify_common_runs(
    plan: ScientificComparisonPlan, runs: Sequence[LoadedScientificConditionRun]
) -> None:
    if tuple(sorted(run.evidence.condition_id for run in runs)) != tuple(
        sorted(plan.participating_conditions)
    ):
        raise ScientificComparisonError("condition set does not match approved comparison plan")
    if len({run.evidence.condition_id for run in runs}) != len(runs):
        raise ScientificComparisonError("duplicate condition identity")
    if len({run.evidence.run_id for run in runs}) != len(runs):
        raise ScientificComparisonError("condition run identities must be unique")
    if len({run.evidence.prediction_sha256 for run in runs}) != len(runs):
        raise ScientificComparisonError("condition prediction identities must be unique")
    first = runs[0].evidence
    common_fields = (
        "protocol_document_sha256",
        "protocol_specification_sha256",
        "methodology_identity_sha256",
        "dataset_id",
        "dataset_version",
        "dataset_sha256",
        "freeze_identity_sha256",
        "selected_sample_set_sha256",
        "evaluation_scope_identity",
        "evaluation_scope_version",
        "metric_identities",
        "source_content_aggregate_sha256",
    )
    for run in runs:
        evidence = run.evidence
        if any(getattr(evidence, field) != getattr(first, field) for field in common_fields):
            raise ScientificComparisonError(
                "condition runs do not share common methodology/population"
            )
        if evidence.methodology_identity_sha256 != plan.methodology_identity_sha256:
            raise ScientificComparisonError("condition methodology is not approved")
        if evidence.protocol_document_sha256 != plan.protocol_document_sha256:
            raise ScientificComparisonError("condition protocol identity mismatch")
        if evidence.protocol_specification_sha256 != plan.protocol_specification_sha256:
            raise ScientificComparisonError("condition protocol specification mismatch")
        if (
            evidence.dataset_id != plan.dataset_id
            or evidence.dataset_version != plan.dataset_version
        ):
            raise ScientificComparisonError("condition dataset identity mismatch")
        if (
            evidence.dataset_sha256 != plan.dataset_sha256
            or evidence.freeze_identity_sha256 != plan.freeze_identity_sha256
        ):
            raise ScientificComparisonError("condition Gold freeze identity mismatch")
        if evidence.selected_sample_set_sha256 != plan.selected_sample_set_sha256:
            raise ScientificComparisonError("condition sample-set identity mismatch")
        if evidence.evaluation_scope_identity != plan.evaluation_scope_identity:
            raise ScientificComparisonError("condition evaluation scope mismatch")
        if evidence.source_content_aggregate_sha256 != plan.source_content_aggregate_sha256:
            raise ScientificComparisonError("condition source identity mismatch")
        if evidence.report.scientific_acceptance != "BLOCKED":
            raise ScientificComparisonError("condition report is not scientific-blocked")
        if tuple(evidence.metric_identities) != tuple(plan.metric_identities):
            raise ScientificComparisonError("condition metric identity mismatch")
        if evidence.report.scope_identity != plan.evaluation_scope_identity:
            raise ScientificComparisonError("condition report scope identity mismatch")
        if evidence.provenance.methodology_identity_sha256 != plan.methodology_identity_sha256:
            raise ScientificComparisonError("condition provenance methodology mismatch")


def authorize_scientific_comparison(
    plan: ScientificComparisonPlan,
    runs: Sequence[LoadedScientificConditionRun],
    *,
    trusted_approval_record_path: str | Path,
    trusted_approval_anchor: str,
    trusted_plan_identity: str,
    source_repo_root: str | Path | None = None,
) -> ScientificComparisonAuthorization:
    """Issue a comparison grant only from an independently controlled record."""
    if plan.plan_identity_sha256 != plan.identity:
        raise ScientificComparisonError("comparison plan identity mismatch")
    if trusted_plan_identity != plan.plan_identity_sha256:
        raise ScientificComparisonError("trusted comparison plan identity mismatch")
    record = _load_trusted_comparison_approval(Path(trusted_approval_record_path))
    if trusted_approval_anchor != record.content_sha256:
        raise ScientificComparisonError("trusted comparison approval checksum mismatch")
    if record.approved_plan_identity_sha256 != plan.plan_identity_sha256:
        raise ScientificComparisonError("comparison approval plan mismatch")
    if record.methodology_identity_sha256 != plan.methodology_identity_sha256:
        raise ScientificComparisonError("comparison approval methodology mismatch")
    if record.comparison_family_identity != plan.comparison_family_identity:
        raise ScientificComparisonError("comparison approval family mismatch")
    _verify_source_identity(plan, source_repo_root)
    _verify_common_runs(plan, runs)
    evidence_ids = tuple(sorted(run.evidence.run_id for run in runs))
    evidence_hashes = tuple(sorted(run.evidence.scoring_report_sha256 for run in runs))
    if tuple(sorted(record.condition_ids)) != tuple(sorted(plan.participating_conditions)):
        raise ScientificComparisonError("comparison approval condition set mismatch")
    token = secrets.token_hex(32)
    grant = ScientificComparisonAuthorization(
        grant_token=token,
        plan_identity_sha256=plan.plan_identity_sha256,
        approval_record_sha256=record.content_sha256 or "0" * 64,
        methodology_identity_sha256=plan.methodology_identity_sha256,
        condition_run_ids=evidence_ids,
        condition_evidence_sha256=evidence_hashes,
    )
    _ISSUED_COMPARISON_GRANTS[token] = (
        grant.plan_identity_sha256,
        grant.approval_record_sha256,
        grant.methodology_identity_sha256,
        *grant.condition_run_ids,
        *grant.condition_evidence_sha256,
    )
    return grant


def _reload_condition_runs(
    runs: Sequence[LoadedScientificConditionRun],
) -> tuple[LoadedScientificConditionRun, ...]:
    refreshed = tuple(
        load_verified_condition_run(
            run.evidence.condition_id,
            scoring_report_path=run.scoring_path,
            manifest_path=run.manifest_path,
            provenance_path=run.provenance_path,
        )
        for run in runs
    )
    for old, new in zip(runs, refreshed, strict=True):
        if new.evidence.scoring_report_sha256 != old.evidence.scoring_report_sha256:
            raise ScientificComparisonError(
                "condition scoring artifact changed after authorization"
            )
        if new.evidence.manifest_sha256 != old.evidence.manifest_sha256:
            raise ScientificComparisonError("condition manifest changed after authorization")
        if new.evidence.provenance_sha256 != old.evidence.provenance_sha256:
            raise ScientificComparisonError("condition provenance changed after authorization")
    return refreshed


def _verify_grant(
    grant: ScientificComparisonAuthorization,
    plan: ScientificComparisonPlan,
    runs: Sequence[LoadedScientificConditionRun],
) -> None:
    issued = _ISSUED_COMPARISON_GRANTS.get(grant.grant_token)
    expected = (
        grant.plan_identity_sha256,
        grant.approval_record_sha256,
        grant.methodology_identity_sha256,
        *grant.condition_run_ids,
        *grant.condition_evidence_sha256,
    )
    if issued is None or issued != expected:
        raise ScientificComparisonError("comparison authorization was not issued")
    if grant.plan_identity_sha256 != plan.plan_identity_sha256:
        raise ScientificComparisonError("comparison grant plan mismatch")
    if plan.methodology_identity_sha256 != grant.methodology_identity_sha256:
        raise ScientificComparisonError("comparison grant methodology mismatch")
    _verify_common_runs(plan, runs)
    if tuple(sorted(run.evidence.run_id for run in runs)) != tuple(sorted(grant.condition_run_ids)):
        raise ScientificComparisonError("comparison grant condition run mismatch")
    if tuple(sorted(run.evidence.scoring_report_sha256 for run in runs)) != tuple(
        sorted(grant.condition_evidence_sha256)
    ):
        raise ScientificComparisonError("comparison grant evidence mismatch")


def _verify_source_identity(
    plan: ScientificComparisonPlan, source_repo_root: str | Path | None
) -> None:
    """Recheck the repository source bytes before authorization/use."""
    root = Path(source_repo_root or Path.cwd())
    try:
        snapshot = capture_track_b_source_snapshot(root)
    except TrackBSourceIdentityError as exc:
        raise ScientificComparisonError("comparison source snapshot unavailable") from exc
    if snapshot.aggregate_sha256 != plan.source_content_aggregate_sha256:
        raise ScientificComparisonError("comparison source identity mismatch")


def _rows(run: ScientificConditionRun, metric: str) -> tuple[PairedMicroF1Count, ...]:
    rows: list[PairedMicroF1Count] = []
    for sample in run.report.samples:
        if not sample.gold_applicable:
            continue
        if sample.parent_id is None:
            raise ScientificComparisonError("paired comparison requires parent identities")
        counts = (
            sample.entity_end_to_end_counts
            if metric == METRIC_ENTITY
            else sample.relation_end_to_end_counts
        )
        rows.append(
            PairedMicroF1Count(
                sample_id=sample.sample_id,
                parent_id=sample.parent_id,
                metric=metric,
                metric_version=run.report.scoring_version,
                scope_id=run.report.scope_id,
                scope_version=run.evaluation_scope_version,
                tp=counts.tp,
                fp=counts.fp,
                fn=counts.fn,
            )
        )
    if not rows:
        raise ScientificComparisonError("comparison has no eligible paired samples")
    return tuple(rows)


def execute_scientific_comparison(
    plan: ScientificComparisonPlan,
    runs: Sequence[LoadedScientificConditionRun],
    authorization: ScientificComparisonAuthorization,
    *,
    output_dir: str | Path,
    source_repo_root: str | Path | None = None,
) -> ScientificComparisonExecution:
    """Execute four approved comparisons from reverified run artifacts."""
    _verify_grant(authorization, plan, runs)
    _verify_source_identity(plan, source_repo_root)
    refreshed = _reload_condition_runs(runs)
    _verify_grant(authorization, plan, refreshed)
    by_condition = {run.evidence.condition_id: run.evidence for run in refreshed}
    results: list[ScientificComparisonMetricResult] = []
    limitations: list[str] = [
        "Synthetic/test-only authorization does not authenticate owner approval.",
        "Continuous micro-F1 comparisons report effect sizes and confidence intervals; "
        "no p-values are fabricated.",
    ]
    for spec in plan.comparisons:
        left = by_condition[spec.left_condition]
        right = by_condition[spec.right_condition]
        left_rows = _rows(left, spec.metric)
        right_rows = _rows(right, spec.metric)
        left_ids = {row.sample_id for row in left_rows}
        right_ids = {row.sample_id for row in right_rows}
        if left_ids != right_ids:
            raise ScientificComparisonError("paired comparison sample populations differ")
        bootstrap = paired_micro_f1_cluster_bootstrap(
            left_rows,
            right_rows,
            confidence=plan.confidence_level,
            resamples=plan.bootstrap_resamples,
            seed=plan.bootstrap_seed,
            minimum_usable_replicates=plan.minimum_usable_replicates,
            minimum_usable_replicate_proportion=plan.minimum_usable_replicate_proportion,
        )
        left_metric = left.report.end_to_end_metrics[spec.metric]
        right_metric = right.report.end_to_end_metrics[spec.metric]
        results.append(
            ScientificComparisonMetricResult(
                comparison_id=spec.comparison_id,
                left_condition=spec.left_condition,
                right_condition=spec.right_condition,
                metric=spec.metric,
                left_counts=left_metric.counts.model_dump(),
                right_counts=right_metric.counts.model_dump(),
                left_precision=left_metric.precision,
                right_precision=right_metric.precision,
                left_recall=left_metric.recall,
                right_recall=right_metric.recall,
                left_micro_f1=left_metric.f1,
                right_micro_f1=right_metric.f1,
                delta_right_minus_left=bootstrap.delta_right_minus_left,
                eligible_sample_count=bootstrap.sample_count,
                parent_cluster_count=bootstrap.cluster_count,
                gold_support=bootstrap.gold_support_left,
                coverage=left.report.coverage.get("end_to_end"),
                bootstrap=bootstrap,
            )
        )
    report = ScientificComparisonReport(
        execution_status="COMPLETED",
        comparison_id=plan.comparison_id,
        plan_identity_sha256=plan.plan_identity_sha256 or plan.identity,
        methodology_identity_sha256=plan.methodology_identity_sha256,
        protocol_document_sha256=plan.protocol_document_sha256,
        protocol_specification_sha256=plan.protocol_specification_sha256,
        dataset_id=plan.dataset_id,
        dataset_version=plan.dataset_version,
        dataset_sha256=plan.dataset_sha256,
        freeze_identity_sha256=plan.freeze_identity_sha256,
        selected_sample_set_sha256=plan.selected_sample_set_sha256,
        evaluation_scope_identity=plan.evaluation_scope_identity,
        evaluation_scope_version=plan.evaluation_scope_version,
        comparison_family_identity=plan.comparison_family_identity,
        source_content_aggregate_sha256=plan.source_content_aggregate_sha256,
        condition_run_ids=tuple(sorted(run.evidence.run_id for run in refreshed)),
        condition_evidence_sha256=tuple(
            sorted(run.evidence.scoring_report_sha256 for run in refreshed)
        ),
        comparisons=tuple(results),
        statistical_limitations=tuple(limitations),
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "scientific_comparison_report.json"
    counts_path = output / "scientific_comparison_counts.json"
    manifest_path = output / "scientific_comparison_manifest.json"
    provenance_path = output / "scientific_comparison_provenance.json"
    atomic_write_json(report_path, report)
    counts_payload = {
        item.comparison_id: {
            "left_counts": item.left_counts,
            "right_counts": item.right_counts,
            "bootstrap": item.bootstrap.model_dump(mode="json"),
        }
        for item in results
    }
    atomic_write_json(counts_path, counts_payload)
    manifest = ScientificComparisonArtifactManifest(
        report_sha256=bytes_sha256(report_path.read_bytes()),
        counts_sha256=bytes_sha256(counts_path.read_bytes()),
        plan_identity_sha256=report.plan_identity_sha256,
        authorization_grant_sha256=_canonical_digest(authorization.model_dump(mode="json")),
    )
    atomic_write_json(manifest_path, manifest)
    provenance = ScientificComparisonProvenance(
        comparison_report_sha256=bytes_sha256(report_path.read_bytes()),
        comparison_manifest_sha256=bytes_sha256(manifest_path.read_bytes()),
        counts_sha256=bytes_sha256(counts_path.read_bytes()),
        plan_identity_sha256=report.plan_identity_sha256,
        authorization_grant_sha256=manifest.authorization_grant_sha256,
        condition_run_ids=report.condition_run_ids,
    )
    atomic_write_json(provenance_path, provenance)
    verify_scientific_comparison_artifacts(
        report_path=report_path,
        counts_path=counts_path,
        manifest_path=manifest_path,
        provenance_path=provenance_path,
    )
    return ScientificComparisonExecution(
        report=report,
        manifest=manifest,
        provenance=provenance,
        report_path=report_path,
        counts_path=counts_path,
        manifest_path=manifest_path,
        provenance_path=provenance_path,
    )


def verify_scientific_comparison_artifacts(
    *,
    report_path: str | Path,
    counts_path: str | Path,
    manifest_path: str | Path,
    provenance_path: str | Path,
) -> None:
    """Verify comparison bytes, manifest bindings, and provenance bindings."""
    report_file, counts_file, manifest_file, provenance_file = map(
        Path, (report_path, counts_path, manifest_path, provenance_path)
    )
    report_raw = _read_regular(report_file, purpose="comparison report")
    counts_raw = _read_regular(counts_file, purpose="comparison counts")
    manifest_raw = _read_regular(manifest_file, purpose="comparison manifest")
    provenance_raw = _read_regular(provenance_file, purpose="comparison provenance")
    try:
        report = ScientificComparisonReport.model_validate_json(report_raw)
        manifest = ScientificComparisonArtifactManifest.model_validate_json(manifest_raw)
        provenance = ScientificComparisonProvenance.model_validate_json(provenance_raw)
    except Exception as exc:
        raise ScientificComparisonError("comparison artifact structure is invalid") from exc
    if manifest.report_sha256 != bytes_sha256(report_raw) or manifest.counts_sha256 != bytes_sha256(
        counts_raw
    ):
        raise ScientificComparisonError("comparison manifest artifact checksum mismatch")
    if provenance.comparison_report_sha256 != bytes_sha256(report_raw):
        raise ScientificComparisonError("comparison provenance report checksum mismatch")
    if provenance.comparison_manifest_sha256 != bytes_sha256(manifest_raw):
        raise ScientificComparisonError("comparison provenance manifest checksum mismatch")
    if provenance.counts_sha256 != bytes_sha256(counts_raw):
        raise ScientificComparisonError("comparison provenance counts checksum mismatch")
    if manifest.plan_identity_sha256 != report.plan_identity_sha256:
        raise ScientificComparisonError("comparison plan identity mismatch")
    if provenance.plan_identity_sha256 != report.plan_identity_sha256:
        raise ScientificComparisonError("comparison provenance plan identity mismatch")
    if provenance.authorization_grant_sha256 != manifest.authorization_grant_sha256:
        raise ScientificComparisonError("comparison authorization identity mismatch")
    if tuple(provenance.condition_run_ids) != tuple(report.condition_run_ids):
        raise ScientificComparisonError("comparison condition identity mismatch")
    if (
        report.execution_status != "COMPLETED"
        or report.scientific_verdict != "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"
    ):
        raise ScientificComparisonError("comparison lifecycle/verdict is invalid")


__all__ = [
    "COMPARISON_VERSION",
    "METRIC_ENTITY",
    "METRIC_RELATION",
    "PRIMARY_COMPARISON_IDS",
    "ScientificComparisonArtifactManifest",
    "ScientificComparisonAuthorization",
    "ScientificComparisonError",
    "ScientificComparisonExecution",
    "ScientificComparisonMetricResult",
    "ScientificComparisonPlan",
    "ScientificComparisonProvenance",
    "ScientificComparisonReport",
    "ScientificComparisonSpec",
    "ScientificConditionRun",
    "LoadedScientificConditionRun",
    "TrustedComparisonApprovalRecord",
    "authorize_scientific_comparison",
    "execute_scientific_comparison",
    "load_verified_condition_run",
    "verify_scientific_comparison_artifacts",
]
