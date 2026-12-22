"""Fail-closed scientific-readiness and Gold-lineage utilities for R5-05-07.

The functions in this module are deliberately metadata and contract helpers.
They do not authenticate an owner, open a sealed artifact, or replace the
Track A acceptance guard.  The narrow authorization helper only issues a
grant after independently supplied trusted evidence has passed every binding
check; absent that grant, scientific execution remains blocked.  These helpers
make the evidence needed for a future owner-approved run deterministic while
keeping synthetic and unverified inputs visibly separate from scientific
evidence.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from medtext2kg.evaluation.gold_contract import (
    GOLD_CONTRACT_ID,
    GOLD_CONTRACT_VERSION,
    GoldDataset,
    GoldRecord,
)
from medtext2kg.evaluation.gold_validator import GoldDatasetValidator
from medtext2kg.student.io import atomic_write_bytes, bytes_sha256, jsonl_bytes
from medtext2kg.student.models import StudentPrediction

SCIENTIFIC_READINESS_ID = "r5_05_07_scientific_readiness_v1"
SHA256_PATTERN = r"^[0-9a-f]{64}$"
TRACK_B_SOURCE_SCOPE_V1: tuple[str, ...] = tuple(
    sorted(
        {
            "scripts/run_r5_05_acceptance.py",
            "scripts/score_r5_evaluation.py",
            "scripts/r5_04_e2e_runner.py",
            "src/medtext2kg/evaluation/__init__.py",
            "src/medtext2kg/evaluation/_config_identity.py",
            "src/medtext2kg/evaluation/acceptance.py",
            "src/medtext2kg/evaluation/authorization.py",
            "src/medtext2kg/evaluation/error_aggregation.py",
            "src/medtext2kg/evaluation/error_analysis.py",
            "src/medtext2kg/evaluation/error_taxonomy.py",
            "src/medtext2kg/evaluation/gold_contract.py",
            "src/medtext2kg/evaluation/gold_validator.py",
            "src/medtext2kg/evaluation/harness.py",
            "src/medtext2kg/evaluation/paired_statistics.py",
            "src/medtext2kg/evaluation/provenance.py",
            "src/medtext2kg/evaluation/scientific_readiness.py",
            "src/medtext2kg/evaluation/scoring.py",
            "tests/test_r5_04_e2e_isolation.py",
            "tests/test_r5_05_06_provenance.py",
            "tests/test_r5_05_07_integration.py",
            "tests/test_r5_05_07_scientific_readiness.py",
        }
    )
)
TRACK_B_SOURCE_SCOPE_V2: tuple[str, ...] = tuple(
    sorted(
        {
            *TRACK_B_SOURCE_SCOPE_V1,
            "src/medtext2kg/evaluation/scientific_scoring.py",
            "tests/test_r5_05_07_scientific_scoring.py",
        }
    )
)
TRACK_B_SOURCE_SCOPE_V3: tuple[str, ...] = tuple(
    sorted(
        {
            *TRACK_B_SOURCE_SCOPE_V2,
            "src/medtext2kg/evaluation/scientific_comparison.py",
        }
    )
)
# New scientific execution defaults to the comparison-aware scope.  Historical
# v1/v2 tuples remain available for snapshot verification and are never rewritten.
TRACK_B_SOURCE_SCOPE = TRACK_B_SOURCE_SCOPE_V3
_ISSUED_SCIENTIFIC_GRANTS: dict[str, tuple[str, ...]] = {}


class ReadinessState(StrEnum):
    """Evidence state; ``verified`` never means owner authentication."""

    VERIFIED = "verified"
    MISSING = "missing"
    BLOCKED = "blocked"
    UNKNOWN = "unknown"


class ReadinessCheck(BaseModel):
    """One prerequisite assessment with a safe, non-payload explanation."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    check_id: str = Field(min_length=1)
    state: ReadinessState
    detail: str = Field(min_length=1, max_length=500)


class ScientificReadinessReport(BaseModel):
    """Planning result, not an authorization or a scientific result."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    report_id: Literal["r5_05_07_scientific_readiness_v1"] = SCIENTIFIC_READINESS_ID
    state: Literal["READY_FOR_OWNER_REVIEW", "BLOCKED"]
    scientific_acceptance_allowed: Literal[False] = False
    checks: tuple[ReadinessCheck, ...]
    blockers: tuple[str, ...]
    limitations: tuple[str, ...] = (
        "This report is metadata evidence only and cannot authenticate owner approval.",
        "Scientific execution remains blocked unless a separately trusted grant is supplied.",
    )


class GoldLineageIssue(BaseModel):
    """Sanitized lineage/leakage finding; no source text is retained."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    code: str = Field(min_length=1)
    severity: Literal["blocking", "warning"]
    sample_ids: tuple[str, ...] = ()
    detail: str = Field(min_length=1, max_length=500)


class NearDuplicateCandidate(BaseModel):
    """Privacy-safe candidate pair requiring human review."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    left_sample_id: str = Field(min_length=1)
    right_sample_id: str = Field(min_length=1)
    similarity: float = Field(ge=0.0, le=1.0)
    method: Literal["character_3gram_jaccard"]
    status: Literal["CANDIDATE_REVIEW"] = "CANDIDATE_REVIEW"


class GoldLineageAuditReport(BaseModel):
    """Deterministic bounded audit of an already-authorized Gold object."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    audit_id: Literal["r5_05_07_gold_lineage_audit_v1"] = "r5_05_07_gold_lineage_audit_v1"
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    split: str = Field(min_length=1)
    eligibility: str = Field(min_length=1)
    total_records: int = Field(ge=0)
    unique_source_documents: int = Field(ge=0)
    parent_cluster_count: int = Field(ge=0)
    normalized_text_groups: int = Field(ge=0)
    valid: bool
    issues: tuple[GoldLineageIssue, ...]
    near_duplicate_candidates: tuple[NearDuplicateCandidate, ...] = ()
    near_duplicate_threshold: float = Field(default=0.9, ge=0.0, le=1.0)
    scope_limitations: tuple[str, ...]


class GoldFreezeManifest(BaseModel):
    """Candidate freeze identity suitable for a future trusted approval record."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    freeze_id: Literal["r5_05_07_gold_freeze_candidate_v1"] = "r5_05_07_gold_freeze_candidate_v1"
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    split: str = Field(min_length=1)
    eligibility: str = Field(min_length=1)
    contract_id: str = GOLD_CONTRACT_ID
    contract_version: str = GOLD_CONTRACT_VERSION
    total_records: int = Field(ge=1)
    selected_sample_set_sha256: str = Field(pattern=SHA256_PATTERN)
    dataset_content_sha256: str = Field(pattern=SHA256_PATTERN)
    lineage_sha256: str = Field(pattern=SHA256_PATTERN)
    annotation_provenance_sha256: str = Field(pattern=SHA256_PATTERN)
    source_artifact_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    freeze_record_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    freeze_status: Literal["DRAFT_CANDIDATE", "OWNER_APPROVED"] = "DRAFT_CANDIDATE"
    validation_valid: bool
    lineage_audit_valid: bool
    limitations: tuple[str, ...] = (
        "Candidate freeze is not an owner-approved scientific dataset.",
        "The digest is an integrity identity, not cryptographic authenticity.",
    )


class GoldFreezeVerificationReport(BaseModel):
    """Verification result for a candidate freeze and its current inputs."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    verified: bool
    owner_approved: Literal[False] = False
    dataset_identity_match: bool
    content_identity_match: bool
    sample_identity_match: bool
    lineage_identity_match: bool
    annotation_identity_match: bool
    artifact_identity_match: bool
    contract_identity_match: bool
    freeze_record_identity_match: bool
    errors: tuple[str, ...] = ()
    limitations: tuple[str, ...] = (
        "Verification detects integrity/identity drift but does not authenticate an owner.",
        "A DRAFT_CANDIDATE freeze cannot authorize scientific acceptance.",
    )


class TrackBSourceFileIdentity(BaseModel):
    """Repository-relative byte identity within the declared Track B scope."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    path: str = Field(min_length=1)
    sha256: str = Field(pattern=SHA256_PATTERN)


class TrackBSourceContentSnapshot(BaseModel):
    """Track B source content identity; separate from the historical Track A scope."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    snapshot_id: Literal[
        "r5_05_07_track_b_source_snapshot_v1",
        "r5_05_07_track_b_source_snapshot_v2",
        "r5_05_07_track_b_source_snapshot_v3",
    ] = "r5_05_07_track_b_source_snapshot_v3"
    scope: tuple[str, ...]
    files: tuple[TrackBSourceFileIdentity, ...]
    aggregate_sha256: str = Field(pattern=SHA256_PATTERN)
    verification_status: Literal["verified", "unverified"]


class PredictionSnapshotProvenance(BaseModel):
    """Metadata binding for an eagerly canonicalized prediction snapshot."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    snapshot_id: Literal["r5_05_07_prediction_snapshot_v1"] = "r5_05_07_prediction_snapshot_v1"
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    selected_sample_set_sha256: str = Field(pattern=SHA256_PATTERN)
    prediction_sha256: str = Field(pattern=SHA256_PATTERN)
    model_name: str = Field(min_length=1)
    model_revision: str | None = None
    adapter_id: str | None = None
    adapter_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    tokenizer_revision: str | None = None
    prompt_version: str | None = None
    inference_config_sha256: str = Field(pattern=SHA256_PATTERN)
    run_id: str = Field(min_length=1)
    sample_count: int = Field(ge=0)
    status_counts: dict[str, int]


class ScientificProvenanceEnvelope(BaseModel):
    """Separate scientific approval/provenance envelope; never a manifest rewrite.

    The envelope is intentionally able to represent a future authorized
    scientific outcome while keeping the current synthetic/default outcome
    blocked.  Approval status and scientific verdict are independent fields:
    structural serialization never authenticates either one.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    envelope_id: Literal["r5_05_07_scientific_provenance_envelope_v1"] = (
        "r5_05_07_scientific_provenance_envelope_v1"
    )
    envelope_version: Literal["1.0.0"] = "1.0.0"
    approval_status: Literal["DRAFT_PENDING_OWNER_APPROVAL", "APPROVED"] = (
        "DRAFT_PENDING_OWNER_APPROVAL"
    )
    protocol_id: str = Field(min_length=1)
    protocol_version: str = Field(min_length=1)
    protocol_document_sha256: str = Field(pattern=SHA256_PATTERN)
    protocol_specification_sha256: str = Field(pattern=SHA256_PATTERN)
    plan_identity_sha256: str = Field(pattern=SHA256_PATTERN)
    approval_record_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    run_id: str | None = None
    execution_status: Literal["NOT_STARTED", "COMPLETED", "BLOCKED", "FAILED"] = "NOT_STARTED"
    lifecycle_status: str | None = None
    manifest_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    artifact_bundle_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    dataset_sha256: str = Field(pattern=SHA256_PATTERN)
    selected_sample_set_sha256: str = Field(pattern=SHA256_PATTERN)
    freeze_identity_sha256: str = Field(pattern=SHA256_PATTERN)
    prediction_sha256: str = Field(pattern=SHA256_PATTERN)
    model_name: str = Field(min_length=1)
    model_revision: str | None = None
    adapter_id: str | None = None
    adapter_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    tokenizer_revision: str | None = None
    prompt_version: str | None = None
    inference_config_sha256: str = Field(pattern=SHA256_PATTERN)
    ontology_identity: str = Field(min_length=1)
    index_identity: str = Field(min_length=1)
    statistical_policy: str = Field(min_length=1)
    source_content_aggregate_sha256: str = Field(pattern=SHA256_PATTERN)
    scientific_verdict: Literal[
        "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED",
        "R5_05_SCIENTIFIC_ACCEPTANCE_PASS",
    ] = "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"
    scientific_scoring_version: str | None = None
    evaluation_scope_identity: str | None = Field(default=None, pattern=SHA256_PATTERN)
    evaluation_scope_version: str | None = None
    evaluation_metric_identities: tuple[str, ...] = ()
    methodology_identity_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)


class ScientificExecutionAuthorization(BaseModel):
    """Opaque-by-convention grant returned only after all pre-access checks."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    grant_id: Literal["r5_05_07_scientific_execution_grant_v1"] = (
        "r5_05_07_scientific_execution_grant_v1"
    )
    grant_token: str = Field(pattern=SHA256_PATTERN)
    plan_identity_sha256: str = Field(pattern=SHA256_PATTERN)
    approval_record_sha256: str = Field(pattern=SHA256_PATTERN)
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    dataset_sha256: str = Field(pattern=SHA256_PATTERN)
    prediction_sha256: str = Field(pattern=SHA256_PATTERN)
    freeze_identity_sha256: str = Field(pattern=SHA256_PATTERN)
    eligible_sample_set_sha256: str = Field(pattern=SHA256_PATTERN)
    source_content_aggregate_sha256: str = Field(pattern=SHA256_PATTERN)
    methodology_identity_sha256: str = Field(pattern=SHA256_PATTERN)
    scientific_verdict: Literal["R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"] = (
        "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"
    )


class GoldConversionError(ValueError):
    """Canonical annotation staging cannot be converted safely."""


class TrackBSourceIdentityError(ValueError):
    """A source path is outside the declared Track B scope or changed."""


class GoldConversionReport(BaseModel):
    """Safe conversion summary; conversion never implies independent Gold."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    total_records: int = Field(ge=0)
    validation_valid: bool
    candidate_only: Literal[True] = True
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _normalized_text_digest(text: str) -> str:
    return hashlib.sha256(" ".join(text.casefold().split()).encode("utf-8")).hexdigest()


def _character_3grams(text: str) -> frozenset[str]:
    normalized = " ".join(text.casefold().split())
    if not normalized:
        return frozenset()
    padded = f"  {normalized}  "
    return frozenset(padded[index : index + 3] for index in range(len(padded) - 2))


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _safe_relative_path(path: str | Path, root: Path) -> tuple[Path, str]:
    raw = Path(path)
    if raw.is_absolute() or ".." in raw.parts:
        raise TrackBSourceIdentityError("unsafe repository-relative path")
    candidate = (root / raw).resolve()
    if not candidate.is_relative_to(root) or (root / raw).is_symlink():
        raise TrackBSourceIdentityError("unsafe or symlinked source path")
    return candidate, raw.as_posix()


def capture_track_b_source_snapshot(
    repo_root: str | Path | None = None,
    *,
    source_scope: Sequence[str] = TRACK_B_SOURCE_SCOPE,
    snapshot_id: Literal[
        "r5_05_07_track_b_source_snapshot_v1",
        "r5_05_07_track_b_source_snapshot_v2",
        "r5_05_07_track_b_source_snapshot_v3",
    ] = "r5_05_07_track_b_source_snapshot_v3",
) -> TrackBSourceContentSnapshot:
    """Hash the explicit Track B source scope, including untracked source files."""

    root = Path(repo_root or Path.cwd()).resolve()
    identities: list[TrackBSourceFileIdentity] = []
    try:
        for relative in sorted(set(source_scope)):
            candidate, safe_relative = _safe_relative_path(relative, root)
            if not candidate.is_file():
                raise TrackBSourceIdentityError("required Track B source file is unavailable")
            identities.append(
                TrackBSourceFileIdentity(
                    path=safe_relative,
                    sha256=bytes_sha256(candidate.read_bytes()),
                )
            )
    except TrackBSourceIdentityError:
        raise
    except OSError as exc:
        raise TrackBSourceIdentityError("Track B source file cannot be verified") from exc
    ordered = tuple(sorted(identities, key=lambda item: item.path))
    aggregate = _digest({"files": [item.model_dump(mode="json") for item in ordered]})
    return TrackBSourceContentSnapshot(
        snapshot_id=snapshot_id,
        scope=tuple(item.path for item in ordered),
        files=ordered,
        aggregate_sha256=aggregate,
        verification_status="verified",
    )


def verify_track_b_source_snapshot(
    snapshot: TrackBSourceContentSnapshot,
    repo_root: str | Path | None = None,
) -> bool:
    """Detect any relevant byte change between capture and finalization."""

    current = capture_track_b_source_snapshot(
        repo_root,
        source_scope=snapshot.scope,
        snapshot_id=snapshot.snapshot_id,
    )
    return current == snapshot


def _selected_sample_set_identity(sample_ids: Sequence[str]) -> str:
    return _digest({"sample_ids": sorted(sample_ids)})


def canonicalize_prediction_snapshot(
    predictions: Sequence[StudentPrediction],
    *,
    expected_sample_ids: Sequence[str],
    dataset_id: str,
    dataset_version: str,
    model_name: str,
    run_id: str,
    inference_config: Mapping[str, object],
    model_revision: str | None = None,
    adapter_id: str | None = None,
    adapter_sha256: str | None = None,
    tokenizer_revision: str | None = None,
    prompt_version: str | None = None,
) -> tuple[bytes, PredictionSnapshotProvenance]:
    """Canonicalize an eager prediction snapshot without running inference."""

    expected = tuple(expected_sample_ids)
    expected_set = set(expected)
    if len(expected_set) != len(expected):
        raise ValueError("expected sample IDs must be unique")
    rows: dict[str, StudentPrediction] = {}
    for prediction in predictions:
        if prediction.sample_id in rows:
            raise ValueError("duplicate prediction sample ID")
        if prediction.sample_id not in expected_set:
            raise ValueError("unknown prediction sample ID")
        rows[prediction.sample_id] = prediction
    if set(rows) != expected_set:
        raise ValueError("prediction sample IDs do not match expected sample IDs")
    ordered = [rows[sample_id] for sample_id in expected]
    content = jsonl_bytes(ordered)
    status_counts: dict[str, int] = defaultdict(int)
    for prediction in ordered:
        status_counts[prediction.status.value] += 1
    provenance = PredictionSnapshotProvenance(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        selected_sample_set_sha256=_selected_sample_set_identity(expected),
        prediction_sha256=bytes_sha256(content),
        model_name=model_name,
        model_revision=model_revision,
        adapter_id=adapter_id,
        adapter_sha256=adapter_sha256,
        tokenizer_revision=tokenizer_revision,
        prompt_version=prompt_version,
        inference_config_sha256=_digest(dict(inference_config)),
        run_id=run_id,
        sample_count=len(ordered),
        status_counts=dict(sorted(status_counts.items())),
    )
    return content, provenance


def write_prediction_snapshot(
    path: str | Path,
    content: bytes,
    *,
    overwrite: bool = False,
) -> None:
    """Write a prediction snapshot atomically, refusing collisions by default."""

    output = Path(path)
    if output.is_symlink() or (output.exists() and not overwrite):
        raise FileExistsError("prediction snapshot output exists or is a symlink")
    atomic_write_bytes(output, content)


def verify_prediction_snapshot_bytes(
    path: str | Path,
    provenance: PredictionSnapshotProvenance,
) -> bool:
    """Verify prediction bytes against the captured checksum without parsing payloads."""

    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        return False
    return bytes_sha256(candidate.read_bytes()) == provenance.prediction_sha256


def convert_canonical_annotation_records(
    records: Iterable[Mapping[str, object]],
    *,
    dataset_id: str,
    dataset_version: str,
    split: Literal["train", "validation", "test"] = "validation",
    eligibility: str = "INSUFFICIENT_EVIDENCE",
    entity_type_map: Mapping[str, str] | None = None,
    relation_type_map: Mapping[str, str] | None = None,
    concept_id_map: Mapping[str, str] | None = None,
) -> tuple[GoldDataset, GoldConversionReport]:
    """Convert a documented adapter's canonical mappings into the Gold contract.

    This is intentionally not an n2c2/BioRED/BC5CDR parser.  A dataset-specific
    adapter must first normalize its documented fields to the small mapping
    accepted here.  Unknown annotations are retained for validator diagnostics;
    labels are never dropped or silently guessed.
    """

    entity_map = dict(entity_type_map or {})
    relation_map = dict(relation_type_map or {})
    concept_map = dict(concept_id_map or {})
    converted: list[GoldRecord] = []
    conversion_warnings: list[str] = []
    for index, raw in enumerate(records):
        if not isinstance(raw, Mapping):
            raise GoldConversionError(f"record {index} is not an object")
        payload = dict(raw)
        source = payload.pop("source_document", None)
        if source is None:
            source = {
                key: payload.pop(key)
                for key in ("source_document_id", "source_text", "source_text_reference")
                if key in payload
            }
        if not isinstance(source, Mapping):
            raise GoldConversionError(f"record {index} source_document is not an object")
        source_payload = dict(source)
        if "document_id" not in source_payload and "source_document_id" in source_payload:
            source_payload["document_id"] = source_payload.pop("source_document_id")
        entities = payload.get("entities", [])
        if not isinstance(entities, list):
            raise GoldConversionError(f"record {index} entities is not a list")
        normalized_entities: list[dict[str, object]] = []
        for entity_index, entity in enumerate(entities):
            if not isinstance(entity, Mapping):
                raise GoldConversionError(f"record {index} entity {entity_index} is not an object")
            normalized = dict(entity)
            raw_type = normalized.get("entity_type", normalized.get("type"))
            if not isinstance(raw_type, str):
                raise GoldConversionError(f"record {index} entity {entity_index} has no type")
            normalized["entity_type"] = entity_map.get(raw_type, raw_type)
            concept = normalized.get("concept_mapping")
            if isinstance(concept, Mapping) and concept.get("concept_id") in concept_map:
                rewritten = dict(concept)
                rewritten["concept_id"] = concept_map[str(concept["concept_id"])]
                normalized["concept_mapping"] = rewritten
            normalized_entities.append(normalized)
        relations = payload.get("relations", [])
        if not isinstance(relations, list):
            raise GoldConversionError(f"record {index} relations is not a list")
        normalized_relations: list[dict[str, object]] = []
        for relation_index, relation in enumerate(relations):
            if not isinstance(relation, Mapping):
                raise GoldConversionError(
                    f"record {index} relation {relation_index} is not an object"
                )
            normalized = dict(relation)
            raw_type = normalized.get("relation_type", normalized.get("type"))
            if not isinstance(raw_type, str):
                raise GoldConversionError(f"record {index} relation {relation_index} has no type")
            normalized["relation_type"] = relation_map.get(raw_type, raw_type)
            normalized_relations.append(normalized)
        payload["source_document"] = source_payload
        payload["entities"] = normalized_entities
        payload["relations"] = normalized_relations
        payload.setdefault("source_document_id", source_payload.get("document_id"))
        if payload.get("source_document_id") is None:
            raise GoldConversionError(f"record {index} has no source document identity")
        if "gold_provenance" not in payload:
            conversion_warnings.append(f"record_{index}:missing_gold_provenance")
        try:
            converted.append(GoldRecord.model_validate(payload))
        except Exception as exc:
            raise GoldConversionError(f"record {index} failed Gold record conversion") from exc

    try:
        dataset = GoldDataset(
            contract_id=GOLD_CONTRACT_ID,
            contract_version=GOLD_CONTRACT_VERSION,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            split=split,
            eligibility=eligibility,
            records=converted,
        )
    except Exception as exc:
        raise GoldConversionError(
            "converted records failed Gold dataset schema validation"
        ) from exc
    validation = GoldDatasetValidator().validate(dataset)
    report = GoldConversionReport(
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.dataset_version,
        total_records=len(dataset.records),
        validation_valid=validation.valid,
        errors=tuple(sorted({error.code for error in validation.errors})),
        warnings=tuple(
            sorted({warning.code for warning in validation.warnings} | set(conversion_warnings))
        ),
    )
    return dataset, report


def audit_gold_lineage(
    dataset: GoldDataset,
    *,
    known_training_sample_ids: Iterable[str] = (),
    known_training_document_ids: Iterable[str] = (),
    known_training_parent_ids: Iterable[str] = (),
    known_training_text_digests: Iterable[str] = (),
    near_duplicate_threshold: float = 0.9,
) -> GoldLineageAuditReport:
    """Audit declared lineage and normalized-text identities in one Gold object.

    This function operates on a caller-supplied, already-authorized in-memory
    ``GoldDataset``.  It never reads paths or payload files and never claims a
    global absence of pretraining or external-corpus contamination.
    """

    if not 0.0 <= near_duplicate_threshold <= 1.0:
        raise ValueError("near_duplicate_threshold must be between zero and one")
    records = tuple(dataset.records)
    known_samples = set(known_training_sample_ids)
    known_documents = set(known_training_document_ids)
    known_parents = set(known_training_parent_ids)
    known_texts = set(known_training_text_digests)
    issues: list[GoldLineageIssue] = []

    sample_groups: dict[str, list[str]] = defaultdict(list)
    document_groups: dict[str, list[str]] = defaultdict(list)
    text_groups: dict[str, list[str]] = defaultdict(list)
    parent_groups: dict[str, list[str]] = defaultdict(list)
    text_grams: dict[str, frozenset[str]] = {}
    for record in records:
        sample_groups[record.sample_id].append(record.sample_id)
        document_groups[record.source_document_id].append(record.sample_id)
        source_text = record.source_document.source_text
        if source_text is not None:
            text_digest = _normalized_text_digest(source_text)
            text_groups[text_digest].append(record.sample_id)
            text_grams[record.sample_id] = _character_3grams(source_text)
        if record.lineage_parent_id:
            parent_groups[record.lineage_parent_id].append(record.sample_id)

    for sample_id, sample_ids in sorted(sample_groups.items()):
        if len(sample_ids) > 1:
            issues.append(
                GoldLineageIssue(
                    code="DUPLICATE_SAMPLE_ID",
                    severity="blocking",
                    sample_ids=tuple(sorted(sample_ids)),
                    detail="sample_id occurs more than once in the candidate population.",
                )
            )
    for document_id, sample_ids in sorted(document_groups.items()):
        if len(sample_ids) > 1 and not any(
            record.lineage_parent_id
            for record in records
            if record.source_document_id == document_id
        ):
            issues.append(
                GoldLineageIssue(
                    code="UNDECLARED_SHARED_SOURCE_DOCUMENT",
                    severity="blocking",
                    sample_ids=tuple(sorted(sample_ids)),
                    detail=(
                        "multiple samples share a source document without declared parent lineage."
                    ),
                )
            )
    for text_digest, sample_ids in sorted(text_groups.items()):
        if len(sample_ids) > 1:
            issues.append(
                GoldLineageIssue(
                    code="DUPLICATE_NORMALIZED_TEXT",
                    severity="blocking",
                    sample_ids=tuple(sorted(sample_ids)),
                    detail="normalized source text is duplicated within the candidate population.",
                )
            )
        if text_digest in known_texts:
            issues.append(
                GoldLineageIssue(
                    code="KNOWN_TRAINING_TEXT_OVERLAP",
                    severity="blocking",
                    sample_ids=tuple(sorted(sample_ids)),
                    detail="normalized source text matches a supplied training identity.",
                )
            )
    for record in records:
        if record.sample_id in known_samples:
            issues.append(
                GoldLineageIssue(
                    code="KNOWN_TRAINING_SAMPLE_OVERLAP",
                    severity="blocking",
                    sample_ids=(record.sample_id,),
                    detail="sample_id matches a supplied training identity.",
                )
            )
        if record.source_document_id in known_documents:
            issues.append(
                GoldLineageIssue(
                    code="KNOWN_TRAINING_DOCUMENT_OVERLAP",
                    severity="blocking",
                    sample_ids=(record.sample_id,),
                    detail="source_document_id matches a supplied training identity.",
                )
            )
        if record.lineage_parent_id in known_parents:
            issues.append(
                GoldLineageIssue(
                    code="KNOWN_TRAINING_PARENT_OVERLAP",
                    severity="blocking",
                    sample_ids=(record.sample_id,),
                    detail="lineage parent matches a supplied training identity.",
                )
            )

    for record in records:
        if record.source_document.source_text is None:
            issues.append(
                GoldLineageIssue(
                    code="SOURCE_TEXT_UNAVAILABLE",
                    severity="warning",
                    sample_ids=(record.sample_id,),
                    detail="source text is unavailable; text-identity checks are bounded.",
                )
            )

    near_duplicates: list[NearDuplicateCandidate] = []
    text_records = [record for record in records if record.source_document.source_text is not None]
    for index, left in enumerate(text_records):
        for right in text_records[index + 1 :]:
            if left.sample_id == right.sample_id:
                continue
            similarity = _jaccard(text_grams[left.sample_id], text_grams[right.sample_id])
            if similarity >= near_duplicate_threshold and similarity < 1.0:
                near_duplicates.append(
                    NearDuplicateCandidate(
                        left_sample_id=min(left.sample_id, right.sample_id),
                        right_sample_id=max(left.sample_id, right.sample_id),
                        similarity=similarity,
                        method="character_3gram_jaccard",
                    )
                )

    ordered_issues = tuple(
        sorted(issues, key=lambda issue: (issue.severity, issue.code, issue.sample_ids))
    )
    return GoldLineageAuditReport(
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.dataset_version,
        split=dataset.split,
        eligibility=dataset.eligibility,
        total_records=len(records),
        unique_source_documents=len(document_groups),
        parent_cluster_count=len(parent_groups) or len(records),
        normalized_text_groups=len(text_groups),
        valid=not any(issue.severity == "blocking" for issue in ordered_issues),
        issues=ordered_issues,
        near_duplicate_candidates=tuple(
            sorted(
                near_duplicates,
                key=lambda candidate: (
                    candidate.left_sample_id,
                    candidate.right_sample_id,
                ),
            )
        ),
        near_duplicate_threshold=near_duplicate_threshold,
        scope_limitations=(
            "Checks cover only the supplied metadata and declared training identities.",
            "External pretraining contamination and unobserved near-duplicate text remain unknown.",
            "Sealed payloads are not opened or hashed by this utility.",
        ),
    )


def build_gold_freeze_candidate(
    dataset: GoldDataset,
    *,
    lineage_audit: GoldLineageAuditReport | None = None,
    source_artifact_sha256: str | None = None,
) -> GoldFreezeManifest:
    """Create a deterministic, privacy-safe candidate freeze identity.

    The validator is run before hashing.  The returned status is intentionally
    always ``DRAFT_CANDIDATE``; only a separately trusted owner workflow may
    promote the identity into a scientific approval record.
    """

    validation = GoldDatasetValidator().validate(dataset)
    audit = lineage_audit or audit_gold_lineage(dataset)
    # The selected sample-set identity is deliberately the same canonical
    # sample-ID identity used by prediction snapshots and the accepted
    # provenance contract.  Source-document and parent lineage are bound
    # separately below; mixing them into this digest makes Gold/prediction
    # binding impossible even when they select exactly the same samples.
    sample_identity = [
        record.sample_id for record in sorted(dataset.records, key=lambda item: item.sample_id)
    ]
    lineage_identity = [
        {
            "sample_id": record.sample_id,
            "parent_id": record.lineage_parent_id,
            "parent_dataset_id": record.lineage_parent_dataset_id,
        }
        for record in sorted(dataset.records, key=lambda item: item.sample_id)
    ]
    provenance_identity = [
        {
            "sample_id": record.sample_id,
            "annotation_status": record.annotation_status,
            "provenance": (
                record.gold_provenance.model_dump(mode="json")
                if record.gold_provenance is not None
                else None
            ),
        }
        for record in sorted(dataset.records, key=lambda item: item.sample_id)
    ]
    canonical_dataset = dataset.model_dump(mode="json")
    canonical_dataset["records"] = sorted(
        canonical_dataset["records"], key=lambda item: item["sample_id"]
    )
    manifest = GoldFreezeManifest(
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.dataset_version,
        split=dataset.split,
        eligibility=dataset.eligibility,
        contract_id=dataset.contract_id,
        contract_version=dataset.contract_version,
        total_records=len(dataset.records),
        selected_sample_set_sha256=_selected_sample_set_identity(sample_identity),
        dataset_content_sha256=_digest(canonical_dataset),
        lineage_sha256=_digest(lineage_identity),
        annotation_provenance_sha256=_digest(provenance_identity),
        source_artifact_sha256=source_artifact_sha256,
        validation_valid=validation.valid,
        lineage_audit_valid=audit.valid,
    )
    return manifest.model_copy(
        update={"freeze_record_sha256": _digest(manifest.model_dump(mode="json"))}
    )


def verify_gold_freeze_candidate(
    manifest: GoldFreezeManifest,
    dataset: GoldDataset,
    *,
    artifact_path: str | Path | None = None,
    artifact_root: str | Path | None = None,
) -> GoldFreezeVerificationReport:
    """Compare a candidate freeze with current bytes and metadata.

    The optional artifact path is checked only when explicitly supplied.  It is
    never inferred from dataset identifiers, and symlinks/out-of-root paths are
    rejected before reading.
    """

    expected = build_gold_freeze_candidate(
        dataset,
        source_artifact_sha256=manifest.source_artifact_sha256,
    )
    errors: list[str] = []
    dataset_match = (
        manifest.dataset_id == expected.dataset_id
        and manifest.dataset_version == expected.dataset_version
        and manifest.split == expected.split
        and manifest.eligibility == expected.eligibility
    )
    sample_match = manifest.selected_sample_set_sha256 == expected.selected_sample_set_sha256
    content_match = manifest.dataset_content_sha256 == expected.dataset_content_sha256
    lineage_match = manifest.lineage_sha256 == expected.lineage_sha256
    annotation_match = (
        manifest.annotation_provenance_sha256 == expected.annotation_provenance_sha256
    )
    contract_match = (
        manifest.contract_id == dataset.contract_id
        and manifest.contract_version == dataset.contract_version
    )
    freeze_record_match = manifest.freeze_record_sha256 == expected.freeze_record_sha256
    artifact_match = True
    if manifest.source_artifact_sha256 is not None and artifact_path is None:
        artifact_match = False
        errors.append("FREEZE_ARTIFACT_PATH_REQUIRED")
    if artifact_path is not None:
        if manifest.source_artifact_sha256 is None:
            artifact_match = False
            errors.append("FREEZE_ARTIFACT_CHECKSUM_MISSING")
        candidate = Path(artifact_path)
        root = Path(artifact_root or candidate.parent).resolve()
        try:
            if candidate.is_symlink():
                raise TrackBSourceIdentityError("artifact path is a symlink")
            resolved_candidate = candidate.resolve()
            resolved, _ = _safe_relative_path(resolved_candidate.relative_to(root), root)
        except (ValueError, TrackBSourceIdentityError):
            artifact_match = False
            errors.append("FREEZE_ARTIFACT_PATH_UNSAFE")
        else:
            if not resolved.is_file() or resolved.is_symlink():
                artifact_match = False
                errors.append("FREEZE_ARTIFACT_UNAVAILABLE")
            elif manifest.source_artifact_sha256 is not None:
                actual = bytes_sha256(resolved.read_bytes())
                artifact_match = actual == manifest.source_artifact_sha256
                if not artifact_match:
                    errors.append("FREEZE_ARTIFACT_CHECKSUM_MISMATCH")
    if not dataset_match:
        errors.append("FREEZE_DATASET_IDENTITY_MISMATCH")
    if not sample_match:
        errors.append("FREEZE_SAMPLE_SET_MISMATCH")
    if not content_match:
        errors.append("FREEZE_DATASET_CONTENT_MISMATCH")
    if not lineage_match:
        errors.append("FREEZE_LINEAGE_IDENTITY_MISMATCH")
    if not annotation_match:
        errors.append("FREEZE_ANNOTATION_IDENTITY_MISMATCH")
    if not contract_match:
        errors.append("FREEZE_CONTRACT_IDENTITY_MISMATCH")
    if not freeze_record_match:
        errors.append("FREEZE_RECORD_IDENTITY_MISMATCH")
    if not manifest.validation_valid:
        errors.append("FREEZE_VALIDATION_NOT_PASSED")
    if not manifest.lineage_audit_valid:
        errors.append("FREEZE_LINEAGE_AUDIT_NOT_PASSED")
    return GoldFreezeVerificationReport(
        verified=not errors,
        dataset_identity_match=dataset_match,
        content_identity_match=content_match,
        sample_identity_match=sample_match,
        lineage_identity_match=lineage_match,
        annotation_identity_match=annotation_match,
        artifact_identity_match=artifact_match,
        contract_identity_match=contract_match,
        freeze_record_identity_match=freeze_record_match,
        errors=tuple(dict.fromkeys(errors)),
    )


def verify_approved_protocol_envelope(
    envelope: ScientificProvenanceEnvelope,
    *,
    trusted_approval_record_sha256: str | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Validate approval-envelope structure without authenticating its creator."""

    errors: list[str] = []
    if envelope.approval_status != "APPROVED":
        errors.append("PROTOCOL_APPROVAL_PENDING")
    if envelope.approval_record_sha256 is None:
        errors.append("APPROVAL_RECORD_IDENTITY_MISSING")
    elif trusted_approval_record_sha256 != envelope.approval_record_sha256:
        errors.append("APPROVAL_RECORD_IDENTITY_MISMATCH")
    return not errors, tuple(errors)


def verify_scientific_provenance_envelope(
    envelope: ScientificProvenanceEnvelope,
    *,
    expected_plan_identity_sha256: str | None = None,
    expected_run_id: str | None = None,
    expected_manifest_sha256: str | None = None,
    expected_artifact_bundle_sha256: str | None = None,
    expected_approval_record_sha256: str | None = None,
    expected_source_content_aggregate_sha256: str | None = None,
    expected_methodology_identity_sha256: str | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Verify execution-bound envelope identities without authenticating owners."""

    errors: list[str] = []
    comparisons = (
        ("PLAN_IDENTITY_MISMATCH", envelope.plan_identity_sha256, expected_plan_identity_sha256),
        ("RUN_IDENTITY_MISMATCH", envelope.run_id, expected_run_id),
        ("MANIFEST_IDENTITY_MISMATCH", envelope.manifest_sha256, expected_manifest_sha256),
        (
            "ARTIFACT_BUNDLE_IDENTITY_MISMATCH",
            envelope.artifact_bundle_sha256,
            expected_artifact_bundle_sha256,
        ),
        (
            "APPROVAL_RECORD_IDENTITY_MISMATCH",
            envelope.approval_record_sha256,
            expected_approval_record_sha256,
        ),
        (
            "SOURCE_CONTENT_IDENTITY_MISMATCH",
            envelope.source_content_aggregate_sha256,
            expected_source_content_aggregate_sha256,
        ),
        (
            "METHODOLOGY_IDENTITY_MISMATCH",
            envelope.methodology_identity_sha256,
            expected_methodology_identity_sha256,
        ),
    )
    for code, actual, expected in comparisons:
        if expected is not None and actual != expected:
            errors.append(code)
    if envelope.execution_status == "COMPLETED" and envelope.lifecycle_status != "completed":
        errors.append("LIFECYCLE_STATUS_MISMATCH")
    if envelope.scientific_verdict == "R5_05_SCIENTIFIC_ACCEPTANCE_PASS":
        if envelope.approval_status != "APPROVED" or envelope.execution_status != "COMPLETED":
            errors.append("SCIENTIFIC_PASS_PREREQUISITES_INCOMPLETE")
    return not errors, tuple(errors)


def build_scientific_provenance_envelope(
    *,
    protocol_id: str,
    protocol_version: str,
    protocol_document_sha256: str,
    protocol_specification_sha256: str,
    plan_identity_sha256: str,
    dataset: GoldDataset,
    freeze_manifest: GoldFreezeManifest | None,
    prediction: PredictionSnapshotProvenance,
    model_name: str,
    inference_config: Mapping[str, object],
    ontology_identity: str,
    index_identity: str,
    statistical_policy: str,
    source_content_aggregate_sha256: str,
    model_revision: str | None = None,
    adapter_id: str | None = None,
    adapter_sha256: str | None = None,
    tokenizer_revision: str | None = None,
    prompt_version: str | None = None,
    approval_record_sha256: str | None = None,
    approval_status: Literal["DRAFT_PENDING_OWNER_APPROVAL", "APPROVED"] = (
        "DRAFT_PENDING_OWNER_APPROVAL"
    ),
    freeze_identity_sha256: str | None = None,
    dataset_sha256: str | None = None,
    run_id: str | None = None,
    execution_status: Literal["NOT_STARTED", "COMPLETED", "BLOCKED", "FAILED"] = "NOT_STARTED",
    lifecycle_status: str | None = None,
    manifest_sha256: str | None = None,
    artifact_bundle_sha256: str | None = None,
    scientific_verdict: Literal[
        "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED", "R5_05_SCIENTIFIC_ACCEPTANCE_PASS"
    ] = "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED",
    scientific_scoring_version: str | None = None,
    evaluation_scope_identity: str | None = None,
    evaluation_scope_version: str | None = None,
    evaluation_metric_identities: Sequence[str] = (),
    methodology_identity_sha256: str | None = None,
) -> ScientificProvenanceEnvelope:
    """Build a DRAFT envelope; owner approval is never inferred or created."""

    if (
        dataset.dataset_id != prediction.dataset_id
        or dataset.dataset_version != prediction.dataset_version
    ):
        raise ValueError("dataset and prediction identities differ")
    if freeze_manifest is not None and freeze_manifest.dataset_id != dataset.dataset_id:
        raise ValueError("freeze and dataset identities differ")
    resolved_freeze_identity = freeze_identity_sha256 or (
        freeze_manifest.freeze_record_sha256 if freeze_manifest is not None else None
    )
    if resolved_freeze_identity is None:
        raise ValueError("freeze identity is required")
    resolved_dataset_sha256 = dataset_sha256 or (
        freeze_manifest.source_artifact_sha256 or freeze_manifest.dataset_content_sha256
        if freeze_manifest is not None
        else None
    )
    if resolved_dataset_sha256 is None:
        raise ValueError("dataset freeze checksum is required")
    return ScientificProvenanceEnvelope(
        approval_status=approval_status,
        protocol_id=protocol_id,
        protocol_version=protocol_version,
        protocol_document_sha256=protocol_document_sha256,
        protocol_specification_sha256=protocol_specification_sha256,
        plan_identity_sha256=plan_identity_sha256,
        approval_record_sha256=approval_record_sha256,
        run_id=run_id,
        execution_status=execution_status,
        lifecycle_status=lifecycle_status,
        manifest_sha256=manifest_sha256,
        artifact_bundle_sha256=artifact_bundle_sha256,
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.dataset_version,
        dataset_sha256=resolved_dataset_sha256,
        selected_sample_set_sha256=prediction.selected_sample_set_sha256,
        freeze_identity_sha256=resolved_freeze_identity,
        prediction_sha256=prediction.prediction_sha256,
        model_name=model_name,
        model_revision=model_revision,
        adapter_id=adapter_id,
        adapter_sha256=adapter_sha256,
        tokenizer_revision=tokenizer_revision,
        prompt_version=prompt_version,
        inference_config_sha256=_digest(dict(inference_config)),
        ontology_identity=ontology_identity,
        index_identity=index_identity,
        statistical_policy=statistical_policy,
        source_content_aggregate_sha256=source_content_aggregate_sha256,
        scientific_verdict=scientific_verdict,
        scientific_scoring_version=scientific_scoring_version,
        evaluation_scope_identity=evaluation_scope_identity,
        evaluation_scope_version=evaluation_scope_version,
        evaluation_metric_identities=tuple(evaluation_metric_identities),
        methodology_identity_sha256=methodology_identity_sha256,
    )


def authorize_scientific_execution(
    *,
    plan: object,
    trusted_approval_record_path: str | Path,
    trusted_approval_anchor: str | None,
    trusted_plan_identity: str | None,
    freeze_manifest: GoldFreezeManifest,
    prediction: PredictionSnapshotProvenance,
    source_snapshot: TrackBSourceContentSnapshot,
    source_repo_root: str | Path | None = None,
) -> ScientificExecutionAuthorization:
    """Create a grant only after trusted approval and metadata identities match.

    This function is intentionally separate from advisory readiness.  It does
    not read Gold/prediction payloads and rejects draft/synthetic/development
    plans before a scientific runner may open any protected bytes.
    """

    from medtext2kg.evaluation.acceptance import (
        AcceptanceFailure,
        AcceptanceMode,
        AcceptancePlan,
        compute_acceptance_plan_identity,
        load_trusted_approval_record,
        validate_acceptance_plan,
    )

    if not isinstance(plan, AcceptancePlan) or plan.mode is not AcceptanceMode.SCIENTIFIC:
        raise AcceptanceFailure("SCIENTIFIC_PLAN_REQUIRED")
    if plan.scientific_methodology is None:
        raise AcceptanceFailure("SCIENTIFIC_METHODOLOGY_REQUIRED")
    if plan.synthetic_fixture or plan.eligibility != "ELIGIBLE_VALIDATION":
        raise AcceptanceFailure("SCIENTIFIC_ELIGIBILITY_REQUIRED")
    if freeze_manifest.freeze_status != "OWNER_APPROVED":
        raise AcceptanceFailure("SCIENTIFIC_APPROVED_FREEZE_REQUIRED")
    if (
        not freeze_manifest.validation_valid
        or not freeze_manifest.lineage_audit_valid
        or freeze_manifest.source_artifact_sha256 is None
        or freeze_manifest.freeze_record_sha256 is None
    ):
        raise AcceptanceFailure("SCIENTIFIC_FREEZE_EVIDENCE_INCOMPLETE")
    if plan.plan_identity_sha256 != compute_acceptance_plan_identity(plan):
        raise AcceptanceFailure("ACCEPTANCE_PLAN_IDENTITY_MISMATCH")
    protocol = validate_acceptance_plan(
        plan,
        trusted_approval_anchor=trusted_approval_anchor,
        trusted_plan_identity=trusted_plan_identity,
        trusted_approval_record_path=trusted_approval_record_path,
    )
    record = load_trusted_approval_record(trusted_approval_record_path)
    if record.content_sha256 is None:
        raise AcceptanceFailure("TRUSTED_APPROVAL_RECORD_INVALID")
    if (
        freeze_manifest.dataset_id != plan.dataset_id
        or freeze_manifest.dataset_version != plan.dataset_version
    ):
        raise AcceptanceFailure("FREEZE_DATASET_IDENTITY_MISMATCH")
    if (
        prediction.dataset_id != plan.dataset_id
        or prediction.dataset_version != plan.dataset_version
    ):
        raise AcceptanceFailure("PREDICTION_DATASET_IDENTITY_MISMATCH")
    expected_dataset_sha256 = (
        freeze_manifest.source_artifact_sha256 or freeze_manifest.dataset_content_sha256
    )
    if plan.dataset_sha256 != expected_dataset_sha256:
        raise AcceptanceFailure("FREEZE_DATASET_SNAPSHOT_MISMATCH")
    if prediction.selected_sample_set_sha256 != freeze_manifest.selected_sample_set_sha256:
        raise AcceptanceFailure("SELECTED_SAMPLE_SET_IDENTITY_MISMATCH")
    if (
        plan.scientific_methodology.eligible_sample_set_sha256 is not None
        and plan.scientific_methodology.eligible_sample_set_sha256
        != freeze_manifest.selected_sample_set_sha256
    ):
        raise AcceptanceFailure("SCIENTIFIC_METHODOLOGY_SAMPLE_SET_MISMATCH")
    if plan.prediction_sha256 != prediction.prediction_sha256:
        raise AcceptanceFailure("PREDICTION_SNAPSHOT_CHECKSUM_MISMATCH")
    if not source_snapshot.aggregate_sha256 or source_snapshot.verification_status != "verified":
        raise AcceptanceFailure("SOURCE_SNAPSHOT_UNVERIFIED")
    try:
        source_verified = verify_track_b_source_snapshot(source_snapshot, source_repo_root)
    except TrackBSourceIdentityError as exc:
        raise AcceptanceFailure("SOURCE_SNAPSHOT_UNVERIFIED") from exc
    if not source_verified:
        raise AcceptanceFailure("SOURCE_SNAPSHOT_CHANGED")
    if protocol.document_status != "APPROVED":
        raise AcceptanceFailure("PROTOCOL_OWNER_APPROVAL_REQUIRED")
    grant = ScientificExecutionAuthorization(
        plan_identity_sha256=plan.plan_identity_sha256,
        grant_token=secrets.token_hex(32),
        approval_record_sha256=record.content_sha256,
        dataset_id=plan.dataset_id,
        dataset_version=plan.dataset_version,
        dataset_sha256=plan.dataset_sha256 or freeze_manifest.dataset_content_sha256,
        prediction_sha256=prediction.prediction_sha256,
        freeze_identity_sha256=freeze_manifest.freeze_record_sha256,
        eligible_sample_set_sha256=freeze_manifest.selected_sample_set_sha256,
        source_content_aggregate_sha256=source_snapshot.aggregate_sha256,
        methodology_identity_sha256=plan.scientific_methodology.identity,
    )
    _ISSUED_SCIENTIFIC_GRANTS[grant.grant_token] = (
        grant.plan_identity_sha256,
        grant.approval_record_sha256,
        grant.dataset_id,
        grant.dataset_version,
        grant.dataset_sha256,
        grant.prediction_sha256,
        grant.freeze_identity_sha256,
        grant.eligible_sample_set_sha256,
        grant.source_content_aggregate_sha256,
        grant.methodology_identity_sha256,
    )
    return grant


def verify_scientific_execution_authorization(
    grant: object,
    *,
    plan: object,
    source_snapshot: TrackBSourceContentSnapshot | None = None,
) -> None:
    """Verify the narrow grant binding immediately before payload access."""

    from medtext2kg.evaluation.acceptance import AcceptanceFailure, AcceptancePlan

    if not isinstance(grant, ScientificExecutionAuthorization):
        raise AcceptanceFailure("SCIENTIFIC_AUTHORIZATION_REQUIRED")
    issued = _ISSUED_SCIENTIFIC_GRANTS.get(grant.grant_token)
    if issued is None or issued != (
        grant.plan_identity_sha256,
        grant.approval_record_sha256,
        grant.dataset_id,
        grant.dataset_version,
        grant.dataset_sha256,
        grant.prediction_sha256,
        grant.freeze_identity_sha256,
        grant.eligible_sample_set_sha256,
        grant.source_content_aggregate_sha256,
        grant.methodology_identity_sha256,
    ):
        raise AcceptanceFailure("SCIENTIFIC_AUTHORIZATION_NOT_ISSUED")
    if not isinstance(plan, AcceptancePlan):
        raise AcceptanceFailure("SCIENTIFIC_PLAN_REQUIRED")
    if plan.scientific_methodology is None:
        raise AcceptanceFailure("SCIENTIFIC_METHODOLOGY_REQUIRED")
    if plan.scientific_methodology.identity != grant.methodology_identity_sha256:
        raise AcceptanceFailure("SCIENTIFIC_METHODOLOGY_GRANT_MISMATCH")
    if (
        plan.scientific_methodology.eligible_sample_set_sha256 is not None
        and plan.scientific_methodology.eligible_sample_set_sha256
        != grant.eligible_sample_set_sha256
    ):
        raise AcceptanceFailure("SCIENTIFIC_METHODOLOGY_SAMPLE_SET_MISMATCH")
    if plan.plan_identity_sha256 != grant.plan_identity_sha256:
        raise AcceptanceFailure("SCIENTIFIC_PLAN_GRANT_MISMATCH")
    if plan.dataset_id != grant.dataset_id or plan.dataset_version != grant.dataset_version:
        raise AcceptanceFailure("SCIENTIFIC_DATASET_GRANT_MISMATCH")
    if plan.dataset_sha256 != grant.dataset_sha256:
        raise AcceptanceFailure("SCIENTIFIC_DATASET_SNAPSHOT_GRANT_MISMATCH")
    if plan.prediction_sha256 != grant.prediction_sha256:
        raise AcceptanceFailure("SCIENTIFIC_PREDICTION_SNAPSHOT_GRANT_MISMATCH")
    if not grant.approval_record_sha256 or not grant.freeze_identity_sha256:
        raise AcceptanceFailure("SCIENTIFIC_AUTHORIZATION_INCOMPLETE")
    if source_snapshot is not None:
        if source_snapshot.verification_status != "verified":
            raise AcceptanceFailure("SOURCE_SNAPSHOT_UNVERIFIED")
        if source_snapshot.aggregate_sha256 != grant.source_content_aggregate_sha256:
            raise AcceptanceFailure("SOURCE_SNAPSHOT_CHANGED")


def assess_scientific_readiness(
    checks: Mapping[str, ReadinessState | str],
    *,
    limitations: Sequence[str] = (),
) -> ScientificReadinessReport:
    """Aggregate prerequisite evidence without granting execution authority.

    The caller must provide evidence from trusted workflows.  This helper only
    reports missing/blocked prerequisites; it is intentionally not consulted by
    the Track A executor and cannot bypass its scientific guard.
    """

    ordered_checks = tuple(
        ReadinessCheck(
            check_id=check_id,
            state=ReadinessState(state),
            detail=(
                "Verified prerequisite evidence supplied by the owner workflow."
                if ReadinessState(state) is ReadinessState.VERIFIED
                else "Prerequisite evidence is absent, blocked, or not independently verified."
            ),
        )
        for check_id, state in sorted(checks.items())
    )
    blockers = tuple(
        check.check_id for check in ordered_checks if check.state is not ReadinessState.VERIFIED
    )
    return ScientificReadinessReport(
        state="READY_FOR_OWNER_REVIEW" if not blockers else "BLOCKED",
        checks=ordered_checks,
        blockers=blockers,
        limitations=tuple(
            dict.fromkeys(
                (*ScientificReadinessReport.model_fields["limitations"].default, *limitations)
            )
        ),
    )


__all__ = [
    "GoldFreezeManifest",
    "GoldLineageAuditReport",
    "GoldLineageIssue",
    "ReadinessCheck",
    "ReadinessState",
    "ScientificReadinessReport",
    "assess_scientific_readiness",
    "audit_gold_lineage",
    "build_gold_freeze_candidate",
]
