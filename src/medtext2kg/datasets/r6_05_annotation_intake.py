"""CPU-only intake and adjudication handoff for the R6-05 pilot.

The intake validates two separate initial annotation submissions against the
immutable v4 source package and Gold contract v2. It does
not merge annotations, adjudicate disagreements, or assign Gold eligibility.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from medtext2kg.datasets import r6_05_pilot
from medtext2kg.evaluation.gold_contract import (
    GOLD_CONTRACT_V2_ID,
    GOLD_CONTRACT_V2_VERSION,
    GoldRecordV2,
)
from medtext2kg.evaluation.gold_validator import GoldDatasetValidator
from medtext2kg.ontology.r3_schema import DEFAULT_R3_ONTOLOGY_PATH, load_r3_ontology

R605_SUBMISSION_FORMAT_ID = "r6_05_initial_annotation_submission"
R605_SUBMISSION_FORMAT_VERSION = "2.0.0"
R605_HANDOFF_MANIFEST_VERSION = "r6_05_annotation_handoff_manifest_v3"
R605_HANDOFF_STATUS_VERSION = "r6_05_annotation_handoff_status_v3"
R605_DEFAULT_HANDOFF_ROOT = r6_05_pilot.R605_V4_OUTPUT_ROOT.parent / "r6-05-annotation-intake-v3"

_HANDOFF_PAYLOAD_PATHS = {
    "adjudication/adjudication_metadata.json",
    "source/source_documents.jsonl",
    "submissions/annotator_01.json",
    "submissions/annotator_02.json",
}
_FORBIDDEN_INPUT_KEYS = {
    "candidate",
    "candidate_graph",
    "candidate_output",
    "candidate_reference",
    "candidate_references",
    "condition",
    "condition_id",
    "condition_label",
    "conditions",
    "llm_output",
    "model_output",
    "model_prediction",
    "model_predictions",
    "prediction",
    "predictions",
    "retrieval_context",
    "retrieved_context",
}
_LINEAGE_INPUT_KEYS = {
    "authoring_template_id",
    "lineage_parent_dataset_id",
    "lineage_parent_id",
    "parent_lineage_id",
    "scenario_family_id",
    "transformation_lineage_id",
}


class R605IntakeError(ValueError):
    """Artifact identity or output-safety failure during R6-05 intake."""


class R605IntakeRejected(R605IntakeError):
    """One or more initial submissions failed the deterministic intake checks."""

    def __init__(self, reports: tuple[SubmissionValidationReport, ...]) -> None:
        self.reports = reports
        super().__init__("both submissions must be complete and valid before handoff")


class IntakeDiagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    location: str | None = None
    document_id: str | None = None
    annotation_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class R605InitialSubmission(BaseModel):
    """Strict v2 transport wrapper for one R6-05 initial annotator submission."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    format_id: Literal["r6_05_initial_annotation_submission"]
    format_version: Literal["2.0.0"]
    submission_id: str = Field(min_length=1)
    annotator_id: str = Field(min_length=1)
    gold_contract_id: Literal[GOLD_CONTRACT_V2_ID]
    gold_contract_version: Literal[GOLD_CONTRACT_V2_VERSION]
    records: list[GoldRecordV2] = Field(min_length=1)


class SubmissionValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    valid: bool
    artifact_version: str
    submission_sha256: str
    artifact_manifest_sha256: str
    protocol_sha256: str
    guideline_sha256: str
    gold_contract_id: str
    gold_contract_version: str
    submission_id: str | None = None
    annotator_id: str | None = None
    record_count: int
    missing_document_ids: list[str] = Field(default_factory=list)
    duplicate_document_ids: list[str] = Field(default_factory=list)
    unknown_document_ids: list[str] = Field(default_factory=list)
    errors: list[IntakeDiagnostic] = Field(default_factory=list)
    warnings: list[IntakeDiagnostic] = Field(default_factory=list)


class R605SourceIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str
    source_text: str
    source_sha256: str


class R605HandoffVerification(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    valid: bool
    handoff_root: str
    handoff_manifest_sha256: str
    source_document_count: int
    dual_submission_coverage: int
    human_reviewed: int
    adjudicated: int
    eligible_gold: int
    independence_status: str


class R605HandoffResult(R605HandoffVerification):
    submission_ids: tuple[str, str]
    annotator_ids: tuple[str, str]


@dataclass(frozen=True)
class R605ArtifactContext:
    """Immutable identities and source strings loaded from verified artifact v4."""

    artifact_root: Path
    artifact_version: str
    dataset_id: str
    artifact_manifest_sha256: str
    protocol_id: str
    protocol_sha256: str
    guideline_id: str
    guideline_version: str
    guideline_sha256: str
    gold_contract_id: str
    gold_contract_version: str
    ontology_id: str
    ontology_version: str
    ontology_sha256: str
    source_documents_bytes: bytes
    source_documents: tuple[R605SourceIdentity, ...]


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _jsonl_records(payload: bytes, *, filename: str) -> tuple[dict[str, Any], ...]:
    try:
        lines = payload.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise R605IntakeError(f"{filename} is not UTF-8") from exc
    records: list[dict[str, Any]] = []
    for index, line in enumerate(lines, start=1):
        try:
            value = json.loads(line, object_pairs_hook=_unique_json_object)
        except (json.JSONDecodeError, ValueError) as exc:
            raise R605IntakeError(f"invalid JSON in {filename} line {index}: {exc}") from exc
        if not isinstance(value, dict):
            raise R605IntakeError(f"{filename} line {index} must contain a JSON object")
        records.append(value)
    return tuple(records)


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def _json_bytes(payload: bytes, *, filename: str) -> Any:
    try:
        return json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_unique_json_object,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"invalid JSON number {value}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise R605IntakeError(f"{filename} is not valid strict UTF-8 JSON: {exc}") from exc


def load_r605_artifact_context(
    artifact_root: Path = r6_05_pilot.R605_V4_OUTPUT_ROOT,
    *,
    repository_root: Path,
) -> R605ArtifactContext:
    """Verify and load the exact R6-05 v4 source/policy identities."""

    try:
        verification = r6_05_pilot.verify_r605_artifacts(
            artifact_root,
            repository_root=repository_root,
        )
    except (OSError, ValueError) as exc:
        raise R605IntakeError(f"R6-05 v4 artifact verification failed: {exc}") from exc
    if verification.get("valid") is not True or verification.get("artifact_version") != "v4":
        raise R605IntakeError("annotation intake requires a valid immutable R6-05 v4 artifact")

    manifest_path = artifact_root / "artifact_manifest.json"
    source_path = artifact_root / "source_documents.jsonl"
    protocol_path = artifact_root / "protocol" / r6_05_pilot.R605_PROTOCOL_V3_PATH.name
    guideline_path = artifact_root / "annotator_packet_01" / "annotation_guideline.md"
    contract_path = artifact_root / "gold_contract" / r6_05_pilot.R605_GOLD_CONTRACT_V2_PATH.name
    ontology_path = artifact_root / "ontology" / r6_05_pilot.R605_ONTOLOGY_PATH.name
    try:
        manifest_bytes = manifest_path.read_bytes()
        source_documents_bytes = source_path.read_bytes()
        protocol_bytes = protocol_path.read_bytes()
        guideline_bytes = guideline_path.read_bytes()
        contract_bytes = contract_path.read_bytes()
        ontology_bytes = ontology_path.read_bytes()
        repository_ontology_bytes = DEFAULT_R3_ONTOLOGY_PATH.read_bytes()
    except OSError as exc:
        raise R605IntakeError(f"could not read verified R6-05 intake identities: {exc}") from exc

    manifest = _json_bytes(manifest_bytes, filename=manifest_path.name)
    protocol = yaml.safe_load(protocol_bytes)
    contract = yaml.safe_load(contract_bytes)
    ontology = load_r3_ontology()
    if not all(isinstance(item, dict) for item in (manifest, protocol, contract)):
        raise R605IntakeError(
            "artifact manifest, protocol, or Gold contract has an invalid structure"
        )
    contract_ref = protocol.get("gold_contract", {})
    if (
        manifest.get("manifest_version") != "r6_05_pilot_annotation_package_manifest_v4"
        or manifest.get("protocol_id") != r6_05_pilot.R605_V3_PROTOCOL_ID
        or manifest.get("protocol_sha256") != _sha256(protocol_bytes)
        or verification.get("protocol_sha256") != _sha256(protocol_bytes)
        or protocol.get("protocol_id") != r6_05_pilot.R605_V3_PROTOCOL_ID
        or protocol.get("ontology", {}).get("id") != r6_05_pilot.R605_ONTOLOGY_ID
        or protocol.get("ontology", {}).get("version") != r6_05_pilot.R605_ONTOLOGY_VERSION
        or manifest.get("dataset_id") != r6_05_pilot.R605_V4_DATASET_ID
        or manifest.get("guideline_id") != r6_05_pilot.R605_V2_GUIDELINE_ID
        or manifest.get("guideline_version") != r6_05_pilot.R605_V2_GUIDELINE_VERSION
        or manifest.get("guideline_sha256") != _sha256(guideline_bytes)
        or manifest.get("gold_contract_id") != GOLD_CONTRACT_V2_ID
        or manifest.get("gold_contract_version") != GOLD_CONTRACT_V2_VERSION
        or manifest.get("gold_contract_sha256") != _sha256(contract_bytes)
        or contract.get("contract_id") != GOLD_CONTRACT_V2_ID
        or contract.get("contract_version") != GOLD_CONTRACT_V2_VERSION
        or contract_ref.get("id") != GOLD_CONTRACT_V2_ID
        or contract_ref.get("version") != GOLD_CONTRACT_V2_VERSION
        or manifest.get("ontology_id") != r6_05_pilot.R605_ONTOLOGY_ID
        or manifest.get("ontology_version") != r6_05_pilot.R605_ONTOLOGY_VERSION
        or manifest.get("ontology_sha256") != _sha256(ontology_bytes)
        or ontology_bytes != repository_ontology_bytes
        or ontology.ontology_id != r6_05_pilot.R605_ONTOLOGY_ID
        or ontology.version != r6_05_pilot.R605_ONTOLOGY_VERSION
    ):
        raise R605IntakeError(
            "v4 artifact, protocol, Gold contract, or R3 ontology identities do not agree"
        )

    source_records = _jsonl_records(source_documents_bytes, filename=source_path.name)
    sources: list[R605SourceIdentity] = []
    for record in source_records:
        try:
            source = R605SourceIdentity.model_validate(record)
        except ValidationError as exc:
            raise R605IntakeError(
                "v4 source document record does not match its strict schema"
            ) from exc
        if _sha256(source.source_text.encode("utf-8")) != source.source_sha256:
            raise R605IntakeError(f"v4 source checksum mismatch: {source.document_id}")
        sources.append(source)
    if len(sources) != r6_05_pilot.R605_SOURCE_COUNT:
        raise R605IntakeError("v4 artifact must contain exactly 104 source documents")
    if len({source.document_id for source in sources}) != len(sources):
        raise R605IntakeError("v4 artifact contains duplicate source document IDs")

    return R605ArtifactContext(
        artifact_root=artifact_root,
        artifact_version="v4",
        dataset_id=manifest["dataset_id"],
        artifact_manifest_sha256=_sha256(manifest_bytes),
        protocol_id=protocol["protocol_id"],
        protocol_sha256=_sha256(protocol_bytes),
        guideline_id=manifest["guideline_id"],
        guideline_version=manifest["guideline_version"],
        guideline_sha256=_sha256(guideline_bytes),
        gold_contract_id=GOLD_CONTRACT_V2_ID,
        gold_contract_version=GOLD_CONTRACT_V2_VERSION,
        ontology_id=ontology.ontology_id,
        ontology_version=ontology.version,
        ontology_sha256=_sha256(ontology_bytes),
        source_documents_bytes=source_documents_bytes,
        source_documents=tuple(sources),
    )


def _forbidden_field_diagnostics(
    value: Any,
    *,
    location: str = "$",
) -> list[IntakeDiagnostic]:
    diagnostics: list[IntakeDiagnostic] = []
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            normalized = key_text.casefold()
            child_location = f"{location}.{key_text}"
            if normalized in _FORBIDDEN_INPUT_KEYS:
                diagnostics.append(
                    IntakeDiagnostic(
                        code="FORBIDDEN_SUBMISSION_FIELD",
                        message=(
                            "candidate, model, condition, and retrieval fields are not accepted."
                        ),
                        location=child_location,
                        details={"field_name": key_text},
                    )
                )
            elif normalized in _LINEAGE_INPUT_KEYS and child not in (None, ""):
                diagnostics.append(
                    IntakeDiagnostic(
                        code="INTERNAL_LINEAGE_FORBIDDEN",
                        message=(
                            "internal parent lineage must not be included in an initial submission."
                        ),
                        location=child_location,
                        details={"field_name": key_text},
                    )
                )
            diagnostics.extend(_forbidden_field_diagnostics(child, location=child_location))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            diagnostics.extend(_forbidden_field_diagnostics(child, location=f"{location}[{index}]"))
    return diagnostics


def _provenance_diagnostic(
    provenance: Any,
    *,
    annotator_id: str,
    expected_guideline_version: str,
    location: str,
    document_id: str,
    annotation_id: str | None = None,
) -> list[IntakeDiagnostic]:
    if provenance is None:
        return [
            IntakeDiagnostic(
                code="INITIAL_ANNOTATION_PROVENANCE_REQUIRED",
                message="initial annotation provenance is required by the Gold contract.",
                location=location,
                document_id=document_id,
                annotation_id=annotation_id,
            )
        ]
    diagnostics: list[IntakeDiagnostic] = []
    if provenance.source_type != "human":
        diagnostics.append(
            IntakeDiagnostic(
                code="NON_HUMAN_INITIAL_SUBMISSION",
                message="initial submissions must declare human authorship.",
                location=f"{location}.source_type",
                document_id=document_id,
                annotation_id=annotation_id,
            )
        )
    if provenance.independence != "unknown":
        diagnostics.append(
            IntakeDiagnostic(
                code="INDEPENDENCE_NOT_ESTABLISHED_BY_INTAKE",
                message=(
                    "initial intake records independence as unknown; separate IDs do not "
                    "establish independent annotation."
                ),
                location=f"{location}.independence",
                document_id=document_id,
                annotation_id=annotation_id,
            )
        )
    if provenance.annotator_id != annotator_id:
        diagnostics.append(
            IntakeDiagnostic(
                code="ANNOTATOR_IDENTITY_MISMATCH",
                message="annotation provenance annotator_id must match the submission identity.",
                location=f"{location}.annotator_id",
                document_id=document_id,
                annotation_id=annotation_id,
            )
        )
    if provenance.guideline_version != expected_guideline_version:
        diagnostics.append(
            IntakeDiagnostic(
                code="GUIDELINE_VERSION_MISMATCH",
                message="annotation provenance must cite the bound guideline version.",
                location=f"{location}.guideline_version",
                document_id=document_id,
                annotation_id=annotation_id,
            )
        )
    if provenance.review_status != "unreviewed":
        diagnostics.append(
            IntakeDiagnostic(
                code="INITIAL_SUBMISSION_ALREADY_REVIEWED",
                message="initial submission must remain unreviewed and unadjudicated.",
                location=f"{location}.review_status",
                document_id=document_id,
                annotation_id=annotation_id,
            )
        )
    adjudication_values = (
        provenance.reviewer_id,
        provenance.adjudication_decision,
        provenance.adjudicated_at,
        provenance.rationale_reference,
    )
    if any(item is not None for item in adjudication_values):
        diagnostics.append(
            IntakeDiagnostic(
                code="ADJUDICATION_METADATA_NOT_ALLOWED_AT_INTAKE",
                message="reviewer and adjudication fields must remain empty at initial intake.",
                location=location,
                document_id=document_id,
                annotation_id=annotation_id,
            )
        )
    return diagnostics


def validate_submission_bytes(
    raw_bytes: bytes,
    context: R605ArtifactContext,
) -> SubmissionValidationReport:
    """Validate one raw submission without rewriting or persisting its bytes."""

    raw_sha256 = _sha256(raw_bytes)
    errors: list[IntakeDiagnostic] = []
    warnings: list[IntakeDiagnostic] = []
    try:
        payload = _json_bytes(raw_bytes, filename="submission")
    except R605IntakeError as exc:
        return SubmissionValidationReport(
            valid=False,
            artifact_version=context.artifact_version,
            submission_sha256=raw_sha256,
            artifact_manifest_sha256=context.artifact_manifest_sha256,
            protocol_sha256=context.protocol_sha256,
            guideline_sha256=context.guideline_sha256,
            gold_contract_id=context.gold_contract_id,
            gold_contract_version=context.gold_contract_version,
            record_count=0,
            errors=[
                IntakeDiagnostic(
                    code="INVALID_SUBMISSION_JSON",
                    message=str(exc),
                    location="$",
                )
            ],
        )
    if not isinstance(payload, dict):
        return SubmissionValidationReport(
            valid=False,
            artifact_version=context.artifact_version,
            submission_sha256=raw_sha256,
            artifact_manifest_sha256=context.artifact_manifest_sha256,
            protocol_sha256=context.protocol_sha256,
            guideline_sha256=context.guideline_sha256,
            gold_contract_id=context.gold_contract_id,
            gold_contract_version=context.gold_contract_version,
            record_count=0,
            errors=[
                IntakeDiagnostic(
                    code="SUBMISSION_ROOT_NOT_OBJECT",
                    message="submission root must be one JSON object.",
                    location="$",
                )
            ],
        )

    errors.extend(_forbidden_field_diagnostics(payload))
    try:
        submission = R605InitialSubmission.model_validate(payload)
    except ValidationError as exc:
        errors.extend(
            IntakeDiagnostic(
                code="GOLD_CONTRACT_SCHEMA_ERROR",
                message=(
                    "submission or nested Gold record failed strict Pydantic validation "
                    f"({item.get('type', 'invalid')})."
                ),
                location=".".join(str(part) for part in item.get("loc", ())) or "$",
                details={"pydantic_error_type": item.get("type", "invalid")},
            )
            for item in exc.errors()
        )
        return SubmissionValidationReport(
            valid=False,
            artifact_version=context.artifact_version,
            submission_sha256=raw_sha256,
            artifact_manifest_sha256=context.artifact_manifest_sha256,
            protocol_sha256=context.protocol_sha256,
            guideline_sha256=context.guideline_sha256,
            gold_contract_id=context.gold_contract_id,
            gold_contract_version=context.gold_contract_version,
            record_count=(
                len(payload.get("records", [])) if isinstance(payload.get("records"), list) else 0
            ),
            errors=errors,
        )

    expected_by_id = {source.document_id: source for source in context.source_documents}
    actual_ids = [record.source_document_id for record in submission.records]
    sample_ids = [record.sample_id for record in submission.records]
    counts = Counter(actual_ids)
    duplicate_ids = sorted(document_id for document_id, count in counts.items() if count > 1)
    duplicate_sample_ids = sorted(
        sample_id for sample_id, count in Counter(sample_ids).items() if count > 1
    )
    unknown_ids = sorted(set(actual_ids) - set(expected_by_id))
    missing_ids = sorted(set(expected_by_id) - set(actual_ids))
    if duplicate_ids:
        errors.append(
            IntakeDiagnostic(
                code="DUPLICATE_DOCUMENT_ID",
                message="each source document must occur exactly once in a submission.",
                location="records",
                details={"document_ids": duplicate_ids},
            )
        )
    if duplicate_sample_ids:
        errors.append(
            IntakeDiagnostic(
                code="DUPLICATE_SAMPLE_ID",
                message="sample_id must be unique across the complete submission.",
                location="records",
                details={"sample_ids": duplicate_sample_ids},
            )
        )
    if unknown_ids:
        errors.append(
            IntakeDiagnostic(
                code="DOCUMENT_ID_NOT_IN_ARTIFACT_V4",
                message="submission contains document IDs not present in artifact v4.",
                location="records",
                details={"document_ids": unknown_ids},
            )
        )
    if missing_ids:
        errors.append(
            IntakeDiagnostic(
                code="MISSING_DOCUMENT_ID",
                message="submission must contain every artifact v4 source document exactly once.",
                location="records",
                details={"document_ids": missing_ids},
            )
        )
    if submission.annotator_id.strip() != submission.annotator_id:
        errors.append(
            IntakeDiagnostic(
                code="INVALID_ANNOTATOR_ID",
                message="annotator_id must not contain leading or trailing whitespace.",
                location="annotator_id",
            )
        )

    validator = GoldDatasetValidator(load_r3_ontology())
    for record_index, record in enumerate(submission.records):
        document_id = record.source_document_id
        location = f"records[{record_index}]"
        source = expected_by_id.get(document_id)
        if source is not None:
            if record.source_document.document_id != document_id:
                errors.append(
                    IntakeDiagnostic(
                        code="SOURCE_DOCUMENT_ID_MISMATCH",
                        message="Gold record and nested source document IDs must match.",
                        location=f"{location}.source_document.document_id",
                        document_id=document_id,
                    )
                )
            if record.source_document.source_sha256 != source.source_sha256:
                errors.append(
                    IntakeDiagnostic(
                        code="SOURCE_CHECKSUM_MISMATCH",
                        message="source_sha256 must match the corresponding artifact v4 record.",
                        location=f"{location}.source_document.source_sha256",
                        document_id=document_id,
                    )
                )
            if record.source_document.source_text != source.source_text:
                errors.append(
                    IntakeDiagnostic(
                        code="SOURCE_TEXT_MISMATCH",
                        message="source text must match artifact v4 exactly, including Unicode.",
                        location=f"{location}.source_document.source_text",
                        document_id=document_id,
                    )
                )
            if record.source_document.source_text_reference is not None:
                errors.append(
                    IntakeDiagnostic(
                        code="EXTERNAL_SOURCE_REFERENCE_FORBIDDEN",
                        message=(
                            "submission must carry the exact artifact text, "
                            "not an external reference."
                        ),
                        location=f"{location}.source_document.source_text_reference",
                        document_id=document_id,
                    )
                )
        if record.eligibility not in (None, "INSUFFICIENT_EVIDENCE"):
            errors.append(
                IntakeDiagnostic(
                    code="INITIAL_SUBMISSION_CANNOT_ASSIGN_GOLD_ELIGIBILITY",
                    message="initial submissions must not assign Gold eligibility.",
                    location=f"{location}.eligibility",
                    document_id=document_id,
                )
            )
        if record.lineage_parent_id is not None or record.lineage_parent_dataset_id is not None:
            errors.append(
                IntakeDiagnostic(
                    code="INTERNAL_LINEAGE_FORBIDDEN",
                    message="R6-05 initial submissions must not include parent lineage.",
                    location=location,
                    document_id=document_id,
                )
            )
        if record.annotation_status != "complete":
            errors.append(
                IntakeDiagnostic(
                    code="INCOMPLETE_INITIAL_RECORD",
                    message="every source record must be marked complete for adjudication handoff.",
                    location=f"{location}.annotation_status",
                    document_id=document_id,
                )
            )
        for entity_index, entity in enumerate(record.entities):
            if entity.concept_mapping is None or entity.concept_mapping.status != "not_assessed":
                errors.append(
                    IntakeDiagnostic(
                        code="R605_CONCEPT_MAPPING_MUST_BE_NOT_ASSESSED",
                        message=(
                            "initial R6-05 submissions must defer concept mapping with the "
                            "Gold v2 not_assessed status."
                        ),
                        location=f"{location}.entities[{entity_index}].concept_mapping",
                        document_id=document_id,
                        annotation_id=entity.annotation_id,
                    )
                )
        errors.extend(
            _provenance_diagnostic(
                record.gold_provenance,
                annotator_id=submission.annotator_id,
                expected_guideline_version=context.guideline_version,
                location=f"{location}.gold_provenance",
                document_id=document_id,
            )
        )
        for collection_name, collection_items in (
            ("entities", record.entities),
            ("relations", record.relations),
            ("evidence", record.evidence),
        ):
            for annotation_index, annotation in enumerate(collection_items):
                annotation_id = (
                    annotation.annotation_id
                    if hasattr(annotation, "annotation_id")
                    else annotation.evidence_id
                )
                annotation_location = f"{location}.{collection_name}[{annotation_index}]"
                if annotation.annotation_status != "complete":
                    errors.append(
                        IntakeDiagnostic(
                            code="INCOMPLETE_INITIAL_ANNOTATION",
                            message=(
                                "initial entity, relation, and evidence records must be complete."
                            ),
                            location=f"{annotation_location}.annotation_status",
                            document_id=document_id,
                            annotation_id=annotation_id,
                        )
                    )
                if annotation.review_status != "unreviewed":
                    errors.append(
                        IntakeDiagnostic(
                            code="INITIAL_SUBMISSION_ALREADY_REVIEWED",
                            message="initial annotation records must remain unreviewed.",
                            location=f"{annotation_location}.review_status",
                            document_id=document_id,
                            annotation_id=annotation_id,
                        )
                    )
                errors.extend(
                    _provenance_diagnostic(
                        annotation.provenance,
                        annotator_id=submission.annotator_id,
                        expected_guideline_version=context.guideline_version,
                        location=f"{annotation_location}.provenance",
                        document_id=document_id,
                        annotation_id=annotation_id,
                    )
                )
        for entity_index, entity in enumerate(record.entities):
            mapping = entity.concept_mapping
            if mapping is not None and mapping.provenance is not None:
                errors.extend(
                    _provenance_diagnostic(
                        mapping.provenance,
                        annotator_id=submission.annotator_id,
                        expected_guideline_version=context.guideline_version,
                        location=(
                            f"{location}.entities[{entity_index}].concept_mapping.provenance"
                        ),
                        document_id=document_id,
                        annotation_id=entity.annotation_id,
                    )
                )
        for entity_index, entity in enumerate(record.entities):
            if not entity.evidence_ids:
                errors.append(
                    IntakeDiagnostic(
                        code="ENTITY_EVIDENCE_REQUIRED",
                        message="every scored entity requires at least one evidence annotation.",
                        location=f"{location}.entities[{entity_index}].evidence_ids",
                        document_id=document_id,
                        annotation_id=entity.annotation_id,
                    )
                )
        for relation_index, relation in enumerate(record.relations):
            if not relation.evidence_ids:
                errors.append(
                    IntakeDiagnostic(
                        code="RELATION_EVIDENCE_REQUIRED",
                        message="every scored relation requires at least one evidence annotation.",
                        location=f"{location}.relations[{relation_index}].evidence_ids",
                        document_id=document_id,
                        annotation_id=relation.annotation_id,
                    )
                )
        for evidence_index, evidence in enumerate(record.evidence):
            if evidence.evidence_text is None:
                errors.append(
                    IntakeDiagnostic(
                        code="EXACT_EVIDENCE_TEXT_REQUIRED",
                        message="evidence_text must equal its exact Unicode source substring.",
                        location=f"{location}.evidence[{evidence_index}].evidence_text",
                        document_id=document_id,
                        annotation_id=evidence.evidence_id,
                    )
                )

        gold_result = validator.validate_record(record)
        errors.extend(
            IntakeDiagnostic(
                code=diagnostic.code,
                message=diagnostic.message,
                location=diagnostic.location,
                document_id=diagnostic.source_document_id or document_id,
                annotation_id=diagnostic.annotation_id,
                details=diagnostic.details,
            )
            for diagnostic in gold_result.errors
        )
        warnings.extend(
            IntakeDiagnostic(
                code=diagnostic.code,
                message=diagnostic.message,
                location=diagnostic.location,
                document_id=diagnostic.source_document_id or document_id,
                annotation_id=diagnostic.annotation_id,
                details=diagnostic.details,
            )
            for diagnostic in gold_result.warnings
        )

    return SubmissionValidationReport(
        valid=not errors,
        artifact_version=context.artifact_version,
        submission_sha256=raw_sha256,
        artifact_manifest_sha256=context.artifact_manifest_sha256,
        protocol_sha256=context.protocol_sha256,
        guideline_sha256=context.guideline_sha256,
        gold_contract_id=context.gold_contract_id,
        gold_contract_version=context.gold_contract_version,
        submission_id=submission.submission_id,
        annotator_id=submission.annotator_id,
        record_count=len(submission.records),
        missing_document_ids=missing_ids,
        duplicate_document_ids=duplicate_ids,
        unknown_document_ids=unknown_ids,
        errors=errors,
        warnings=warnings,
    )


def _ensure_safe_handoff_location(
    output_root: Path,
    *,
    repository_root: Path,
    artifact_root: Path,
) -> None:
    if not output_root.is_absolute():
        raise R605IntakeError("handoff root must be an absolute external path")
    for component in reversed((output_root, *output_root.parents)):
        if component.is_symlink():
            raise R605IntakeError(f"refusing symlink in handoff output path: {component}")
    resolved_root = output_root.resolve(strict=False)
    resolved_repository = repository_root.resolve()
    resolved_artifact = artifact_root.resolve()
    if resolved_root == resolved_repository or resolved_repository in resolved_root.parents:
        raise R605IntakeError("handoff output must be outside the repository")
    if resolved_root == resolved_artifact or resolved_artifact in resolved_root.parents:
        raise R605IntakeError("handoff output must be outside the immutable artifact v4 root")


def _ensure_safe_handoff_root(
    output_root: Path,
    *,
    repository_root: Path,
    artifact_root: Path,
) -> None:
    _ensure_safe_handoff_location(
        output_root,
        repository_root=repository_root,
        artifact_root=artifact_root,
    )
    if not output_root.parent.is_dir():
        raise R605IntakeError(f"handoff parent directory is not mounted: {output_root.parent}")
    if not os.access(output_root.parent, os.W_OK):
        raise R605IntakeError(f"handoff parent directory is not writable: {output_root.parent}")
    if output_root.exists():
        raise R605IntakeError(f"handoff root already exists; refusing overwrite: {output_root}")


def _rename_directory_without_replacement(source: Path, destination: Path) -> None:
    """Atomically publish a same-filesystem directory without replacing a target."""

    if sys.platform == "darwin":
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        rename_exclusive = getattr(libc, "renamex_np", None)
        if rename_exclusive is not None:
            rename_exclusive.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
            rename_exclusive.restype = ctypes.c_int
            result = rename_exclusive(
                os.fsencode(source),
                os.fsencode(destination),
                0x00000004,  # RENAME_EXCL
            )
            if result == 0:
                return
            error_number = ctypes.get_errno()
            raise OSError(error_number, os.strerror(error_number), str(destination))
    elif sys.platform.startswith("linux"):
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        rename_at_two = getattr(libc, "renameat2", None)
        if rename_at_two is not None:
            rename_at_two.argtypes = (
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            )
            rename_at_two.restype = ctypes.c_int
            result = rename_at_two(
                -100,  # AT_FDCWD
                os.fsencode(source),
                -100,
                os.fsencode(destination),
                0x00000001,  # RENAME_NOREPLACE
            )
            if result == 0:
                return
            error_number = ctypes.get_errno()
            raise OSError(error_number, os.strerror(error_number), str(destination))

    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"handoff root already exists; refusing overwrite: {destination}")
    os.rename(source, destination)


def _adjudication_metadata(
    context: R605ArtifactContext,
    reports: tuple[SubmissionValidationReport, SubmissionValidationReport],
    submissions: tuple[R605InitialSubmission, R605InitialSubmission],
) -> dict[str, Any]:
    first_records = {record.source_document_id: record for record in submissions[0].records}
    second_records = {record.source_document_id: record for record in submissions[1].records}
    return {
        "status_version": R605_HANDOFF_STATUS_VERSION,
        "workflow_state": "PENDING_SEPARATE_HUMAN_ADJUDICATION",
        "artifact_version": context.artifact_version,
        "artifact_dataset_id": context.dataset_id,
        "artifact_manifest_sha256": context.artifact_manifest_sha256,
        "protocol_id": context.protocol_id,
        "protocol_sha256": context.protocol_sha256,
        "guideline_id": context.guideline_id,
        "guideline_version": context.guideline_version,
        "guideline_sha256": context.guideline_sha256,
        "gold_contract_id": context.gold_contract_id,
        "gold_contract_version": context.gold_contract_version,
        "ontology_id": context.ontology_id,
        "ontology_version": context.ontology_version,
        "ontology_sha256": context.ontology_sha256,
        "source_document_count": len(context.source_documents),
        "dual_submission_coverage": len(context.source_documents),
        "dual_submission_coverage_definition": (
            "Distinct source documents with one valid complete initial submission from each of "
            "the two submitters; this does not represent owner-confirmed human review."
        ),
        "submission_count": 2,
        "initial_annotation_record_count": sum(report.record_count for report in reports),
        "human_reviewed": 0,
        "human_reviewed_definition": (
            "Remains zero until a separate owner-approved attestation process records verified "
            "human review; the intake tool does not provide that process."
        ),
        "human_authorship_attestation": "SELF_DECLARED_PENDING_OWNER_CONFIRMATION",
        "adjudicated": 0,
        "eligible_gold": 0,
        "independence_status": "NOT_ESTABLISHED_BY_INTAKE",
        "annotators": [
            {
                "submission_id": submission.submission_id,
                "submission_sha256": report.submission_sha256,
                "annotator_id": submission.annotator_id,
                "artifact_manifest_sha256": report.artifact_manifest_sha256,
                "protocol_sha256": report.protocol_sha256,
                "guideline_sha256": report.guideline_sha256,
                "gold_contract_id": report.gold_contract_id,
                "gold_contract_version": report.gold_contract_version,
                "validation_warning_codes": sorted({warning.code for warning in report.warnings}),
                "source_type": "human_self_declared",
            }
            for submission, report in zip(submissions, reports, strict=True)
        ],
        "adjudicator": {
            "reviewer_id": None,
            "qualifications_and_training": None,
            "assigned": False,
        },
        "pending_human_attestations": [
            "Confirm each annotator's human authorship and accurate, complete initial review.",
            "Confirm the annotators worked independently; distinct pseudonymous IDs alone "
            "do not prove this.",
            "Record reviewer qualifications and training without overstating expertise.",
            "Assign a separate adjudicator and record per-document accept/modify/reject "
            "decisions, timestamps, and rationales.",
            "Re-evaluate Gold eligibility only after adjudication and full contract validation.",
        ],
        "documents": [
            {
                "document_id": source.document_id,
                "source_sha256": source.source_sha256,
                "submission_a_sample_id": first_records[source.document_id].sample_id,
                "submission_b_sample_id": second_records[source.document_id].sample_id,
                "adjudication_status": "PENDING",
                "eligible_gold": False,
            }
            for source in context.source_documents
        ],
    }


def _write_exclusive(path: Path, payload: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(payload)
        destination.flush()
        os.fsync(destination.fileno())


def _manifest_for_files(files: dict[str, bytes]) -> dict[str, Any]:
    return {
        "manifest_version": R605_HANDOFF_MANIFEST_VERSION,
        "root_mode": "relative_paths_only",
        "payload_count": len(files),
        "entries": [
            {
                "relative_path": relative_path,
                "size_bytes": len(payload),
                "sha256": _sha256(payload),
            }
            for relative_path, payload in sorted(files.items())
        ],
    }


def prepare_adjudication_handoff(
    submission_a_bytes: bytes,
    submission_b_bytes: bytes,
    *,
    output_root: Path = R605_DEFAULT_HANDOFF_ROOT,
    repository_root: Path,
    context: R605ArtifactContext | None = None,
) -> R605HandoffResult:
    """Create a separate, read-only-to-this-tool handoff after both inputs pass."""

    context = context or load_r605_artifact_context(repository_root=repository_root)
    report_a = validate_submission_bytes(submission_a_bytes, context)
    report_b = validate_submission_bytes(submission_b_bytes, context)
    reports = (report_a, report_b)
    if not all(report.valid for report in reports):
        raise R605IntakeRejected(reports)
    submission_a = R605InitialSubmission.model_validate(
        _json_bytes(submission_a_bytes, filename="submission_a")
    )
    submission_b = R605InitialSubmission.model_validate(
        _json_bytes(submission_b_bytes, filename="submission_b")
    )
    submissions = (submission_a, submission_b)
    if submission_a.annotator_id == submission_b.annotator_id:
        raise R605IntakeRejected(
            (
                report_a.model_copy(
                    update={
                        "valid": False,
                        "errors": [
                            *report_a.errors,
                            IntakeDiagnostic(
                                code="ANNOTATOR_IDS_MUST_BE_DISTINCT",
                                message=(
                                    "the handoff requires two distinct pseudonymous IDs, "
                                    "but this does not establish independence."
                                ),
                                location="annotator_id",
                            ),
                        ],
                    }
                ),
                report_b,
            )
        )
    if submission_a.submission_id == submission_b.submission_id:
        raise R605IntakeRejected(
            (
                report_a.model_copy(
                    update={
                        "valid": False,
                        "errors": [
                            *report_a.errors,
                            IntakeDiagnostic(
                                code="DUPLICATE_SUBMISSION_ID",
                                message="the two initial submissions must have separate IDs.",
                                location="submission_id",
                            ),
                        ],
                    }
                ),
                report_b,
            )
        )

    _ensure_safe_handoff_root(
        output_root,
        repository_root=repository_root,
        artifact_root=context.artifact_root,
    )
    metadata = _adjudication_metadata(context, reports, submissions)
    files = {
        "source/source_documents.jsonl": context.source_documents_bytes,
        "submissions/annotator_01.json": submission_a_bytes,
        "submissions/annotator_02.json": submission_b_bytes,
        "adjudication/adjudication_metadata.json": _canonical_json_bytes(metadata),
    }
    staging_root: Path | None = None
    try:
        staging_root = Path(
            tempfile.mkdtemp(
                prefix=f".{output_root.name}.staging-",
                dir=output_root.parent,
            )
        )
        for relative_path, payload in sorted(files.items()):
            destination = staging_root / PurePosixPath(relative_path)
            destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            _write_exclusive(destination, payload)
        manifest_bytes = _canonical_json_bytes(_manifest_for_files(files))
        _write_exclusive(staging_root / "handoff_manifest.json", manifest_bytes)
        verification = verify_adjudication_handoff(
            staging_root,
            repository_root=repository_root,
            context=context,
        )
        _rename_directory_without_replacement(staging_root, output_root)
    except BaseException as exc:
        if staging_root is not None and staging_root.exists():
            try:
                shutil.rmtree(staging_root)
            except OSError as cleanup_error:
                exc.add_note(f"could not remove this run's staging directory: {cleanup_error}")
        raise
    return R605HandoffResult(
        **verification.model_dump(exclude={"handoff_root"}),
        handoff_root=str(output_root),
        submission_ids=(submission_a.submission_id, submission_b.submission_id),
        annotator_ids=(submission_a.annotator_id, submission_b.annotator_id),
    )


def verify_adjudication_handoff(
    handoff_root: Path,
    *,
    repository_root: Path,
    context: R605ArtifactContext | None = None,
) -> R605HandoffVerification:
    """Verify handoff file set, hashes, source binding, and pending lifecycle."""

    context = context or load_r605_artifact_context(repository_root=repository_root)
    _ensure_safe_handoff_location(
        handoff_root,
        repository_root=repository_root,
        artifact_root=context.artifact_root,
    )
    if not handoff_root.is_absolute() or not handoff_root.is_dir() or handoff_root.is_symlink():
        raise R605IntakeError(f"handoff root is missing or unsafe: {handoff_root}")
    for component in reversed((handoff_root, *handoff_root.parents)):
        if component.is_symlink():
            raise R605IntakeError(f"refusing symlink in handoff package: {component}")
    resolved_root = handoff_root.resolve()
    resolved_repository = repository_root.resolve()
    if resolved_root == resolved_repository or resolved_repository in resolved_root.parents:
        raise R605IntakeError("handoff package resolves inside the repository")
    for path in handoff_root.rglob("*"):
        if path.is_symlink():
            raise R605IntakeError(f"refusing symlink in handoff package: {path}")

    manifest_path = handoff_root / "handoff_manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise R605IntakeError("handoff manifest is missing or unsafe")
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = _json_bytes(manifest_bytes, filename=manifest_path.name)
    except OSError as exc:
        raise R605IntakeError(f"handoff manifest is unreadable: {exc}") from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("manifest_version") != R605_HANDOFF_MANIFEST_VERSION
        or manifest.get("root_mode") != "relative_paths_only"
        or manifest.get("payload_count") != len(_HANDOFF_PAYLOAD_PATHS)
        or not isinstance(manifest.get("entries"), list)
    ):
        raise R605IntakeError("handoff manifest has an unsupported structure")
    entries: dict[str, dict[str, Any]] = {}
    for entry in manifest["entries"]:
        if not isinstance(entry, dict):
            raise R605IntakeError("handoff manifest entries must be objects")
        relative = entry.get("relative_path")
        if not isinstance(relative, str) or not relative or "\\" in relative or "\x00" in relative:
            raise R605IntakeError("handoff manifest contains an invalid relative path")
        safe_path = PurePosixPath(relative)
        if safe_path.is_absolute() or ".." in safe_path.parts or relative in entries:
            raise R605IntakeError(f"unsafe or duplicate handoff path: {relative}")
        entries[relative] = entry
        target = handoff_root / safe_path
        if target.is_symlink() or not target.is_file():
            raise R605IntakeError(f"handoff payload is missing or unsafe: {relative}")
        payload = target.read_bytes()
        if len(payload) != entry.get("size_bytes") or _sha256(payload) != entry.get("sha256"):
            raise R605IntakeError(f"handoff payload checksum mismatch: {relative}")
    if set(entries) != _HANDOFF_PAYLOAD_PATHS:
        raise R605IntakeError("handoff file set differs from the required file set")
    package_paths: set[str] = set()
    for path in handoff_root.rglob("*"):
        if path.is_symlink():
            raise R605IntakeError(f"refusing symlink in handoff package: {path}")
        package_paths.add(path.relative_to(handoff_root).as_posix())
    if package_paths != _HANDOFF_PAYLOAD_PATHS | {
        "adjudication",
        "handoff_manifest.json",
        "source",
        "submissions",
    }:
        raise R605IntakeError("handoff package contains missing or unexpected files")

    source_bytes = (handoff_root / "source/source_documents.jsonl").read_bytes()
    if source_bytes != context.source_documents_bytes:
        raise R605IntakeError("handoff source copy differs from immutable artifact v4")
    raw_a = (handoff_root / "submissions/annotator_01.json").read_bytes()
    raw_b = (handoff_root / "submissions/annotator_02.json").read_bytes()
    reports = (
        validate_submission_bytes(raw_a, context),
        validate_submission_bytes(raw_b, context),
    )
    if not all(report.valid for report in reports):
        raise R605IntakeError("a packaged submission no longer passes intake validation")
    submissions = (
        R605InitialSubmission.model_validate(_json_bytes(raw_a, filename="submission_a")),
        R605InitialSubmission.model_validate(_json_bytes(raw_b, filename="submission_b")),
    )
    if (
        submissions[0].annotator_id == submissions[1].annotator_id
        or submissions[0].submission_id == submissions[1].submission_id
    ):
        raise R605IntakeError("handoff submissions do not have distinct submission identities")

    metadata = _json_bytes(
        (handoff_root / "adjudication/adjudication_metadata.json").read_bytes(),
        filename="adjudication_metadata.json",
    )
    expected_metadata = _adjudication_metadata(context, reports, submissions)
    if metadata != expected_metadata:
        raise R605IntakeError("adjudication metadata does not match the validated submissions")
    return R605HandoffVerification(
        valid=True,
        handoff_root=str(handoff_root),
        handoff_manifest_sha256=_sha256(manifest_bytes),
        source_document_count=len(context.source_documents),
        dual_submission_coverage=metadata["dual_submission_coverage"],
        human_reviewed=0,
        adjudicated=metadata["adjudicated"],
        eligible_gold=metadata["eligible_gold"],
        independence_status=metadata["independence_status"],
    )


def empty_intake_status() -> dict[str, Any]:
    """Return real zero counts for a workspace with no accepted submission package."""

    return {
        "handoff_package_present": False,
        "submission_count": 0,
        "initial_annotation_record_count": 0,
        "dual_submission_coverage": 0,
        "human_reviewed": 0,
        "adjudicated": 0,
        "eligible_gold": 0,
        "independence_status": "NOT_ESTABLISHED",
    }


def read_intake_status(
    handoff_root: Path = R605_DEFAULT_HANDOFF_ROOT,
    *,
    repository_root: Path,
    context: R605ArtifactContext | None = None,
) -> dict[str, Any]:
    """Return counts from one valid handoff, or explicit zero counts if absent."""

    if handoff_root.is_symlink():
        raise R605IntakeError(f"handoff root is unsafe: {handoff_root}")
    if not handoff_root.exists():
        return empty_intake_status()
    verification = verify_adjudication_handoff(
        handoff_root,
        repository_root=repository_root,
        context=context,
    )
    return {
        "handoff_package_present": True,
        "submission_count": 2,
        "initial_annotation_record_count": 2 * verification.source_document_count,
        "dual_submission_coverage": verification.dual_submission_coverage,
        "human_reviewed": verification.human_reviewed,
        "adjudicated": verification.adjudicated,
        "eligible_gold": verification.eligible_gold,
        "independence_status": verification.independence_status,
        "handoff_manifest_sha256": verification.handoff_manifest_sha256,
    }


__all__ = [
    "R605_DEFAULT_HANDOFF_ROOT",
    "R605ArtifactContext",
    "R605HandoffResult",
    "R605HandoffVerification",
    "R605InitialSubmission",
    "R605IntakeError",
    "R605IntakeRejected",
    "SubmissionValidationReport",
    "empty_intake_status",
    "load_r605_artifact_context",
    "prepare_adjudication_handoff",
    "read_intake_status",
    "validate_submission_bytes",
    "verify_adjudication_handoff",
]
