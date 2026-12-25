"""R6-05B source package and single-annotator AI-assisted intake.

This module versions the annotation workflow without changing the historical
R6-05 v1-v4 artifact verifier or the R5 Gold/scoring contracts. It never calls
an AI provider, writes Gold, adjudicates, or runs evaluation.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from medtext2kg.datasets import r6_05_pilot
from medtext2kg.evaluation.gold_contract import (
    GOLD_CONTRACT_V2_ID,
    GOLD_CONTRACT_V2_VERSION,
    AnnotationProvenance,
    GoldRecordV2,
)
from medtext2kg.evaluation.gold_validator import GoldDatasetValidator
from medtext2kg.ontology.r3_schema import DEFAULT_R3_ONTOLOGY_PATH, load_r3_ontology

R605_SINGLE_ARTIFACT_VERSION = "v5"
R605_SINGLE_DATASET_ID = "r6_05_single_annotator_ai_assisted_v5"
R605_SINGLE_PROTOCOL_ID = "r6_05_single_annotator_ai_assisted_protocol_v4"
R605_SINGLE_PROTOCOL_VERSION = "4.0.0"
R605_SINGLE_GUIDELINE_ID = "r6_05_single_annotator_ai_assisted_guideline_v3"
R605_SINGLE_GUIDELINE_VERSION = "v3"
R605_SINGLE_SUBMISSION_FORMAT_ID = "r6_05_single_annotator_submission"
R605_SINGLE_SUBMISSION_FORMAT_VERSION = "1.0.0"
R605_SINGLE_MANIFEST_VERSION = "r6_05_single_annotator_ai_assisted_package_manifest_v5"
R605_V5_HISTORICAL_GUIDELINE_SHA256 = (
    "3bc56fa0af4453923fcd789ad1b8d033480176e3e4d4d70970db71917cfb243c"
)
R605_V5_OUTPUT_ROOT = r6_05_pilot.R605_V4_OUTPUT_ROOT.with_name(
    "r6-05-pilot-annotation-preparation-v5"
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
R605_PROTOCOL_V4_PATH = (
    _REPOSITORY_ROOT
    / "configs"
    / "evaluation"
    / "r6_05_single_annotator_ai_assisted_protocol_v4.yaml"
)
R605_GUIDELINE_V3_PATH = (
    _REPOSITORY_ROOT
    / "configs"
    / "benchmarks"
    / "r6_05_single_annotator_ai_assisted_guideline_v3.md"
)
R605_AI_PROMPT_TEMPLATE_V1_PATH = (
    _REPOSITORY_ROOT / "configs" / "benchmarks" / "r6_05_ai_assistance_prompt_template_v1.md"
)

_BLANK_FORM = {
    "record": {
        "sample_id": None,
        "entities": [],
        "relations": [],
        "evidence": [],
        "concept_mapping_default": {
            "status": "not_assessed",
            "concept_id": None,
            "ontology_id": None,
            "ontology_version": None,
            "provenance": None,
        },
    },
    "human_signoff": {
        "signed": False,
        "annotator_id": None,
        "signed_at": None,
        "source_sha256": None,
        "entity_annotation_ids": [],
        "relation_annotation_ids": [],
        "evidence_ids": [],
    },
    "ai_assistance": {
        "used": False,
        "tool": None,
        "model": None,
        "version": None,
        "prompt_template_sha256": None,
        "response_sha256": None,
        "proposals": [],
    },
}


class R605SingleAnnotatorError(ValueError):
    """Artifact binding, policy, or output-safety failure for R6-05B."""


class R605SourceIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    document_id: str = Field(min_length=1)
    source_text: str
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class R605SingleArtifactContext(BaseModel):
    """Immutable identities loaded from a verified v5 package."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    artifact_root: Path
    artifact_version: Literal["v5"]
    dataset_id: str
    artifact_manifest_sha256: str
    protocol_id: str
    protocol_sha256: str
    guideline_id: str
    guideline_version: str
    guideline_sha256: str
    ai_prompt_template_sha256: str
    gold_contract_id: str
    gold_contract_version: str
    gold_contract_sha256: str
    ontology_id: str
    ontology_version: str
    ontology_sha256: str
    source_documents_bytes: bytes
    source_documents: tuple[R605SourceIdentity, ...]


class R605AIProposalDecision(BaseModel):
    """One human decision attached to one AI proposal checksum."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    proposal_id: str = Field(min_length=1)
    annotation_kind: Literal["entity", "relation", "evidence"]
    proposal_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    decision: Literal["accept", "edit", "reject"]
    final_annotation_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def require_final_reference_for_non_rejected_proposals(self) -> R605AIProposalDecision:
        if self.decision == "reject" and self.final_annotation_id is not None:
            raise ValueError("rejected AI proposals cannot reference a final annotation")
        if self.decision in {"accept", "edit"} and self.final_annotation_id is None:
            raise ValueError("accepted or edited AI proposals must reference a final annotation")
        return self


class R605AIAssistanceProvenance(BaseModel):
    """R6-specific AI provenance kept outside the unchanged Gold contract."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    used: bool
    tool: str | None = None
    model: str | None = None
    version: str | None = None
    generated_at: datetime | None = None
    prompt_template_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    response_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    proposals: list[R605AIProposalDecision] = Field(default_factory=list)

    @field_validator("generated_at", mode="before")
    @classmethod
    def parse_generated_at(cls, value: object) -> object:
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                return value
        return value

    @model_validator(mode="after")
    def validate_ai_provenance_state(self) -> R605AIAssistanceProvenance:
        if self.used:
            if any(not value for value in (self.tool, self.model, self.version)):
                raise ValueError("AI tool, model, and version must be recorded or set to 'unknown'")
            if self.generated_at is None:
                raise ValueError("AI-generated proposals require generated_at")
            if self.prompt_template_sha256 is None or self.response_sha256 is None:
                raise ValueError("AI assistance requires prompt-template and response checksums")
        elif (
            any(
                value is not None
                for value in (
                    self.tool,
                    self.model,
                    self.version,
                    self.generated_at,
                    self.prompt_template_sha256,
                    self.response_sha256,
                )
            )
            or self.proposals
        ):
            raise ValueError("unused AI assistance must not contain AI provenance or proposals")
        proposal_ids = [proposal.proposal_id for proposal in self.proposals]
        if len(set(proposal_ids)) != len(proposal_ids):
            raise ValueError("AI proposal IDs must be unique within a document")
        return self


class R605HumanSignoff(BaseModel):
    """One human sign-off over the source and all final document annotations."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    signed: Literal[True]
    annotator_id: str = Field(min_length=1)
    signed_at: datetime
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    entity_annotation_ids: list[str] = Field(default_factory=list)
    relation_annotation_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)

    @field_validator("signed_at", mode="before")
    @classmethod
    def parse_signed_at(cls, value: object) -> object:
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                return value
        return value


class R605SingleDocumentSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    record: GoldRecordV2
    human_signoff: R605HumanSignoff
    ai_assistance: R605AIAssistanceProvenance


class R605SingleAnnotatorSubmission(BaseModel):
    """Strict v1 transport envelope for one human's complete R6-05B submission."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    format_id: Literal["r6_05_single_annotator_submission"]
    format_version: Literal["1.0.0"]
    submission_id: str = Field(min_length=1)
    annotator_id: str = Field(min_length=1)
    artifact_version: Literal["v5"]
    dataset_id: str = Field(min_length=1)
    artifact_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    protocol_id: str = Field(min_length=1)
    protocol_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    guideline_id: str = Field(min_length=1)
    guideline_version: str = Field(min_length=1)
    guideline_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    ai_prompt_template_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    gold_contract_id: Literal[GOLD_CONTRACT_V2_ID]
    gold_contract_version: Literal[GOLD_CONTRACT_V2_VERSION]
    ontology_id: str = Field(min_length=1)
    ontology_version: str = Field(min_length=1)
    ontology_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    records: list[R605SingleDocumentSubmission] = Field(min_length=1)


class R605SingleAnnotatorValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    valid: bool
    artifact_version: str
    submission_sha256: str
    artifact_manifest_sha256: str
    protocol_sha256: str
    guideline_sha256: str
    ai_prompt_template_sha256: str
    gold_contract_id: str
    gold_contract_version: str
    submission_id: str | None = None
    annotator_id: str | None = None
    record_count: int
    signed_document_count: int
    ai_assisted_document_count: int
    recorded_ai_proposal_count: int
    missing_document_ids: list[str] = Field(default_factory=list)
    duplicate_document_ids: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _jsonl_bytes(records: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> bytes:
    return b"".join(_canonical_json_bytes(record) for record in records)


def _strict_json_bytes(payload: bytes, *, filename: str) -> Any:
    try:
        return json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_unique_json_object,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"invalid JSON number {value}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise R605SingleAnnotatorError(f"{filename} is not valid strict UTF-8 JSON: {exc}") from exc


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def _read_jsonl(payload: bytes, *, filename: str) -> tuple[dict[str, Any], ...]:
    try:
        lines = payload.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise R605SingleAnnotatorError(f"{filename} is not UTF-8") from exc
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        try:
            item = json.loads(line, object_pairs_hook=_unique_json_object)
        except (json.JSONDecodeError, ValueError) as exc:
            raise R605SingleAnnotatorError(
                f"invalid JSON in {filename} line {line_number}: {exc}"
            ) from exc
        if not isinstance(item, dict):
            raise R605SingleAnnotatorError(f"{filename} line {line_number} must be an object")
        records.append(item)
    return tuple(records)


def _expected_review_state() -> dict[str, Any]:
    return {
        "workflow_id": "r6_05_single_annotator_ai_assisted",
        "protocol_id": R605_SINGLE_PROTOCOL_ID,
        "guideline_id": R605_SINGLE_GUIDELINE_ID,
        "annotator_assignment": "PENDING_OWNER_ASSIGNMENT",
        "human_reviewed": 0,
        "human_signoffs": 0,
        "ai_assisted_documents": 0,
        "recorded_ai_proposals": 0,
        "adjudicated": 0,
        "eligible_gold": 0,
        "independence_status": "NOT_ESTABLISHED_SINGLE_ANNOTATOR",
        "inter_annotator_agreement": "NOT_ESTIMABLE",
        "expert_validation": "NOT_ESTABLISHED",
        "model_runtime_for_artifact_preparation": "NOT_EXECUTED",
        "r7_final_test": "SEALED_NOT_ACCESSED",
    }


def _validate_protocol_bytes(protocol_bytes: bytes) -> dict[str, Any]:
    try:
        protocol = yaml.safe_load(protocol_bytes)
    except yaml.YAMLError as exc:
        raise R605SingleAnnotatorError(f"R6-05B protocol YAML is malformed: {exc}") from exc
    if not isinstance(protocol, dict):
        raise R605SingleAnnotatorError("R6-05B protocol must be a YAML object")
    workflow = protocol.get("annotation_workflow")
    mapping = protocol.get("annotation", {}).get("concept_mapping")
    gold = protocol.get("gold_contract")
    if (
        protocol.get("protocol_id") != R605_SINGLE_PROTOCOL_ID
        or protocol.get("protocol_version") != R605_SINGLE_PROTOCOL_VERSION
        or protocol.get("status") != "APPROVED_FOR_PREPARATION_BLOCKED_FOR_ANNOTATION_AND_EXECUTION"
        or protocol.get("ontology", {}).get("id") != r6_05_pilot.R605_ONTOLOGY_ID
        or protocol.get("ontology", {}).get("version") != r6_05_pilot.R605_ONTOLOGY_VERSION
        or protocol.get("ontology", {}).get("entity_types")
        != ["Patient", "Disease", "Drug", "Symptom", "Test"]
        or protocol.get("ontology", {}).get("relation_types")
        != [
            "HAS_DISEASE",
            "HAS_SYMPTOM",
            "TAKES",
            "TREATS",
            "UNDERWENT_TEST",
            "INDICATES",
        ]
        or protocol.get("scope", {}).get("population") != "fresh_synthetic_only"
        or protocol.get("scope", {}).get("planned_source_units") != r6_05_pilot.R605_SOURCE_COUNT
        or protocol.get("scope", {}).get("claims") != "descriptive_only"
        or not isinstance(workflow, dict)
        or workflow.get("human_annotators_per_document") != 1
        or workflow.get("human_decision_owner") is not True
        or workflow.get("ai_role") != "proposal_only"
        or workflow.get("ai_output_auto_acceptance") != "prohibited"
        or workflow.get("ai_is_second_annotator") is not False
        or workflow.get("ai_is_adjudicator") is not False
        or workflow.get("ai_is_human_reviewer") is not False
        or workflow.get("eligible_gold") is not False
        or not isinstance(mapping, dict)
        or mapping.get("initial_status") != "not_assessed"
        or not isinstance(gold, dict)
        or gold.get("id") != GOLD_CONTRACT_V2_ID
        or gold.get("version") != GOLD_CONTRACT_V2_VERSION
        or gold.get("concept_mapping_status") != "not_assessed"
        or gold.get("concept_mapping_accuracy_claim") is not False
        or protocol.get("execution", {}).get("r7_access") != "prohibited"
    ):
        raise R605SingleAnnotatorError("R6-05B protocol does not match the approved workflow")
    return protocol


def _validate_guideline_bytes(guideline_bytes: bytes) -> None:
    try:
        guideline = guideline_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise R605SingleAnnotatorError("R6-05B guideline must be UTF-8") from exc
    required_phrases = (
        "Single-Annotator AI-Assisted Guideline v3",
        R605_SINGLE_PROTOCOL_ID,
        "One human annotator",
        "AI is not a second annotator, adjudicator, or human reviewer.",
        "Teacher or Student predictions",
        "retrieved context",
        "condition labels",
        "not_assessed",
        "R7 remains sealed.",
    )
    if any(phrase not in guideline for phrase in required_phrases):
        raise R605SingleAnnotatorError("R6-05B guideline is missing a required workflow limit")


def _artifact_entries(files: dict[str, bytes]) -> list[dict[str, Any]]:
    return [
        {
            "relative_path": relative_path,
            "size_bytes": len(payload),
            "sha256": _sha256(payload),
            "required": True,
            "producer": "r6_05_single_annotator_preparation_v5",
        }
        for relative_path, payload in sorted(files.items())
    ]


def _reject_symlinks(root: Path) -> None:
    for component in reversed((root, *root.parents)):
        if component.is_symlink():
            raise R605SingleAnnotatorError(f"refusing symlink in artifact path: {component}")


def prepare_r605_single_annotator_artifacts_v5(
    *,
    output_root: Path | None = None,
    parent_artifact_root: Path | None = None,
    repository_root: Path,
) -> dict[str, Any]:
    """Create an immutable v5 package reusing v4 source-document bytes exactly."""

    output_root = output_root or R605_V5_OUTPUT_ROOT
    parent_artifact_root = parent_artifact_root or r6_05_pilot.R605_V4_OUTPUT_ROOT
    r6_05_pilot._assert_safe_output_root(  # noqa: SLF001
        output_root,
        repository_root,
        approved_root=R605_V5_OUTPUT_ROOT,
    )
    parent_verification = r6_05_pilot.verify_r605_artifacts(
        parent_artifact_root,
        repository_root=repository_root,
    )
    if (
        parent_verification.get("valid") is not True
        or parent_verification.get("artifact_version") != "v4"
    ):
        raise R605SingleAnnotatorError("R6-05B v5 preparation requires a verified v4 parent")

    try:
        parent_manifest_bytes = (parent_artifact_root / "artifact_manifest.json").read_bytes()
        source_bytes = (parent_artifact_root / "source_documents.jsonl").read_bytes()
        source_registry_records = r6_05_pilot._read_jsonl(  # noqa: SLF001
            parent_artifact_root / "source_registry.jsonl"
        )
        coverage_bytes = (parent_artifact_root / "schema_coverage_summary.json").read_bytes()
        leakage_bytes = (parent_artifact_root / "leakage_audit.json").read_bytes()
        contract_bytes = r6_05_pilot.R605_GOLD_CONTRACT_V2_PATH.read_bytes()
        ontology_bytes = r6_05_pilot.R605_ONTOLOGY_PATH.read_bytes()
        protocol_bytes = R605_PROTOCOL_V4_PATH.read_bytes()
        guideline_bytes = R605_GUIDELINE_V3_PATH.read_bytes()
        prompt_bytes = R605_AI_PROMPT_TEMPLATE_V1_PATH.read_bytes()
    except OSError as exc:
        raise R605SingleAnnotatorError(f"could not read an approved v5 input: {exc}") from exc

    _validate_protocol_bytes(protocol_bytes)
    _validate_guideline_bytes(guideline_bytes)
    if ontology_bytes != DEFAULT_R3_ONTOLOGY_PATH.read_bytes():
        raise R605SingleAnnotatorError("v5 ontology must be the repository R3 v3.0.0 bytes")
    contract = yaml.safe_load(contract_bytes)
    ontology = load_r3_ontology()
    if (
        not isinstance(contract, dict)
        or contract.get("contract_id") != GOLD_CONTRACT_V2_ID
        or contract.get("contract_version") != GOLD_CONTRACT_V2_VERSION
        or ontology.ontology_id != r6_05_pilot.R605_ONTOLOGY_ID
        or ontology.version != r6_05_pilot.R605_ONTOLOGY_VERSION
    ):
        raise R605SingleAnnotatorError("v5 contract or R3 ontology identity is invalid")

    parent_manifest = _strict_json_bytes(parent_manifest_bytes, filename="v4 artifact manifest")
    if not isinstance(parent_manifest, dict):
        raise R605SingleAnnotatorError("v4 manifest must be a JSON object")
    source_records = _read_jsonl(source_bytes, filename="v4 source_documents.jsonl")
    if len(source_records) != r6_05_pilot.R605_SOURCE_COUNT:
        raise R605SingleAnnotatorError("verified v4 parent must contain 104 source documents")
    source_ids = [record.get("document_id") for record in source_records]
    if len(set(source_ids)) != r6_05_pilot.R605_SOURCE_COUNT:
        raise R605SingleAnnotatorError("v4 source documents contain missing or duplicate IDs")
    sources: list[R605SourceIdentity] = []
    for item in source_records:
        try:
            source = R605SourceIdentity.model_validate(item)
        except ValidationError as exc:
            raise R605SingleAnnotatorError("v4 source record does not match strict schema") from exc
        if _sha256(source.source_text.encode("utf-8")) != source.source_sha256:
            raise R605SingleAnnotatorError(f"v4 source checksum mismatch: {source.document_id}")
        sources.append(source)

    guideline_sha256 = _sha256(guideline_bytes)
    registry = tuple(
        {
            **record,
            "dataset_id": R605_SINGLE_DATASET_ID,
            "protocol_id": R605_SINGLE_PROTOCOL_ID,
            "guideline_id": R605_SINGLE_GUIDELINE_ID,
            "guideline_version": R605_SINGLE_GUIDELINE_VERSION,
            "guideline_sha256": guideline_sha256,
        }
        for record in source_registry_records
    )
    template_counts = Counter(record.get("authoring_template_id") for record in registry)
    family_counts = Counter(record.get("scenario_family_id") for record in registry)
    if (
        len(registry) != 104
        or len(template_counts) != 52
        or set(template_counts.values()) != {2}
        or len(family_counts) != 52
        or set(family_counts.values()) != {2}
    ):
        raise R605SingleAnnotatorError("v5 parent source lineage must retain the v4 52x2 audit")

    packet_records = [
        {
            "document_id": source.document_id,
            "source_sha256": source.source_sha256,
            "source_text": source.source_text,
            "ontology_id": r6_05_pilot.R605_ONTOLOGY_ID,
            "ontology_version": r6_05_pilot.R605_ONTOLOGY_VERSION,
            "guideline_id": R605_SINGLE_GUIDELINE_ID,
            "guideline_version": R605_SINGLE_GUIDELINE_VERSION,
            "protocol_id": R605_SINGLE_PROTOCOL_ID,
            "protocol_version": R605_SINGLE_PROTOCOL_VERSION,
            "blank_annotation_form": _BLANK_FORM,
        }
        for source in sources
    ]
    files: dict[str, bytes] = {
        "source_documents.jsonl": source_bytes,
        "source_registry.jsonl": _jsonl_bytes(list(registry)),
        "schema_coverage_summary.json": coverage_bytes,
        "leakage_audit.json": leakage_bytes,
        "review_state.json": _canonical_json_bytes(_expected_review_state()),
        f"protocol/{R605_PROTOCOL_V4_PATH.name}": protocol_bytes,
        f"gold_contract/{r6_05_pilot.R605_GOLD_CONTRACT_V2_PATH.name}": contract_bytes,
        f"ontology/{r6_05_pilot.R605_ONTOLOGY_PATH.name}": ontology_bytes,
        "annotator_packet/documents.jsonl": _jsonl_bytes(packet_records),
        "annotator_packet/blank_annotation_form.json": _canonical_json_bytes(_BLANK_FORM),
        "annotator_packet/annotation_guideline.md": guideline_bytes,
        f"ai_assistance/{R605_AI_PROMPT_TEMPLATE_V1_PATH.name}": prompt_bytes,
        "submission_schema.json": _canonical_json_bytes(
            R605SingleAnnotatorSubmission.model_json_schema()
        ),
    }
    manifest = {
        "manifest_version": R605_SINGLE_MANIFEST_VERSION,
        "dataset_id": R605_SINGLE_DATASET_ID,
        "artifact_version": R605_SINGLE_ARTIFACT_VERSION,
        "parent_artifact_version": "v4",
        "parent_manifest_sha256": _sha256(parent_manifest_bytes),
        "source_documents_sha256": _sha256(source_bytes),
        "source_document_count": 104,
        "scenario_family_count": 52,
        "authoring_template_count": 52,
        "protocol_id": R605_SINGLE_PROTOCOL_ID,
        "protocol_version": R605_SINGLE_PROTOCOL_VERSION,
        "protocol_file": f"protocol/{R605_PROTOCOL_V4_PATH.name}",
        "protocol_sha256": _sha256(protocol_bytes),
        "guideline_id": R605_SINGLE_GUIDELINE_ID,
        "guideline_version": R605_SINGLE_GUIDELINE_VERSION,
        "guideline_file": "annotator_packet/annotation_guideline.md",
        "guideline_sha256": guideline_sha256,
        "ai_prompt_template_file": f"ai_assistance/{R605_AI_PROMPT_TEMPLATE_V1_PATH.name}",
        "ai_prompt_template_sha256": _sha256(prompt_bytes),
        "gold_contract_id": GOLD_CONTRACT_V2_ID,
        "gold_contract_version": GOLD_CONTRACT_V2_VERSION,
        "gold_contract_file": f"gold_contract/{r6_05_pilot.R605_GOLD_CONTRACT_V2_PATH.name}",
        "gold_contract_sha256": _sha256(contract_bytes),
        "ontology_id": r6_05_pilot.R605_ONTOLOGY_ID,
        "ontology_version": r6_05_pilot.R605_ONTOLOGY_VERSION,
        "ontology_file": f"ontology/{r6_05_pilot.R605_ONTOLOGY_PATH.name}",
        "ontology_sha256": _sha256(ontology_bytes),
        "workflow_id": "r6_05_single_annotator_ai_assisted",
        "root_mode": "relative_paths_only",
        "entries": _artifact_entries(files),
    }
    files["artifact_manifest.json"] = _canonical_json_bytes(manifest)

    staging_root: Path | None = None
    try:
        staging_root = Path(
            tempfile.mkdtemp(prefix=f".{output_root.name}.staging-", dir=output_root.parent)
        )
        for relative_path, payload in sorted(files.items()):
            destination = staging_root / PurePosixPath(relative_path)
            destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            r6_05_pilot._write_exclusive(destination, payload)  # noqa: SLF001
        result = verify_r605_single_annotator_artifacts(
            staging_root,
            parent_artifact_root=parent_artifact_root,
            repository_root=repository_root,
        )
        r6_05_pilot._publish_directory_without_replacement(  # noqa: SLF001
            staging_root, output_root
        )
    except BaseException as exc:
        if staging_root is not None and staging_root.exists():
            try:
                shutil.rmtree(staging_root)
            except OSError as cleanup_error:
                exc.add_note(f"could not remove this run's staging directory: {cleanup_error}")
        raise
    result["artifact_root"] = str(output_root)
    return result


def verify_r605_single_annotator_artifacts(
    artifact_root: Path = R605_V5_OUTPUT_ROOT,
    *,
    parent_artifact_root: Path | None = None,
    repository_root: Path,
) -> dict[str, Any]:
    """Read-only verification of a v5 package and its immutable v4 parent."""

    parent_artifact_root = parent_artifact_root or r6_05_pilot.R605_V4_OUTPUT_ROOT
    if not artifact_root.is_dir():
        raise R605SingleAnnotatorError(f"v5 artifact root is unavailable: {artifact_root}")
    _reject_symlinks(artifact_root)
    manifest_path = artifact_root / "artifact_manifest.json"
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = _strict_json_bytes(manifest_bytes, filename=manifest_path.name)
    except OSError as exc:
        raise R605SingleAnnotatorError(f"could not read v5 manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise R605SingleAnnotatorError("v5 artifact manifest must be a JSON object")

    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise R605SingleAnnotatorError("v5 manifest entries must be a list")
    listed: dict[str, dict[str, Any]] = {}
    for item in entries:
        if not isinstance(item, dict):
            raise R605SingleAnnotatorError("v5 manifest entry must be an object")
        relative_path = item.get("relative_path")
        if not isinstance(relative_path, str) or relative_path in listed:
            raise R605SingleAnnotatorError("v5 manifest has missing or duplicate paths")
        pure_path = PurePosixPath(relative_path)
        if pure_path.is_absolute() or ".." in pure_path.parts or "\\" in relative_path:
            raise R605SingleAnnotatorError("v5 manifest contains an unsafe relative path")
        listed[relative_path] = item
    actual_paths: set[str] = set()
    for path in artifact_root.rglob("*"):
        if path.is_symlink():
            raise R605SingleAnnotatorError(f"v5 artifact contains a symlink: {path}")
        if path.is_file() and path != manifest_path:
            actual_paths.add(path.relative_to(artifact_root).as_posix())
    if actual_paths != set(listed):
        raise R605SingleAnnotatorError("v5 artifact file set differs from manifest entries")
    for relative_path, item in listed.items():
        payload = (artifact_root / PurePosixPath(relative_path)).read_bytes()
        if item.get("size_bytes") != len(payload) or item.get("sha256") != _sha256(payload):
            raise R605SingleAnnotatorError(f"v5 payload checksum mismatch: {relative_path}")
    expected_paths = {
        "source_documents.jsonl",
        "source_registry.jsonl",
        "schema_coverage_summary.json",
        "leakage_audit.json",
        "review_state.json",
        f"protocol/{R605_PROTOCOL_V4_PATH.name}",
        f"gold_contract/{r6_05_pilot.R605_GOLD_CONTRACT_V2_PATH.name}",
        f"ontology/{r6_05_pilot.R605_ONTOLOGY_PATH.name}",
        "annotator_packet/documents.jsonl",
        "annotator_packet/blank_annotation_form.json",
        "annotator_packet/annotation_guideline.md",
        f"ai_assistance/{R605_AI_PROMPT_TEMPLATE_V1_PATH.name}",
        "submission_schema.json",
    }
    if set(listed) != expected_paths:
        raise R605SingleAnnotatorError("v5 artifact file set does not match the approved package")

    if (
        manifest.get("manifest_version") != R605_SINGLE_MANIFEST_VERSION
        or manifest.get("dataset_id") != R605_SINGLE_DATASET_ID
        or manifest.get("artifact_version") != "v5"
        or manifest.get("parent_artifact_version") != "v4"
        or manifest.get("workflow_id") != "r6_05_single_annotator_ai_assisted"
        or manifest.get("root_mode") != "relative_paths_only"
        or manifest.get("source_document_count") != 104
        or manifest.get("scenario_family_count") != 52
        or manifest.get("authoring_template_count") != 52
    ):
        raise R605SingleAnnotatorError("v5 manifest identity or source counts are invalid")

    expected_manifest_files = {
        "protocol_file": f"protocol/{R605_PROTOCOL_V4_PATH.name}",
        "guideline_file": "annotator_packet/annotation_guideline.md",
        "ai_prompt_template_file": f"ai_assistance/{R605_AI_PROMPT_TEMPLATE_V1_PATH.name}",
        "gold_contract_file": f"gold_contract/{r6_05_pilot.R605_GOLD_CONTRACT_V2_PATH.name}",
        "ontology_file": f"ontology/{r6_05_pilot.R605_ONTOLOGY_PATH.name}",
    }
    if any(manifest.get(field) != path for field, path in expected_manifest_files.items()):
        raise R605SingleAnnotatorError("v5 manifest contains unexpected policy file paths")

    parent_result = r6_05_pilot.verify_r605_artifacts(
        parent_artifact_root,
        repository_root=repository_root,
    )
    if parent_result.get("valid") is not True or parent_result.get("artifact_version") != "v4":
        raise R605SingleAnnotatorError("v5 parent is not a valid immutable v4 artifact")
    parent_manifest_bytes = (parent_artifact_root / "artifact_manifest.json").read_bytes()
    source_bytes = (artifact_root / "source_documents.jsonl").read_bytes()
    parent_source_bytes = (parent_artifact_root / "source_documents.jsonl").read_bytes()
    if (
        manifest.get("parent_manifest_sha256") != _sha256(parent_manifest_bytes)
        or manifest.get("parent_manifest_sha256") != parent_result.get("manifest_sha256")
        or source_bytes != parent_source_bytes
        or manifest.get("source_documents_sha256") != _sha256(source_bytes)
        or (artifact_root / "schema_coverage_summary.json").read_bytes()
        != (parent_artifact_root / "schema_coverage_summary.json").read_bytes()
        or (artifact_root / "leakage_audit.json").read_bytes()
        != (parent_artifact_root / "leakage_audit.json").read_bytes()
    ):
        raise R605SingleAnnotatorError("v5 source/audit payloads differ from immutable v4 bytes")

    protocol_bytes = (artifact_root / manifest["protocol_file"]).read_bytes()
    guideline_bytes = (artifact_root / manifest["guideline_file"]).read_bytes()
    prompt_path = artifact_root / manifest["ai_prompt_template_file"]
    prompt_bytes = prompt_path.read_bytes()
    contract_path = artifact_root / manifest["gold_contract_file"]
    contract_bytes = contract_path.read_bytes()
    ontology_path = artifact_root / manifest["ontology_file"]
    ontology_bytes = ontology_path.read_bytes()
    if (
        manifest.get("protocol_id") != R605_SINGLE_PROTOCOL_ID
        or manifest.get("protocol_version") != R605_SINGLE_PROTOCOL_VERSION
        or manifest.get("protocol_sha256") != _sha256(protocol_bytes)
        or protocol_bytes != R605_PROTOCOL_V4_PATH.read_bytes()
        or manifest.get("guideline_id") != R605_SINGLE_GUIDELINE_ID
        or manifest.get("guideline_version") != R605_SINGLE_GUIDELINE_VERSION
        or manifest.get("guideline_sha256") != _sha256(guideline_bytes)
        or (
            guideline_bytes != R605_GUIDELINE_V3_PATH.read_bytes()
            and _sha256(guideline_bytes) != R605_V5_HISTORICAL_GUIDELINE_SHA256
        )
        or manifest.get("ai_prompt_template_sha256") != _sha256(prompt_bytes)
        or prompt_bytes != R605_AI_PROMPT_TEMPLATE_V1_PATH.read_bytes()
        or manifest.get("gold_contract_id") != GOLD_CONTRACT_V2_ID
        or manifest.get("gold_contract_version") != GOLD_CONTRACT_V2_VERSION
        or manifest.get("gold_contract_sha256") != _sha256(contract_bytes)
        or contract_bytes != r6_05_pilot.R605_GOLD_CONTRACT_V2_PATH.read_bytes()
        or manifest.get("ontology_id") != r6_05_pilot.R605_ONTOLOGY_ID
        or manifest.get("ontology_version") != r6_05_pilot.R605_ONTOLOGY_VERSION
        or manifest.get("ontology_sha256") != _sha256(ontology_bytes)
        or ontology_bytes != DEFAULT_R3_ONTOLOGY_PATH.read_bytes()
    ):
        raise R605SingleAnnotatorError(
            "v5 protocol, guideline, prompt, contract, or ontology mismatch"
        )
    _validate_protocol_bytes(protocol_bytes)
    _validate_guideline_bytes(guideline_bytes)

    source_records = _read_jsonl(source_bytes, filename="source_documents.jsonl")
    if len(source_records) != 104:
        raise R605SingleAnnotatorError("v5 source document count must be 104")
    expected_ids: set[str] = set()
    for item in source_records:
        source = R605SourceIdentity.model_validate(item)
        if source.document_id in expected_ids:
            raise R605SingleAnnotatorError("v5 source documents contain duplicate IDs")
        expected_ids.add(source.document_id)
        if _sha256(source.source_text.encode("utf-8")) != source.source_sha256:
            raise R605SingleAnnotatorError(f"v5 source checksum mismatch: {source.document_id}")

    registry = _read_jsonl(
        (artifact_root / "source_registry.jsonl").read_bytes(), filename="source_registry.jsonl"
    )
    registry_ids = [item.get("document_id") for item in registry]
    family_counts = Counter(item.get("scenario_family_id") for item in registry)
    template_counts = Counter(item.get("authoring_template_id") for item in registry)
    family_templates: dict[str, set[str]] = {}
    template_families: dict[str, set[str]] = {}
    source_checksums = {item["document_id"]: item["source_sha256"] for item in source_records}
    for item in registry:
        document_id = item.get("document_id")
        family_id = item.get("scenario_family_id")
        template_id = item.get("authoring_template_id")
        if (
            not isinstance(family_id, str)
            or not family_id
            or not isinstance(template_id, str)
            or not template_id
            or item.get("source_sha256") != source_checksums.get(document_id)
            or item.get("dataset_id") != R605_SINGLE_DATASET_ID
            or item.get("protocol_id") != R605_SINGLE_PROTOCOL_ID
            or item.get("guideline_id") != R605_SINGLE_GUIDELINE_ID
            or item.get("guideline_version") != R605_SINGLE_GUIDELINE_VERSION
            or item.get("guideline_sha256") != manifest.get("guideline_sha256")
        ):
            raise R605SingleAnnotatorError("v5 source registry has invalid lineage/source binding")
        family_templates.setdefault(family_id, set()).add(template_id)
        template_families.setdefault(template_id, set()).add(family_id)
    if (
        len(registry) != 104
        or set(registry_ids) != expected_ids
        or len(set(registry_ids)) != 104
        or len(family_counts) != 52
        or set(family_counts.values()) != {2}
        or len(template_counts) != 52
        or set(template_counts.values()) != {2}
        or any(len(items) != 1 for items in family_templates.values())
        or any(len(items) != 1 for items in template_families.values())
    ):
        raise R605SingleAnnotatorError("v5 internal source family/template lineage is invalid")

    packet_bytes = (artifact_root / "annotator_packet/documents.jsonl").read_bytes()
    packets = _read_jsonl(packet_bytes, filename="annotator_packet/documents.jsonl")
    by_id = {record["document_id"]: record for record in source_records}
    packet_ids: set[str] = set()
    packet_fields = {
        "document_id",
        "source_sha256",
        "source_text",
        "ontology_id",
        "ontology_version",
        "guideline_id",
        "guideline_version",
        "protocol_id",
        "protocol_version",
        "blank_annotation_form",
    }
    for packet in packets:
        r6_05_pilot._reject_forbidden_packet_keys(  # noqa: SLF001
            packet, location="annotator_packet"
        )
        document_id = packet.get("document_id")
        source = by_id.get(document_id)
        if (
            set(packet) != packet_fields
            or source is None
            or document_id in packet_ids
            or packet.get("source_text") != source.get("source_text")
            or packet.get("source_sha256") != source.get("source_sha256")
            or packet.get("ontology_id") != r6_05_pilot.R605_ONTOLOGY_ID
            or packet.get("ontology_version") != r6_05_pilot.R605_ONTOLOGY_VERSION
            or packet.get("guideline_id") != R605_SINGLE_GUIDELINE_ID
            or packet.get("guideline_version") != R605_SINGLE_GUIDELINE_VERSION
            or packet.get("protocol_id") != R605_SINGLE_PROTOCOL_ID
            or packet.get("protocol_version") != R605_SINGLE_PROTOCOL_VERSION
            or packet.get("blank_annotation_form") != _BLANK_FORM
        ):
            raise R605SingleAnnotatorError("v5 annotator packet identity or blankness is invalid")
        packet_ids.add(document_id)
    if len(packets) != 104 or packet_ids != expected_ids:
        raise R605SingleAnnotatorError("v5 packet must contain each source document once")
    if (
        _strict_json_bytes(
            (artifact_root / "annotator_packet/blank_annotation_form.json").read_bytes(),
            filename="blank_annotation_form.json",
        )
        != _BLANK_FORM
    ):
        raise R605SingleAnnotatorError("v5 top-level annotation form is not blank")

    review_state = _strict_json_bytes(
        (artifact_root / "review_state.json").read_bytes(), filename="review_state.json"
    )
    if review_state != _expected_review_state():
        raise R605SingleAnnotatorError(
            "v5 review state must remain pending with all counts at zero"
        )

    return {
        "valid": True,
        "artifact_root": str(artifact_root),
        "artifact_version": "v5",
        "dataset_id": R605_SINGLE_DATASET_ID,
        "source_document_count": len(source_records),
        "scenario_family_count": 52,
        "authoring_template_count": 52,
        "protocol_id": R605_SINGLE_PROTOCOL_ID,
        "protocol_sha256": _sha256(protocol_bytes),
        "guideline_id": R605_SINGLE_GUIDELINE_ID,
        "guideline_version": R605_SINGLE_GUIDELINE_VERSION,
        "guideline_sha256": _sha256(guideline_bytes),
        "ai_prompt_template_sha256": _sha256(prompt_bytes),
        "gold_contract_id": GOLD_CONTRACT_V2_ID,
        "gold_contract_version": GOLD_CONTRACT_V2_VERSION,
        "gold_contract_sha256": _sha256(contract_bytes),
        "ontology_sha256": _sha256(ontology_bytes),
        "parent_manifest_sha256": _sha256(parent_manifest_bytes),
        "source_documents_sha256": _sha256(source_bytes),
        "manifest_entry_count": len(entries),
        "manifest_sha256": _sha256(manifest_bytes),
        "human_reviewed": 0,
        "human_signoffs": 0,
        "ai_assisted_documents": 0,
        "recorded_ai_proposals": 0,
        "adjudicated": 0,
        "eligible_gold": 0,
        "r7_final_test": "SEALED_NOT_ACCESSED",
    }


def load_r605_single_artifact_context(
    artifact_root: Path = R605_V5_OUTPUT_ROOT,
    *,
    parent_artifact_root: Path | None = None,
    repository_root: Path,
) -> R605SingleArtifactContext:
    verification = verify_r605_single_annotator_artifacts(
        artifact_root,
        parent_artifact_root=parent_artifact_root,
        repository_root=repository_root,
    )
    manifest_bytes = (artifact_root / "artifact_manifest.json").read_bytes()
    manifest = _strict_json_bytes(manifest_bytes, filename="artifact_manifest.json")
    source_bytes = (artifact_root / "source_documents.jsonl").read_bytes()
    source_records = _read_jsonl(source_bytes, filename="source_documents.jsonl")
    sources = tuple(R605SourceIdentity.model_validate(item) for item in source_records)
    if verification.get("valid") is not True or verification.get("artifact_version") != "v5":
        raise R605SingleAnnotatorError("single-annotator intake requires a verified v5 artifact")
    return R605SingleArtifactContext(
        artifact_root=artifact_root,
        artifact_version="v5",
        dataset_id=manifest["dataset_id"],
        artifact_manifest_sha256=_sha256(manifest_bytes),
        protocol_id=manifest["protocol_id"],
        protocol_sha256=manifest["protocol_sha256"],
        guideline_id=manifest["guideline_id"],
        guideline_version=manifest["guideline_version"],
        guideline_sha256=manifest["guideline_sha256"],
        ai_prompt_template_sha256=manifest["ai_prompt_template_sha256"],
        gold_contract_id=manifest["gold_contract_id"],
        gold_contract_version=manifest["gold_contract_version"],
        gold_contract_sha256=manifest["gold_contract_sha256"],
        ontology_id=manifest["ontology_id"],
        ontology_version=manifest["ontology_version"],
        ontology_sha256=manifest["ontology_sha256"],
        source_documents_bytes=source_bytes,
        source_documents=sources,
    )


def _provenance_errors(
    provenance: AnnotationProvenance | None,
    *,
    annotator_id: str,
    annotation_id: str,
    location: str,
) -> list[str]:
    if provenance is None:
        return [f"{location}: human annotation provenance is required"]
    errors: list[str] = []
    if (
        provenance.source_type != "human"
        or provenance.independence != "unknown"
        or provenance.annotator_id != annotator_id
        or provenance.guideline_version != R605_SINGLE_GUIDELINE_VERSION
        or provenance.review_status != "unreviewed"
        or provenance.reviewer_id is not None
        or provenance.adjudication_decision is not None
        or provenance.adjudicated_at is not None
        or provenance.annotated_at is None
    ):
        errors.append(
            f"{location}: provenance must identify this human annotator and remain non-adjudicated"
        )
    if not provenance.annotation_id:
        errors.append(f"{location}: provenance annotation_id is required")
    return errors


def validate_single_annotator_submission_bytes(
    raw_bytes: bytes,
    context: R605SingleArtifactContext,
) -> R605SingleAnnotatorValidationReport:
    """Validate one complete single-human submission without persisting it."""

    raw_sha256 = _sha256(raw_bytes)
    errors: list[str] = []
    try:
        payload = _strict_json_bytes(raw_bytes, filename="single-annotator submission")
        submission = R605SingleAnnotatorSubmission.model_validate(payload)
    except (R605SingleAnnotatorError, ValidationError) as exc:
        if isinstance(exc, ValidationError):
            errors.extend(
                "schema:"
                f"{'.'.join(str(part) for part in item.get('loc', ())) or '$'}:"
                f"{item.get('type', 'invalid')}"
                for item in exc.errors()
            )
        else:
            errors.append(f"json:{exc}")
        return R605SingleAnnotatorValidationReport(
            valid=False,
            artifact_version=context.artifact_version,
            submission_sha256=raw_sha256,
            artifact_manifest_sha256=context.artifact_manifest_sha256,
            protocol_sha256=context.protocol_sha256,
            guideline_sha256=context.guideline_sha256,
            ai_prompt_template_sha256=context.ai_prompt_template_sha256,
            gold_contract_id=context.gold_contract_id,
            gold_contract_version=context.gold_contract_version,
            record_count=0,
            signed_document_count=0,
            ai_assisted_document_count=0,
            recorded_ai_proposal_count=0,
            errors=errors,
        )

    bindings = {
        "artifact_version": (submission.artifact_version, context.artifact_version),
        "dataset_id": (submission.dataset_id, context.dataset_id),
        "artifact_manifest_sha256": (
            submission.artifact_manifest_sha256,
            context.artifact_manifest_sha256,
        ),
        "protocol_id": (submission.protocol_id, context.protocol_id),
        "protocol_sha256": (submission.protocol_sha256, context.protocol_sha256),
        "guideline_id": (submission.guideline_id, context.guideline_id),
        "guideline_version": (submission.guideline_version, context.guideline_version),
        "guideline_sha256": (submission.guideline_sha256, context.guideline_sha256),
        "ai_prompt_template_sha256": (
            submission.ai_prompt_template_sha256,
            context.ai_prompt_template_sha256,
        ),
        "gold_contract_id": (submission.gold_contract_id, context.gold_contract_id),
        "gold_contract_version": (
            submission.gold_contract_version,
            context.gold_contract_version,
        ),
        "ontology_id": (submission.ontology_id, context.ontology_id),
        "ontology_version": (submission.ontology_version, context.ontology_version),
        "ontology_sha256": (submission.ontology_sha256, context.ontology_sha256),
    }
    for field, (actual, expected) in bindings.items():
        if actual != expected:
            errors.append(f"{field}: does not match verified v5 artifact")

    source_by_id = {source.document_id: source for source in context.source_documents}
    document_ids = [item.record.source_document_id for item in submission.records]
    counts = Counter(document_ids)
    duplicates = sorted(document_id for document_id, count in counts.items() if count > 1)
    unknown = sorted(set(document_ids) - set(source_by_id))
    missing = sorted(set(source_by_id) - set(document_ids))
    if duplicates:
        errors.append(f"duplicate document IDs: {duplicates}")
    if unknown:
        errors.append(f"unknown document IDs: {unknown}")
    if missing:
        errors.append(f"missing document IDs: {missing}")
    if submission.annotator_id.strip() != submission.annotator_id:
        errors.append("annotator_id must not contain leading or trailing whitespace")

    gold_validator = GoldDatasetValidator(load_r3_ontology())
    ai_document_count = 0
    proposal_count = 0
    for index, item in enumerate(submission.records):
        record = item.record
        signoff = item.human_signoff
        ai = item.ai_assistance
        document_id = record.source_document_id
        location = f"records[{index}]"
        source = source_by_id.get(document_id)
        if source is not None:
            if (
                record.source_document.document_id != document_id
                or record.source_document.source_sha256 != source.source_sha256
                or record.source_document.source_text != source.source_text
                or record.source_document.source_text_reference is not None
            ):
                errors.append(f"{location}: source identity/text differs from v5 artifact")
            if signoff.source_sha256 != source.source_sha256:
                errors.append(f"{location}.human_signoff: source checksum differs from v5")
        if signoff.annotator_id != submission.annotator_id:
            errors.append(f"{location}.human_signoff: signer must match submission annotator_id")
        if record.eligibility is not None:
            errors.append(f"{location}: initial single-annotator input cannot set Gold eligibility")
        if record.lineage_parent_id is not None or record.lineage_parent_dataset_id is not None:
            errors.append(f"{location}: source lineage fields are not permitted in submissions")
        if record.annotation_status != "complete":
            errors.append(f"{location}: human sign-off requires a complete document record")

        expected_ids = {
            "entity_annotation_ids": [entity.annotation_id for entity in record.entities],
            "relation_annotation_ids": [relation.annotation_id for relation in record.relations],
            "evidence_ids": [evidence.evidence_id for evidence in record.evidence],
        }
        for field, actual_ids in expected_ids.items():
            submitted_ids = getattr(signoff, field)
            if len(set(submitted_ids)) != len(submitted_ids) or set(submitted_ids) != set(
                actual_ids
            ):
                errors.append(
                    f"{location}.human_signoff.{field}: must list every final item exactly once"
                )

        errors.extend(
            _provenance_errors(
                record.gold_provenance,
                annotator_id=submission.annotator_id,
                annotation_id=record.gold_provenance.annotation_id
                if record.gold_provenance is not None
                else "missing",
                location=f"{location}.record.gold_provenance",
            )
        )
        annotation_groups = (
            ("entities", record.entities),
            ("relations", record.relations),
            ("evidence", record.evidence),
        )
        for group_name, annotation_items in annotation_groups:
            for annotation_index, annotation in enumerate(annotation_items):
                annotation_id = (
                    annotation.annotation_id
                    if hasattr(annotation, "annotation_id")
                    else annotation.evidence_id
                )
                annotation_location = f"{location}.record.{group_name}[{annotation_index}]"
                if annotation.annotation_status != "complete" or annotation.review_status != (
                    "unreviewed"
                ):
                    errors.append(
                        f"{annotation_location}: initial contract status must remain "
                        "complete/unreviewed"
                    )
                errors.extend(
                    _provenance_errors(
                        annotation.provenance,
                        annotator_id=submission.annotator_id,
                        annotation_id=annotation_id,
                        location=f"{annotation_location}.provenance",
                    )
                )
        for entity_index, entity in enumerate(record.entities):
            mapping = entity.concept_mapping
            if (
                mapping is None
                or mapping.status != "not_assessed"
                or any(
                    value is not None
                    for value in (
                        mapping.concept_id,
                        mapping.ontology_id,
                        mapping.ontology_version,
                        mapping.provenance,
                    )
                )
            ):
                errors.append(
                    f"{location}.record.entities[{entity_index}]: concept mapping must be "
                    "not_assessed"
                )

        if ai.used:
            ai_document_count += 1
            if ai.prompt_template_sha256 != context.ai_prompt_template_sha256:
                errors.append(f"{location}.ai_assistance: prompt template checksum mismatch")
            for proposal in ai.proposals:
                proposal_count += 1
                if proposal.decision in {"accept", "edit"}:
                    final_ids = {
                        "entity": {entity.annotation_id for entity in record.entities},
                        "relation": {relation.annotation_id for relation in record.relations},
                        "evidence": {evidence.evidence_id for evidence in record.evidence},
                    }[proposal.annotation_kind]
                    if proposal.final_annotation_id not in final_ids:
                        errors.append(
                            f"{location}.ai_assistance: accepted/edited proposal does not bind "
                            "to a final item"
                        )
        gold_result = gold_validator.validate_record(record)
        errors.extend(
            f"{location}.gold:{diagnostic.code}:{diagnostic.location or '$'}"
            for diagnostic in gold_result.errors
        )

    return R605SingleAnnotatorValidationReport(
        valid=not errors,
        artifact_version=context.artifact_version,
        submission_sha256=raw_sha256,
        artifact_manifest_sha256=context.artifact_manifest_sha256,
        protocol_sha256=context.protocol_sha256,
        guideline_sha256=context.guideline_sha256,
        ai_prompt_template_sha256=context.ai_prompt_template_sha256,
        gold_contract_id=context.gold_contract_id,
        gold_contract_version=context.gold_contract_version,
        submission_id=submission.submission_id,
        annotator_id=submission.annotator_id,
        record_count=len(submission.records),
        signed_document_count=sum(item.human_signoff.signed for item in submission.records),
        ai_assisted_document_count=ai_document_count,
        recorded_ai_proposal_count=proposal_count,
        missing_document_ids=missing,
        duplicate_document_ids=duplicates,
        errors=errors,
    )


def read_r605_single_annotator_status(
    artifact_root: Path = R605_V5_OUTPUT_ROOT,
    *,
    parent_artifact_root: Path | None = None,
    repository_root: Path,
) -> dict[str, Any]:
    """Return pending counts from a read-only verified artifact package."""

    verification = verify_r605_single_annotator_artifacts(
        artifact_root,
        parent_artifact_root=parent_artifact_root,
        repository_root=repository_root,
    )
    return {
        "status_scope": "prepared_artifact_only_no_submissions_stored",
        "artifact_version": verification["artifact_version"],
        "source_document_count": verification["source_document_count"],
        "human_reviewed": verification["human_reviewed"],
        "human_signoffs": verification["human_signoffs"],
        "ai_assisted_documents": verification["ai_assisted_documents"],
        "recorded_ai_proposals": verification["recorded_ai_proposals"],
        "adjudicated": verification["adjudicated"],
        "eligible_gold": verification["eligible_gold"],
        "independence_status": "NOT_ESTABLISHED_SINGLE_ANNOTATOR",
        "inter_annotator_agreement": "NOT_ESTIMABLE",
        "expert_validation": "NOT_ESTABLISHED",
        "r7_final_test": verification["r7_final_test"],
    }


__all__ = [
    "R605_AI_PROMPT_TEMPLATE_V1_PATH",
    "R605_GUIDELINE_V3_PATH",
    "R605_PROTOCOL_V4_PATH",
    "R605_SINGLE_ARTIFACT_VERSION",
    "R605_SINGLE_SUBMISSION_FORMAT_ID",
    "R605_SINGLE_SUBMISSION_FORMAT_VERSION",
    "R605_V5_OUTPUT_ROOT",
    "R605AIProposalDecision",
    "R605AIAssistanceProvenance",
    "R605HumanSignoff",
    "R605SingleAnnotatorError",
    "R605SingleAnnotatorSubmission",
    "R605SingleAnnotatorValidationReport",
    "prepare_r605_single_annotator_artifacts_v5",
    "verify_r605_single_annotator_artifacts",
    "load_r605_single_artifact_context",
    "validate_single_annotator_submission_bytes",
    "read_r605_single_annotator_status",
]
