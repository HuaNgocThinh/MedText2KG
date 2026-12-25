"""R6-05B v6 artifact and byte-preserving AI-assisted annotation intake.

Raw prompt/request and AI response bytes belong in an external submission. This
module checks those bytes, canonical proposal payloads, and human decisions. It
does not call an AI provider, write annotations, create Gold, or run evaluation.
"""

from __future__ import annotations

import base64
import binascii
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
from medtext2kg.datasets import r6_05_single_annotator as v5
from medtext2kg.evaluation.gold_contract import (
    GOLD_CONTRACT_V2_ID,
    GOLD_CONTRACT_V2_VERSION,
    AnnotationProvenance,
    EvidenceAnnotation,
    GoldEntityV2,
    GoldRecordV2,
    GoldRelation,
)
from medtext2kg.evaluation.gold_validator import GoldDatasetValidator
from medtext2kg.ontology.r3_schema import DEFAULT_R3_ONTOLOGY_PATH, load_r3_ontology

R605_SINGLE_ARTIFACT_VERSION_V6 = "v6"
R605_SINGLE_DATASET_ID_V6 = "r6_05_single_annotator_ai_assisted_v6"
R605_SINGLE_PROTOCOL_ID_V6 = "r6_05_single_annotator_ai_assisted_protocol_v5"
R605_SINGLE_PROTOCOL_VERSION_V6 = "5.0.0"
R605_SINGLE_GUIDELINE_ID_V6 = "r6_05_single_annotator_ai_assisted_guideline_v4"
R605_SINGLE_GUIDELINE_VERSION_V6 = "v4"
R605_AI_PROMPT_TEMPLATE_ID_V2 = "r6_05_ai_assistance_prompt_template_v2"
R605_AI_PROMPT_TEMPLATE_VERSION_V2 = "2.0.0"
R605_SINGLE_SUBMISSION_FORMAT_ID_V2 = "r6_05_single_annotator_submission"
R605_SINGLE_SUBMISSION_FORMAT_VERSION_V2 = "2.0.0"
R605_SINGLE_MANIFEST_VERSION_V6 = "r6_05_single_annotator_ai_assisted_package_manifest_v6"
R605_V6_OUTPUT_ROOT = v5.R605_V5_OUTPUT_ROOT.with_name("r6-05-pilot-annotation-preparation-v6")

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
R605_PROTOCOL_V5_PATH = (
    _REPOSITORY_ROOT
    / "configs"
    / "evaluation"
    / "r6_05_single_annotator_ai_assisted_protocol_v5.yaml"
)
R605_GUIDELINE_V4_PATH = (
    _REPOSITORY_ROOT
    / "configs"
    / "benchmarks"
    / "r6_05_single_annotator_ai_assisted_guideline_v4.md"
)
R605_AI_PROMPT_TEMPLATE_V2_PATH = (
    _REPOSITORY_ROOT / "configs" / "benchmarks" / "r6_05_ai_assistance_prompt_template_v2.md"
)

_BLANK_FORM_V6 = {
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
    "human_attestation": {
        "self_attested": False,
        "attested_at": None,
        "attestation_type": "self_declared",
        "annotator_id": None,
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
        "generated_at": None,
        "prompt_template_sha256": None,
        "request_bytes_b64": None,
        "request_sha256": None,
        "response_bytes_b64": None,
        "response_sha256": None,
        "proposals": [],
    },
}

_PROPOSAL_MODELS = {
    "entity": GoldEntityV2,
    "relation": GoldRelation,
    "evidence": EvidenceAnnotation,
}


class R605SingleAnnotatorV6Error(ValueError):
    """Artifact, payload provenance, policy, or output-safety error for v6."""


def sha256_bytes(payload: bytes) -> str:
    """Return lowercase SHA-256 for the exact bytes supplied."""

    return hashlib.sha256(payload).hexdigest()


def canonical_proposal_payload_bytes(payload: dict[str, Any]) -> bytes:
    """R6-05B canonical JSON v1; UTF-8 bytes with no trailing newline."""

    try:
        return json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise R605SingleAnnotatorV6Error("proposal payload is not canonical JSON data") from exc


def _canonical_json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _jsonl_bytes(records: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> bytes:
    return b"".join(_canonical_json_bytes(record) for record in records)


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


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
        raise R605SingleAnnotatorV6Error(f"{filename} is not strict UTF-8 JSON: {exc}") from exc


def _decode_b64(value: str, *, field_name: str) -> bytes:
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise R605SingleAnnotatorV6Error(f"{field_name} is not valid base64") from exc


def _parse_response_proposals(response_bytes: bytes) -> list[dict[str, Any]]:
    response = _strict_json_bytes(response_bytes, filename="raw AI response")
    if not isinstance(response, dict) or set(response) != {"proposals"}:
        raise R605SingleAnnotatorV6Error(
            "raw AI response must contain only the top-level proposals field"
        )
    proposals = response.get("proposals")
    if not isinstance(proposals, list):
        raise R605SingleAnnotatorV6Error("raw AI response proposals must be a list")
    seen: set[str] = set()
    for index, proposal in enumerate(proposals):
        if not isinstance(proposal, dict) or set(proposal) != {
            "proposal_id",
            "annotation_kind",
            "proposal_payload",
        }:
            raise R605SingleAnnotatorV6Error(
                f"raw AI response proposal {index} has an unsupported field set"
            )
        proposal_id = proposal.get("proposal_id")
        kind = proposal.get("annotation_kind")
        payload = proposal.get("proposal_payload")
        if not isinstance(proposal_id, str) or not proposal_id:
            raise R605SingleAnnotatorV6Error(f"raw AI response proposal {index} has no ID")
        if proposal_id != proposal_id.strip():
            raise R605SingleAnnotatorV6Error(
                f"raw AI response proposal {index} has whitespace around its ID"
            )
        if proposal_id in seen:
            raise R605SingleAnnotatorV6Error("raw AI response contains duplicate proposal IDs")
        if (
            not isinstance(kind, str)
            or kind not in _PROPOSAL_MODELS
            or not isinstance(payload, dict)
        ):
            raise R605SingleAnnotatorV6Error(
                f"raw AI response proposal {proposal_id} has an invalid kind or payload"
            )
        seen.add(proposal_id)
    return proposals


class R605SingleArtifactContextV6(BaseModel):
    """Verified v6 artifact identities and exact policy bytes."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    artifact_root: Path
    artifact_version: Literal["v6"]
    dataset_id: str
    artifact_manifest_sha256: str
    protocol_id: str
    protocol_sha256: str
    protocol_bytes: bytes
    guideline_id: str
    guideline_version: str
    guideline_sha256: str
    guideline_bytes: bytes
    ai_prompt_template_id: str
    ai_prompt_template_version: str
    ai_prompt_template_sha256: str
    ai_prompt_template_bytes: bytes
    gold_contract_id: str
    gold_contract_version: str
    gold_contract_sha256: str
    ontology_id: str
    ontology_version: str
    ontology_sha256: str
    ontology_bytes: bytes
    source_documents_bytes: bytes
    source_documents: tuple[v5.R605SourceIdentity, ...]


class R605AIProposalDecisionV2(BaseModel):
    """One raw proposal payload, code-computed checksum, and human decision."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    proposal_id: str = Field(min_length=1)
    annotation_kind: Literal["entity", "relation", "evidence"]
    proposal_payload: dict[str, Any]
    proposal_payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    decision: Literal["accept", "edit", "reject"]
    final_annotation_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def verify_payload_checksum_and_decision_shape(self) -> R605AIProposalDecisionV2:
        expected = sha256_bytes(canonical_proposal_payload_bytes(self.proposal_payload))
        if self.proposal_payload_sha256 != expected:
            raise ValueError("proposal_payload_sha256 does not match canonical proposal payload")
        if self.decision == "reject" and self.final_annotation_id is not None:
            raise ValueError("rejected proposal cannot reference a final annotation")
        if self.decision in {"accept", "edit"} and self.final_annotation_id is None:
            raise ValueError("accepted or edited proposal must reference a final annotation")
        return self


class R605AIAssistanceProvenanceV2(BaseModel):
    """Stored exact request/response bytes and per-proposal human decisions."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    used: bool
    tool: str | None = None
    model: str | None = None
    version: str | None = None
    generated_at: datetime | None = None
    prompt_template_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    request_bytes_b64: str | None = None
    request_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    response_bytes_b64: str | None = None
    response_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    proposals: list[R605AIProposalDecisionV2] = Field(default_factory=list)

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
    def verify_saved_bytes_and_raw_response_proposals(self) -> R605AIAssistanceProvenanceV2:
        if not self.used:
            if (
                any(
                    value is not None
                    for value in (
                        self.tool,
                        self.model,
                        self.version,
                        self.generated_at,
                        self.prompt_template_sha256,
                        self.request_bytes_b64,
                        self.request_sha256,
                        self.response_bytes_b64,
                        self.response_sha256,
                    )
                )
                or self.proposals
            ):
                raise ValueError("unused AI assistance must not contain AI payload or metadata")
            return self

        if any(not value for value in (self.tool, self.model, self.version)):
            raise ValueError("AI tool/model/version must be recorded or set to 'unknown'")
        if self.generated_at is None:
            raise ValueError("AI assistance requires generated_at")
        if any(
            value is None
            for value in (
                self.prompt_template_sha256,
                self.request_bytes_b64,
                self.request_sha256,
                self.response_bytes_b64,
                self.response_sha256,
            )
        ):
            raise ValueError("AI assistance requires raw prompt/response bytes and checksums")
        request_bytes = _decode_b64(self.request_bytes_b64 or "", field_name="request_bytes_b64")
        response_bytes = _decode_b64(self.response_bytes_b64 or "", field_name="response_bytes_b64")
        if sha256_bytes(request_bytes) != self.request_sha256:
            raise ValueError("request_sha256 does not match saved raw request bytes")
        if sha256_bytes(response_bytes) != self.response_sha256:
            raise ValueError("response_sha256 does not match saved raw response bytes")
        raw_proposals = _parse_response_proposals(response_bytes)
        if len(raw_proposals) != len(self.proposals):
            raise ValueError("recorded proposal count does not match raw AI response")
        for raw_item, logged_item in zip(raw_proposals, self.proposals, strict=True):
            if (
                raw_item["proposal_id"] != logged_item.proposal_id
                or raw_item["annotation_kind"] != logged_item.annotation_kind
                or canonical_proposal_payload_bytes(raw_item["proposal_payload"])
                != canonical_proposal_payload_bytes(logged_item.proposal_payload)
            ):
                raise ValueError(
                    "recorded proposal identity/payload does not match the raw AI response"
                )
        if len({item.proposal_id for item in self.proposals}) != len(self.proposals):
            raise ValueError("proposal IDs must be unique within a document")
        return self


class R605HumanSelfAttestationV2(BaseModel):
    """Non-cryptographic, self-declared human attestation for one document."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    self_attested: Literal[True]
    attested_at: datetime
    attestation_type: Literal["self_declared"]
    annotator_id: str = Field(min_length=1)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    entity_annotation_ids: list[str] = Field(default_factory=list)
    relation_annotation_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)

    @field_validator("annotator_id")
    @classmethod
    def require_assigned_annotator_id(cls, value: str) -> str:
        if value != value.strip() or value.casefold() in {
            "unknown",
            "unassigned",
            "pending_owner_assignment",
        }:
            raise ValueError("annotator_id must be assigned by the owner, not a placeholder")
        return value

    @field_validator("attested_at", mode="before")
    @classmethod
    def parse_attested_at(cls, value: object) -> object:
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                return value
        return value


class R605SingleDocumentSubmissionV2(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    record: GoldRecordV2
    human_attestation: R605HumanSelfAttestationV2
    ai_assistance: R605AIAssistanceProvenanceV2


class R605SingleAnnotatorSubmissionV2(BaseModel):
    """Strict v2 single-human submission envelope bound to artifact v6."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    format_id: Literal["r6_05_single_annotator_submission"]
    format_version: Literal["2.0.0"]
    submission_id: str = Field(min_length=1)
    annotator_id: str = Field(min_length=1)
    artifact_version: Literal["v6"]
    dataset_id: str = Field(min_length=1)
    artifact_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    protocol_id: str = Field(min_length=1)
    protocol_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    guideline_id: str = Field(min_length=1)
    guideline_version: str = Field(min_length=1)
    guideline_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    ai_prompt_template_id: str = Field(min_length=1)
    ai_prompt_template_version: str = Field(min_length=1)
    ai_prompt_template_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    gold_contract_id: Literal[GOLD_CONTRACT_V2_ID]
    gold_contract_version: Literal[GOLD_CONTRACT_V2_VERSION]
    ontology_id: str = Field(min_length=1)
    ontology_version: str = Field(min_length=1)
    ontology_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    records: list[R605SingleDocumentSubmissionV2] = Field(min_length=1)

    @field_validator("annotator_id")
    @classmethod
    def require_assigned_annotator_id(cls, value: str) -> str:
        if value != value.strip() or value.casefold() in {
            "unknown",
            "unassigned",
            "pending_owner_assignment",
        }:
            raise ValueError("annotator_id must be assigned by the owner, not a placeholder")
        return value


class R605SingleAnnotatorValidationReportV2(BaseModel):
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
    self_attested_document_count: int
    ai_assisted_document_count: int
    proposal_count: int
    request_sha256_by_document: dict[str, str] = Field(default_factory=dict)
    response_sha256_by_document: dict[str, str] = Field(default_factory=dict)
    missing_document_ids: list[str] = Field(default_factory=list)
    duplicate_document_ids: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


def build_ai_assistance_provenance_v2(
    *,
    request_bytes: bytes,
    response_bytes: bytes,
    decisions: list[dict[str, Any]],
    tool: str,
    model: str,
    version: str,
    generated_at: datetime | str,
    prompt_template_sha256: str,
) -> dict[str, Any]:
    """Build a provenance object and compute all digests from the saved bytes."""

    raw_proposals = _parse_response_proposals(response_bytes)
    decisions_by_id: dict[str, dict[str, Any]] = {}
    for decision in decisions:
        if not isinstance(decision, dict) or set(decision) != {
            "proposal_id",
            "decision",
            "final_annotation_id",
        }:
            raise R605SingleAnnotatorV6Error(
                "each human decision must contain proposal_id, decision, and final_annotation_id"
            )
        proposal_id = decision.get("proposal_id")
        if (
            not isinstance(proposal_id, str)
            or proposal_id != proposal_id.strip()
            or proposal_id in decisions_by_id
        ):
            raise R605SingleAnnotatorV6Error("human decision IDs must be unique nonempty strings")
        decisions_by_id[proposal_id] = decision
    if {item["proposal_id"] for item in raw_proposals} != set(decisions_by_id):
        raise R605SingleAnnotatorV6Error(
            "every raw AI proposal requires exactly one human decision"
        )

    logged_proposals: list[dict[str, Any]] = []
    for raw_item in raw_proposals:
        decision = decisions_by_id[raw_item["proposal_id"]]
        payload = raw_item["proposal_payload"]
        logged_proposals.append(
            {
                **raw_item,
                "proposal_payload_sha256": sha256_bytes(canonical_proposal_payload_bytes(payload)),
                "decision": decision["decision"],
                "final_annotation_id": decision["final_annotation_id"],
            }
        )
    result = {
        "used": True,
        "tool": tool,
        "model": model,
        "version": version,
        "generated_at": (
            generated_at.isoformat() if isinstance(generated_at, datetime) else generated_at
        ),
        "prompt_template_sha256": prompt_template_sha256,
        "request_bytes_b64": base64.b64encode(request_bytes).decode("ascii"),
        "request_sha256": sha256_bytes(request_bytes),
        "response_bytes_b64": base64.b64encode(response_bytes).decode("ascii"),
        "response_sha256": sha256_bytes(response_bytes),
        "proposals": logged_proposals,
    }
    try:
        R605AIAssistanceProvenanceV2.model_validate(result)
    except ValidationError as exc:
        raise R605SingleAnnotatorV6Error(f"invalid AI assistance provenance: {exc}") from exc
    return result


def _expected_review_state_v6() -> dict[str, Any]:
    return {
        "workflow_id": "r6_05_single_annotator_ai_assisted",
        "protocol_id": R605_SINGLE_PROTOCOL_ID_V6,
        "guideline_id": R605_SINGLE_GUIDELINE_ID_V6,
        "annotator_assignment": "PENDING_OWNER_ASSIGNMENT",
        "human_reviewed": 0,
        "human_self_attestations": 0,
        "ai_assisted_documents": 0,
        "recorded_ai_proposals": 0,
        "adjudicated": 0,
        "eligible_gold": 0,
        "independence_status": "NOT_ESTABLISHED_SINGLE_ANNOTATOR",
        "inter_annotator_agreement": "NOT_ESTIMABLE",
        "expert_validation": "NOT_ESTABLISHED",
        "cryptographic_identity_authentication": "NOT_PROVIDED",
        "model_runtime_for_artifact_preparation": "NOT_EXECUTED",
        "r7_final_test": "SEALED_NOT_ACCESSED",
    }


def _validate_protocol_v5(protocol_bytes: bytes) -> dict[str, Any]:
    try:
        protocol = yaml.safe_load(protocol_bytes)
    except yaml.YAMLError as exc:
        raise R605SingleAnnotatorV6Error(f"protocol v5 YAML is malformed: {exc}") from exc
    if not isinstance(protocol, dict):
        raise R605SingleAnnotatorV6Error("protocol v5 must be a YAML object")
    ontology = protocol.get("ontology")
    ai_provenance = protocol.get("annotation_workflow", {}).get("ai_provenance")
    gold = protocol.get("gold_contract")
    if (
        protocol.get("protocol_id") != R605_SINGLE_PROTOCOL_ID_V6
        or protocol.get("protocol_version") != R605_SINGLE_PROTOCOL_VERSION_V6
        or protocol.get("status") != "APPROVED_FOR_PREPARATION_BLOCKED_FOR_ANNOTATION_AND_EXECUTION"
        or not isinstance(ontology, dict)
        or ontology.get("id") != r6_05_pilot.R605_ONTOLOGY_ID
        or ontology.get("version") != r6_05_pilot.R605_ONTOLOGY_VERSION
        or ontology.get("entity_types") != ["Patient", "Disease", "Drug", "Symptom", "Test"]
        or ontology.get("relation_types")
        != [
            "HAS_DISEASE",
            "HAS_SYMPTOM",
            "TAKES",
            "TREATS",
            "UNDERWENT_TEST",
            "INDICATES",
        ]
        or protocol.get("scope", {}).get("population") != "fresh_synthetic_only"
        or protocol.get("scope", {}).get("claims") != "descriptive_only"
        or protocol.get("scope", {}).get("planned_source_units") != 104
        or protocol.get("annotation_workflow", {}).get("human_annotators_per_document") != 1
        or protocol.get("annotation_workflow", {}).get("ai_role") != "proposal_only"
        or protocol.get("annotation_workflow", {}).get("ai_output_auto_acceptance") != "prohibited"
        or protocol.get("annotation_workflow", {}).get("ai_is_second_annotator") is not False
        or protocol.get("annotation_workflow", {}).get("ai_is_adjudicator") is not False
        or protocol.get("annotation_workflow", {}).get("eligible_gold") is not False
        or protocol.get("annotation_workflow", {})
        .get("human_attestation", {})
        .get("attestation_type")
        != "self_declared"
        or protocol.get("annotation_workflow", {})
        .get("human_attestation", {})
        .get("cryptographic_identity_authentication")
        != "not_provided"
        or not isinstance(ai_provenance, dict)
        or ai_provenance.get("raw_request_bytes_required") is not True
        or ai_provenance.get("raw_response_bytes_required") is not True
        or ai_provenance.get("request_and_response_sha256")
        != "computed_by_intake_code_from_decoded_saved_bytes"
        or ai_provenance.get("proposal_payload_checksum") != "computed_by_intake_code"
        or ai_provenance.get("accept_requires_final_annotation_payload_match") is not True
        or ai_provenance.get("edit_requires_distinct_final_annotation_payload") is not True
        or ai_provenance.get("reject_requires_no_final_annotation_reference") is not True
        or not isinstance(gold, dict)
        or gold.get("id") != GOLD_CONTRACT_V2_ID
        or gold.get("version") != GOLD_CONTRACT_V2_VERSION
        or gold.get("concept_mapping_status") != "not_assessed"
        or gold.get("concept_mapping_accuracy_claim") is not False
        or protocol.get("execution", {}).get("r7_access") != "prohibited"
    ):
        raise R605SingleAnnotatorV6Error("protocol v5 does not match the approved v6 workflow")
    return protocol


def _validate_guideline_v4(guideline_bytes: bytes) -> None:
    try:
        text = guideline_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise R605SingleAnnotatorV6Error("guideline v4 must be UTF-8") from exc
    required = (
        "Single-Annotator AI-Assisted Guideline v4",
        R605_SINGLE_PROTOCOL_ID_V6,
        "exact UTF-8 request bytes",
        "exact UTF-8 AI response bytes",
        "R6-05B canonical JSON v1",
        "self_attested: true",
        "does **not** authenticate identity cryptographically",
        "unknown",
        "not_assessed",
        "R7 remains sealed.",
    )
    if any(phrase not in text for phrase in required):
        raise R605SingleAnnotatorV6Error("guideline v4 is missing a required provenance rule")


def _validate_prompt_template_v2(prompt_bytes: bytes) -> None:
    try:
        text = prompt_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise R605SingleAnnotatorV6Error("AI prompt template v2 must be UTF-8") from exc
    markers = ("{{source_text}}", "{{ontology_yaml}}", "{{guideline_markdown}}")
    if (
        not text.startswith("# R6-05B AI Proposal Prompt Template v2\n")
        or any(text.count(marker) != 1 for marker in markers)
        or "Do not produce checksums" not in text
        or "Teacher or Student predictions" not in text
        or "candidate references" not in text
        or "retrieved context" not in text
        or "condition labels" not in text
        or "R7" in text
    ):
        raise R605SingleAnnotatorV6Error("AI prompt template v2 has invalid inputs or output rules")


def _artifact_entries_v6(files: dict[str, bytes]) -> list[dict[str, Any]]:
    return [
        {
            "relative_path": relative_path,
            "size_bytes": len(payload),
            "sha256": sha256_bytes(payload),
            "required": True,
            "producer": "r6_05_single_annotator_preparation_v6",
        }
        for relative_path, payload in sorted(files.items())
    ]


def _reject_symlink_path(root: Path) -> None:
    for component in reversed((root, *root.parents)):
        if component.is_symlink():
            raise R605SingleAnnotatorV6Error(f"refusing symlink in artifact path: {component}")


def prepare_r605_single_annotator_artifacts_v6(
    *,
    output_root: Path | None = None,
    parent_artifact_root: Path | None = None,
    v4_artifact_root: Path | None = None,
    repository_root: Path,
) -> dict[str, Any]:
    """Create v6 from the verified v5 package without changing the v5 parent."""

    output_root = output_root or R605_V6_OUTPUT_ROOT
    parent_artifact_root = parent_artifact_root or v5.R605_V5_OUTPUT_ROOT
    v4_artifact_root = v4_artifact_root or r6_05_pilot.R605_V4_OUTPUT_ROOT
    r6_05_pilot._assert_safe_output_root(  # noqa: SLF001
        output_root,
        repository_root,
        approved_root=R605_V6_OUTPUT_ROOT,
    )
    parent_result = v5.verify_r605_single_annotator_artifacts(
        parent_artifact_root,
        parent_artifact_root=v4_artifact_root,
        repository_root=repository_root,
    )
    if parent_result.get("valid") is not True or parent_result.get("artifact_version") != "v5":
        raise R605SingleAnnotatorV6Error("v6 preparation requires a verified v5 parent artifact")

    try:
        parent_manifest_bytes = (parent_artifact_root / "artifact_manifest.json").read_bytes()
        source_bytes = (parent_artifact_root / "source_documents.jsonl").read_bytes()
        registry_records = r6_05_pilot._read_jsonl(  # noqa: SLF001
            parent_artifact_root / "source_registry.jsonl"
        )
        coverage_bytes = (parent_artifact_root / "schema_coverage_summary.json").read_bytes()
        leakage_bytes = (parent_artifact_root / "leakage_audit.json").read_bytes()
        contract_bytes = r6_05_pilot.R605_GOLD_CONTRACT_V2_PATH.read_bytes()
        ontology_bytes = DEFAULT_R3_ONTOLOGY_PATH.read_bytes()
        protocol_bytes = R605_PROTOCOL_V5_PATH.read_bytes()
        guideline_bytes = R605_GUIDELINE_V4_PATH.read_bytes()
        prompt_bytes = R605_AI_PROMPT_TEMPLATE_V2_PATH.read_bytes()
    except OSError as exc:
        raise R605SingleAnnotatorV6Error(f"could not read an approved v6 input: {exc}") from exc
    _validate_protocol_v5(protocol_bytes)
    _validate_guideline_v4(guideline_bytes)
    _validate_prompt_template_v2(prompt_bytes)

    sources = v5._read_jsonl(source_bytes, filename="v5 source_documents.jsonl")  # noqa: SLF001
    if len(sources) != 104 or len({item.get("document_id") for item in sources}) != 104:
        raise R605SingleAnnotatorV6Error("v5 source package must contain 104 unique documents")
    source_sha_by_id = {item["document_id"]: item["source_sha256"] for item in sources}
    guideline_sha256 = sha256_bytes(guideline_bytes)
    updated_registry = [
        {
            **entry,
            "dataset_id": R605_SINGLE_DATASET_ID_V6,
            "protocol_id": R605_SINGLE_PROTOCOL_ID_V6,
            "guideline_id": R605_SINGLE_GUIDELINE_ID_V6,
            "guideline_version": R605_SINGLE_GUIDELINE_VERSION_V6,
            "guideline_sha256": guideline_sha256,
        }
        for entry in registry_records
    ]
    family_counts = Counter(item.get("scenario_family_id") for item in updated_registry)
    template_counts = Counter(item.get("authoring_template_id") for item in updated_registry)
    if (
        len(updated_registry) != 104
        or len(family_counts) != 52
        or set(family_counts.values()) != {2}
        or len(template_counts) != 52
        or set(template_counts.values()) != {2}
        or any(
            item.get("source_sha256") != source_sha_by_id.get(item.get("document_id"))
            for item in updated_registry
        )
    ):
        raise R605SingleAnnotatorV6Error("v5 source family/template registry is not intact")

    packet_rows = [
        {
            "document_id": record["document_id"],
            "source_sha256": record["source_sha256"],
            "source_text": record["source_text"],
            "ontology_id": r6_05_pilot.R605_ONTOLOGY_ID,
            "ontology_version": r6_05_pilot.R605_ONTOLOGY_VERSION,
            "guideline_id": R605_SINGLE_GUIDELINE_ID_V6,
            "guideline_version": R605_SINGLE_GUIDELINE_VERSION_V6,
            "protocol_id": R605_SINGLE_PROTOCOL_ID_V6,
            "protocol_version": R605_SINGLE_PROTOCOL_VERSION_V6,
            "blank_annotation_form": _BLANK_FORM_V6,
        }
        for record in sources
    ]
    files: dict[str, bytes] = {
        "source_documents.jsonl": source_bytes,
        "source_registry.jsonl": _jsonl_bytes(updated_registry),
        "schema_coverage_summary.json": coverage_bytes,
        "leakage_audit.json": leakage_bytes,
        "review_state.json": _canonical_json_bytes(_expected_review_state_v6()),
        f"protocol/{R605_PROTOCOL_V5_PATH.name}": protocol_bytes,
        f"gold_contract/{r6_05_pilot.R605_GOLD_CONTRACT_V2_PATH.name}": contract_bytes,
        f"ontology/{r6_05_pilot.R605_ONTOLOGY_PATH.name}": ontology_bytes,
        "annotator_packet/documents.jsonl": _jsonl_bytes(packet_rows),
        "annotator_packet/blank_annotation_form.json": _canonical_json_bytes(_BLANK_FORM_V6),
        "annotator_packet/annotation_guideline.md": guideline_bytes,
        f"ai_assistance/{R605_AI_PROMPT_TEMPLATE_V2_PATH.name}": prompt_bytes,
        "submission_schema.json": _canonical_json_bytes(
            R605SingleAnnotatorSubmissionV2.model_json_schema()
        ),
    }
    manifest = {
        "manifest_version": R605_SINGLE_MANIFEST_VERSION_V6,
        "dataset_id": R605_SINGLE_DATASET_ID_V6,
        "artifact_version": "v6",
        "parent_artifact_version": "v5",
        "parent_manifest_sha256": sha256_bytes(parent_manifest_bytes),
        "source_documents_sha256": sha256_bytes(source_bytes),
        "source_document_count": 104,
        "scenario_family_count": 52,
        "authoring_template_count": 52,
        "protocol_id": R605_SINGLE_PROTOCOL_ID_V6,
        "protocol_version": R605_SINGLE_PROTOCOL_VERSION_V6,
        "protocol_file": f"protocol/{R605_PROTOCOL_V5_PATH.name}",
        "protocol_sha256": sha256_bytes(protocol_bytes),
        "guideline_id": R605_SINGLE_GUIDELINE_ID_V6,
        "guideline_version": R605_SINGLE_GUIDELINE_VERSION_V6,
        "guideline_file": "annotator_packet/annotation_guideline.md",
        "guideline_sha256": guideline_sha256,
        "ai_prompt_template_id": R605_AI_PROMPT_TEMPLATE_ID_V2,
        "ai_prompt_template_version": R605_AI_PROMPT_TEMPLATE_VERSION_V2,
        "ai_prompt_template_file": f"ai_assistance/{R605_AI_PROMPT_TEMPLATE_V2_PATH.name}",
        "ai_prompt_template_sha256": sha256_bytes(prompt_bytes),
        "gold_contract_id": GOLD_CONTRACT_V2_ID,
        "gold_contract_version": GOLD_CONTRACT_V2_VERSION,
        "gold_contract_file": f"gold_contract/{r6_05_pilot.R605_GOLD_CONTRACT_V2_PATH.name}",
        "gold_contract_sha256": sha256_bytes(contract_bytes),
        "ontology_id": r6_05_pilot.R605_ONTOLOGY_ID,
        "ontology_version": r6_05_pilot.R605_ONTOLOGY_VERSION,
        "ontology_file": f"ontology/{r6_05_pilot.R605_ONTOLOGY_PATH.name}",
        "ontology_sha256": sha256_bytes(ontology_bytes),
        "workflow_id": "r6_05_single_annotator_ai_assisted",
        "root_mode": "relative_paths_only",
        "entries": _artifact_entries_v6(files),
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
        result = verify_r605_single_annotator_artifacts_v6(
            staging_root,
            parent_artifact_root=parent_artifact_root,
            v4_artifact_root=v4_artifact_root,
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


def verify_r605_single_annotator_artifacts_v6(
    artifact_root: Path = R605_V6_OUTPUT_ROOT,
    *,
    parent_artifact_root: Path | None = None,
    v4_artifact_root: Path | None = None,
    repository_root: Path,
) -> dict[str, Any]:
    """Verify v6 file set and policy while checking exact v5 source inheritance."""

    parent_artifact_root = parent_artifact_root or v5.R605_V5_OUTPUT_ROOT
    v4_artifact_root = v4_artifact_root or r6_05_pilot.R605_V4_OUTPUT_ROOT
    if not artifact_root.is_dir():
        raise R605SingleAnnotatorV6Error(f"v6 artifact root is unavailable: {artifact_root}")
    _reject_symlink_path(artifact_root)
    manifest_path = artifact_root / "artifact_manifest.json"
    try:
        manifest_bytes = manifest_path.read_bytes()
    except OSError as exc:
        raise R605SingleAnnotatorV6Error(f"could not read v6 manifest: {exc}") from exc
    manifest = _strict_json_bytes(manifest_bytes, filename="v6 artifact manifest")
    if not isinstance(manifest, dict):
        raise R605SingleAnnotatorV6Error("v6 manifest must be a JSON object")

    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise R605SingleAnnotatorV6Error("v6 manifest entries must be a list")
    entry_by_path: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise R605SingleAnnotatorV6Error("v6 manifest entry must be an object")
        relative_path = entry.get("relative_path")
        if not isinstance(relative_path, str) or relative_path in entry_by_path:
            raise R605SingleAnnotatorV6Error("v6 manifest has missing or duplicate paths")
        pure_path = PurePosixPath(relative_path)
        if pure_path.is_absolute() or ".." in pure_path.parts or "\\" in relative_path:
            raise R605SingleAnnotatorV6Error("v6 manifest has an unsafe relative path")
        entry_by_path[relative_path] = entry
    actual_paths: set[str] = set()
    for path in artifact_root.rglob("*"):
        if path.is_symlink():
            raise R605SingleAnnotatorV6Error(f"v6 artifact contains a symlink: {path}")
        if path.is_file() and path != manifest_path:
            actual_paths.add(path.relative_to(artifact_root).as_posix())
    expected_paths = {
        "source_documents.jsonl",
        "source_registry.jsonl",
        "schema_coverage_summary.json",
        "leakage_audit.json",
        "review_state.json",
        f"protocol/{R605_PROTOCOL_V5_PATH.name}",
        f"gold_contract/{r6_05_pilot.R605_GOLD_CONTRACT_V2_PATH.name}",
        f"ontology/{r6_05_pilot.R605_ONTOLOGY_PATH.name}",
        "annotator_packet/documents.jsonl",
        "annotator_packet/blank_annotation_form.json",
        "annotator_packet/annotation_guideline.md",
        f"ai_assistance/{R605_AI_PROMPT_TEMPLATE_V2_PATH.name}",
        "submission_schema.json",
    }
    if actual_paths != set(entry_by_path) or actual_paths != expected_paths:
        raise R605SingleAnnotatorV6Error("v6 artifact file set differs from the approved file set")
    for relative_path, entry in entry_by_path.items():
        payload = (artifact_root / PurePosixPath(relative_path)).read_bytes()
        if entry.get("size_bytes") != len(payload) or entry.get("sha256") != sha256_bytes(payload):
            raise R605SingleAnnotatorV6Error(f"v6 payload checksum mismatch: {relative_path}")
    expected_schema = _canonical_json_bytes(R605SingleAnnotatorSubmissionV2.model_json_schema())
    if (artifact_root / "submission_schema.json").read_bytes() != expected_schema:
        raise R605SingleAnnotatorV6Error("v6 submission schema differs from the v2 intake model")

    expected_manifest_paths = {
        "protocol_file": f"protocol/{R605_PROTOCOL_V5_PATH.name}",
        "guideline_file": "annotator_packet/annotation_guideline.md",
        "ai_prompt_template_file": f"ai_assistance/{R605_AI_PROMPT_TEMPLATE_V2_PATH.name}",
        "gold_contract_file": f"gold_contract/{r6_05_pilot.R605_GOLD_CONTRACT_V2_PATH.name}",
        "ontology_file": f"ontology/{r6_05_pilot.R605_ONTOLOGY_PATH.name}",
    }
    if any(manifest.get(key) != value for key, value in expected_manifest_paths.items()):
        raise R605SingleAnnotatorV6Error("v6 manifest points to an unsupported policy file")
    if (
        manifest.get("manifest_version") != R605_SINGLE_MANIFEST_VERSION_V6
        or manifest.get("dataset_id") != R605_SINGLE_DATASET_ID_V6
        or manifest.get("artifact_version") != "v6"
        or manifest.get("parent_artifact_version") != "v5"
        or manifest.get("workflow_id") != "r6_05_single_annotator_ai_assisted"
        or manifest.get("root_mode") != "relative_paths_only"
        or manifest.get("source_document_count") != 104
        or manifest.get("scenario_family_count") != 52
        or manifest.get("authoring_template_count") != 52
    ):
        raise R605SingleAnnotatorV6Error("v6 manifest identity or source counts are invalid")

    parent_result = v5.verify_r605_single_annotator_artifacts(
        parent_artifact_root,
        parent_artifact_root=v4_artifact_root,
        repository_root=repository_root,
    )
    if parent_result.get("valid") is not True or parent_result.get("artifact_version") != "v5":
        raise R605SingleAnnotatorV6Error("v6 parent is not a verified v5 artifact")
    parent_manifest_bytes = (parent_artifact_root / "artifact_manifest.json").read_bytes()
    source_bytes = (artifact_root / "source_documents.jsonl").read_bytes()
    parent_source_bytes = (parent_artifact_root / "source_documents.jsonl").read_bytes()
    if (
        manifest.get("parent_manifest_sha256") != sha256_bytes(parent_manifest_bytes)
        or manifest.get("parent_manifest_sha256") != parent_result.get("manifest_sha256")
        or source_bytes != parent_source_bytes
        or manifest.get("source_documents_sha256") != sha256_bytes(source_bytes)
        or (artifact_root / "schema_coverage_summary.json").read_bytes()
        != (parent_artifact_root / "schema_coverage_summary.json").read_bytes()
        or (artifact_root / "leakage_audit.json").read_bytes()
        != (parent_artifact_root / "leakage_audit.json").read_bytes()
    ):
        raise R605SingleAnnotatorV6Error("v6 source/audit payloads differ from immutable v5 bytes")

    protocol_bytes = (artifact_root / manifest["protocol_file"]).read_bytes()
    guideline_bytes = (artifact_root / manifest["guideline_file"]).read_bytes()
    prompt_bytes = (artifact_root / manifest["ai_prompt_template_file"]).read_bytes()
    contract_bytes = (artifact_root / manifest["gold_contract_file"]).read_bytes()
    ontology_bytes = (artifact_root / manifest["ontology_file"]).read_bytes()
    if (
        manifest.get("protocol_id") != R605_SINGLE_PROTOCOL_ID_V6
        or manifest.get("protocol_version") != R605_SINGLE_PROTOCOL_VERSION_V6
        or manifest.get("protocol_sha256") != sha256_bytes(protocol_bytes)
        or protocol_bytes != R605_PROTOCOL_V5_PATH.read_bytes()
        or manifest.get("guideline_id") != R605_SINGLE_GUIDELINE_ID_V6
        or manifest.get("guideline_version") != R605_SINGLE_GUIDELINE_VERSION_V6
        or manifest.get("guideline_sha256") != sha256_bytes(guideline_bytes)
        or guideline_bytes != R605_GUIDELINE_V4_PATH.read_bytes()
        or manifest.get("ai_prompt_template_id") != R605_AI_PROMPT_TEMPLATE_ID_V2
        or manifest.get("ai_prompt_template_version") != R605_AI_PROMPT_TEMPLATE_VERSION_V2
        or manifest.get("ai_prompt_template_sha256") != sha256_bytes(prompt_bytes)
        or prompt_bytes != R605_AI_PROMPT_TEMPLATE_V2_PATH.read_bytes()
        or manifest.get("gold_contract_id") != GOLD_CONTRACT_V2_ID
        or manifest.get("gold_contract_version") != GOLD_CONTRACT_V2_VERSION
        or manifest.get("gold_contract_sha256") != sha256_bytes(contract_bytes)
        or contract_bytes != r6_05_pilot.R605_GOLD_CONTRACT_V2_PATH.read_bytes()
        or manifest.get("ontology_id") != r6_05_pilot.R605_ONTOLOGY_ID
        or manifest.get("ontology_version") != r6_05_pilot.R605_ONTOLOGY_VERSION
        or manifest.get("ontology_sha256") != sha256_bytes(ontology_bytes)
        or ontology_bytes != DEFAULT_R3_ONTOLOGY_PATH.read_bytes()
    ):
        raise R605SingleAnnotatorV6Error("v6 policy/checksum bindings are inconsistent")
    _validate_protocol_v5(protocol_bytes)
    _validate_guideline_v4(guideline_bytes)
    _validate_prompt_template_v2(prompt_bytes)

    source_records = v5._read_jsonl(source_bytes, filename="v6 source_documents.jsonl")  # noqa: SLF001
    if len(source_records) != 104:
        raise R605SingleAnnotatorV6Error("v6 must contain exactly 104 source documents")
    source_by_id: dict[str, dict[str, Any]] = {}
    for record in source_records:
        source = v5.R605SourceIdentity.model_validate(record)
        if source.document_id in source_by_id:
            raise R605SingleAnnotatorV6Error("v6 source document IDs are duplicated")
        if sha256_bytes(source.source_text.encode("utf-8")) != source.source_sha256:
            raise R605SingleAnnotatorV6Error(f"v6 source checksum mismatch: {source.document_id}")
        source_by_id[source.document_id] = record

    registry = r6_05_pilot._read_jsonl(  # noqa: SLF001
        artifact_root / "source_registry.jsonl"
    )
    registry_ids = [item.get("document_id") for item in registry]
    family_counts = Counter(item.get("scenario_family_id") for item in registry)
    template_counts = Counter(item.get("authoring_template_id") for item in registry)
    family_templates: dict[str, set[str]] = {}
    template_families: dict[str, set[str]] = {}
    for item in registry:
        document_id = item.get("document_id")
        family_id = item.get("scenario_family_id")
        template_id = item.get("authoring_template_id")
        if (
            not isinstance(family_id, str)
            or not family_id
            or not isinstance(template_id, str)
            or not template_id
            or item.get("source_sha256") != source_by_id.get(document_id, {}).get("source_sha256")
            or item.get("dataset_id") != R605_SINGLE_DATASET_ID_V6
            or item.get("protocol_id") != R605_SINGLE_PROTOCOL_ID_V6
            or item.get("guideline_id") != R605_SINGLE_GUIDELINE_ID_V6
            or item.get("guideline_version") != R605_SINGLE_GUIDELINE_VERSION_V6
            or item.get("guideline_sha256") != manifest.get("guideline_sha256")
        ):
            raise R605SingleAnnotatorV6Error("v6 internal source registry binding is invalid")
        family_templates.setdefault(family_id, set()).add(template_id)
        template_families.setdefault(template_id, set()).add(family_id)
    if (
        len(registry) != 104
        or len(set(registry_ids)) != 104
        or set(registry_ids) != set(source_by_id)
        or len(family_counts) != 52
        or set(family_counts.values()) != {2}
        or len(template_counts) != 52
        or set(template_counts.values()) != {2}
        or any(len(ids) != 1 for ids in family_templates.values())
        or any(len(ids) != 1 for ids in template_families.values())
    ):
        raise R605SingleAnnotatorV6Error(
            "v6 source lineage does not retain the approved 52x2 layout"
        )

    packet_records = v5._read_jsonl(  # noqa: SLF001
        (artifact_root / "annotator_packet/documents.jsonl").read_bytes(),
        filename="v6 annotator packet documents.jsonl",
    )
    packet_keys = {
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
    packet_ids: set[str] = set()
    for packet in packet_records:
        r6_05_pilot._reject_forbidden_packet_keys(  # noqa: SLF001
            packet, location="v6 annotator packet"
        )
        document_id = packet.get("document_id")
        source = source_by_id.get(document_id)
        if (
            set(packet) != packet_keys
            or source is None
            or document_id in packet_ids
            or packet.get("source_text") != source.get("source_text")
            or packet.get("source_sha256") != source.get("source_sha256")
            or packet.get("ontology_id") != r6_05_pilot.R605_ONTOLOGY_ID
            or packet.get("ontology_version") != r6_05_pilot.R605_ONTOLOGY_VERSION
            or packet.get("guideline_id") != R605_SINGLE_GUIDELINE_ID_V6
            or packet.get("guideline_version") != R605_SINGLE_GUIDELINE_VERSION_V6
            or packet.get("protocol_id") != R605_SINGLE_PROTOCOL_ID_V6
            or packet.get("protocol_version") != R605_SINGLE_PROTOCOL_VERSION_V6
            or packet.get("blank_annotation_form") != _BLANK_FORM_V6
        ):
            raise R605SingleAnnotatorV6Error("v6 annotator packet is not exact and blank")
        packet_ids.add(document_id)
    if len(packet_records) != 104 or packet_ids != set(source_by_id):
        raise R605SingleAnnotatorV6Error("v6 packet must include each source once")
    blank_form = _strict_json_bytes(
        (artifact_root / "annotator_packet/blank_annotation_form.json").read_bytes(),
        filename="v6 blank annotation form",
    )
    if blank_form != _BLANK_FORM_V6:
        raise R605SingleAnnotatorV6Error("v6 blank annotation form contains values")
    review_state = _strict_json_bytes(
        (artifact_root / "review_state.json").read_bytes(), filename="v6 review state"
    )
    if review_state != _expected_review_state_v6():
        raise R605SingleAnnotatorV6Error("v6 review state counters must remain zero")

    return {
        "valid": True,
        "artifact_root": str(artifact_root),
        "artifact_version": "v6",
        "dataset_id": R605_SINGLE_DATASET_ID_V6,
        "source_document_count": 104,
        "scenario_family_count": 52,
        "authoring_template_count": 52,
        "protocol_id": R605_SINGLE_PROTOCOL_ID_V6,
        "protocol_sha256": sha256_bytes(protocol_bytes),
        "guideline_id": R605_SINGLE_GUIDELINE_ID_V6,
        "guideline_version": R605_SINGLE_GUIDELINE_VERSION_V6,
        "guideline_sha256": sha256_bytes(guideline_bytes),
        "ai_prompt_template_id": R605_AI_PROMPT_TEMPLATE_ID_V2,
        "ai_prompt_template_version": R605_AI_PROMPT_TEMPLATE_VERSION_V2,
        "ai_prompt_template_sha256": sha256_bytes(prompt_bytes),
        "gold_contract_id": GOLD_CONTRACT_V2_ID,
        "gold_contract_version": GOLD_CONTRACT_V2_VERSION,
        "gold_contract_sha256": sha256_bytes(contract_bytes),
        "ontology_sha256": sha256_bytes(ontology_bytes),
        "parent_manifest_sha256": sha256_bytes(parent_manifest_bytes),
        "source_documents_sha256": sha256_bytes(source_bytes),
        "manifest_entry_count": len(entries),
        "manifest_sha256": sha256_bytes(manifest_bytes),
        "human_reviewed": 0,
        "human_self_attestations": 0,
        "ai_assisted_documents": 0,
        "recorded_ai_proposals": 0,
        "adjudicated": 0,
        "eligible_gold": 0,
        "r7_final_test": "SEALED_NOT_ACCESSED",
    }


def load_r605_single_artifact_context_v6(
    artifact_root: Path = R605_V6_OUTPUT_ROOT,
    *,
    parent_artifact_root: Path | None = None,
    v4_artifact_root: Path | None = None,
    repository_root: Path,
) -> R605SingleArtifactContextV6:
    verification = verify_r605_single_annotator_artifacts_v6(
        artifact_root,
        parent_artifact_root=parent_artifact_root,
        v4_artifact_root=v4_artifact_root,
        repository_root=repository_root,
    )
    if verification.get("valid") is not True or verification.get("artifact_version") != "v6":
        raise R605SingleAnnotatorV6Error("v2 intake requires a verified v6 artifact")
    manifest_bytes = (artifact_root / "artifact_manifest.json").read_bytes()
    manifest = _strict_json_bytes(manifest_bytes, filename="v6 artifact manifest")
    source_bytes = (artifact_root / "source_documents.jsonl").read_bytes()
    source_records = v5._read_jsonl(source_bytes, filename="v6 source documents")  # noqa: SLF001
    sources = tuple(v5.R605SourceIdentity.model_validate(item) for item in source_records)
    protocol_bytes = (artifact_root / manifest["protocol_file"]).read_bytes()
    guideline_bytes = (artifact_root / manifest["guideline_file"]).read_bytes()
    prompt_bytes = (artifact_root / manifest["ai_prompt_template_file"]).read_bytes()
    ontology_bytes = (artifact_root / manifest["ontology_file"]).read_bytes()
    return R605SingleArtifactContextV6(
        artifact_root=artifact_root,
        artifact_version="v6",
        dataset_id=manifest["dataset_id"],
        artifact_manifest_sha256=sha256_bytes(manifest_bytes),
        protocol_id=manifest["protocol_id"],
        protocol_sha256=manifest["protocol_sha256"],
        protocol_bytes=protocol_bytes,
        guideline_id=manifest["guideline_id"],
        guideline_version=manifest["guideline_version"],
        guideline_sha256=manifest["guideline_sha256"],
        guideline_bytes=guideline_bytes,
        ai_prompt_template_id=manifest["ai_prompt_template_id"],
        ai_prompt_template_version=manifest["ai_prompt_template_version"],
        ai_prompt_template_sha256=manifest["ai_prompt_template_sha256"],
        ai_prompt_template_bytes=prompt_bytes,
        gold_contract_id=manifest["gold_contract_id"],
        gold_contract_version=manifest["gold_contract_version"],
        gold_contract_sha256=manifest["gold_contract_sha256"],
        ontology_id=manifest["ontology_id"],
        ontology_version=manifest["ontology_version"],
        ontology_sha256=manifest["ontology_sha256"],
        ontology_bytes=ontology_bytes,
        source_documents_bytes=source_bytes,
        source_documents=sources,
    )


def render_r605_ai_request_bytes_v2(
    context: R605SingleArtifactContextV6,
    document_id: str,
) -> bytes:
    """Render the only permitted AI prompt from exact v6 source/policy inputs."""

    source = next(
        (item for item in context.source_documents if item.document_id == document_id), None
    )
    if source is None:
        raise R605SingleAnnotatorV6Error("document ID is not present in the verified v6 artifact")
    try:
        template = context.ai_prompt_template_bytes.decode("utf-8")
        ontology_text = context.ontology_bytes.decode("utf-8")
        guideline_text = context.guideline_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise R605SingleAnnotatorV6Error("v6 request inputs must be UTF-8") from exc
    replacements = (
        ("{{ontology_yaml}}", ontology_text),
        ("{{guideline_markdown}}", guideline_text),
        ("{{source_text}}", source.source_text),
    )
    for marker, value in replacements:
        if template.count(marker) != 1:
            raise R605SingleAnnotatorV6Error(f"AI prompt template marker is not unique: {marker}")
        template = template.replace(marker, value, 1)
    return template.encode("utf-8")


def _normalize_proposal_payload(
    annotation_kind: str,
    payload: dict[str, Any],
    *,
    document_id: str,
) -> dict[str, Any]:
    if "provenance" in payload:
        raise R605SingleAnnotatorV6Error("AI proposal payload must not provide human provenance")
    model_type = _PROPOSAL_MODELS.get(annotation_kind)
    if model_type is None:
        raise R605SingleAnnotatorV6Error("AI proposal kind is unsupported")
    try:
        annotation = model_type.model_validate(payload)
    except ValidationError as exc:
        raise R605SingleAnnotatorV6Error("AI proposal payload is not a Gold v2 annotation") from exc
    if annotation.source_document_id != document_id:
        raise R605SingleAnnotatorV6Error("AI proposal payload refers to another document")
    if annotation.annotation_status != "complete" or annotation.review_status != "unreviewed":
        raise R605SingleAnnotatorV6Error("AI proposal payload must be complete and unreviewed")
    if annotation_kind == "entity":
        entity = annotation
        if (
            entity.concept_mapping is None
            or entity.concept_mapping.status != "not_assessed"
            or any(
                value is not None
                for value in (
                    entity.concept_mapping.concept_id,
                    entity.concept_mapping.ontology_id,
                    entity.concept_mapping.ontology_version,
                    entity.concept_mapping.provenance,
                )
            )
        ):
            raise R605SingleAnnotatorV6Error("AI entity proposal must keep mapping not_assessed")
    return annotation.model_dump(mode="json", exclude={"provenance"})


def _annotation_id(annotation_kind: str, annotation: Any) -> str:
    if annotation_kind == "evidence":
        return annotation.evidence_id
    return annotation.annotation_id


def _final_annotation_map(record: GoldRecordV2) -> dict[tuple[str, str], dict[str, Any]]:
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for kind, items in (
        ("entity", record.entities),
        ("relation", record.relations),
        ("evidence", record.evidence),
    ):
        for item in items:
            item_id = _annotation_id(kind, item)
            key = (kind, item_id)
            if key in result:
                continue
            result[key] = {
                "kind": kind,
                "payload": item.model_dump(mode="json", exclude={"provenance"}),
            }
    return result


def _provenance_errors_v6(
    provenance: AnnotationProvenance | None,
    *,
    annotator_id: str,
    guideline_version: str,
    location: str,
) -> list[str]:
    if provenance is None:
        return [f"{location}: human annotation provenance is required"]
    if (
        provenance.source_type != "human"
        or provenance.independence != "unknown"
        or provenance.annotator_id != annotator_id
        or provenance.guideline_version != guideline_version
        or provenance.review_status != "unreviewed"
        or provenance.reviewer_id is not None
        or provenance.adjudication_decision is not None
        or provenance.adjudicated_at is not None
        or provenance.annotated_at is None
    ):
        return [
            f"{location}: human provenance must remain unreviewed, non-independent, "
            "and non-adjudicated"
        ]
    return []


def _record_error(errors: list[str], message: str) -> None:
    errors.append(message)


def validate_single_annotator_submission_v2_bytes(
    raw_bytes: bytes,
    context: R605SingleArtifactContextV6,
) -> R605SingleAnnotatorValidationReportV2:
    """Validate one complete v2 submission and every raw AI provenance binding."""

    raw_sha256 = sha256_bytes(raw_bytes)
    try:
        payload = _strict_json_bytes(raw_bytes, filename="single-annotator submission v2")
        submission = R605SingleAnnotatorSubmissionV2.model_validate(payload)
    except (R605SingleAnnotatorV6Error, ValidationError) as exc:
        if isinstance(exc, ValidationError):
            errors = [
                "schema:"
                f"{'.'.join(str(part) for part in item.get('loc', ())) or '$'}:"
                f"{item.get('type', 'invalid')}"
                for item in exc.errors()
            ]
        else:
            errors = [f"json:{exc}"]
        return R605SingleAnnotatorValidationReportV2(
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
            self_attested_document_count=0,
            ai_assisted_document_count=0,
            proposal_count=0,
            errors=errors,
        )

    errors: list[str] = []
    expected_bindings = {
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
        "ai_prompt_template_id": (
            submission.ai_prompt_template_id,
            context.ai_prompt_template_id,
        ),
        "ai_prompt_template_version": (
            submission.ai_prompt_template_version,
            context.ai_prompt_template_version,
        ),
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
    for field, (actual, expected) in expected_bindings.items():
        if actual != expected:
            _record_error(errors, f"{field}: does not match verified v6 artifact")

    source_by_id = {source.document_id: source for source in context.source_documents}
    document_ids = [item.record.source_document_id for item in submission.records]
    counts = Counter(document_ids)
    duplicate_ids = sorted(document_id for document_id, count in counts.items() if count > 1)
    missing_ids = sorted(set(source_by_id) - set(document_ids))
    unknown_ids = sorted(set(document_ids) - set(source_by_id))
    if duplicate_ids:
        _record_error(errors, f"duplicate document IDs: {duplicate_ids}")
    if missing_ids:
        _record_error(errors, f"missing document IDs: {missing_ids}")
    if unknown_ids:
        _record_error(errors, f"unknown document IDs: {unknown_ids}")
    if submission.annotator_id.strip() != submission.annotator_id:
        _record_error(errors, "annotator_id must not contain leading/trailing whitespace")

    gold_validator = GoldDatasetValidator(load_r3_ontology())
    request_hashes: dict[str, str] = {}
    response_hashes: dict[str, str] = {}
    ai_document_count = 0
    proposal_count = 0
    for record_index, item in enumerate(submission.records):
        record = item.record
        attestation = item.human_attestation
        ai = item.ai_assistance
        document_id = record.source_document_id
        location = f"records[{record_index}]"
        source = source_by_id.get(document_id)
        if source is not None:
            if (
                record.source_document.document_id != document_id
                or record.source_document.source_sha256 != source.source_sha256
                or record.source_document.source_text != source.source_text
                or record.source_document.source_text_reference is not None
            ):
                _record_error(errors, f"{location}: source identity/text differs from v6 artifact")
            if attestation.source_sha256 != source.source_sha256:
                _record_error(errors, f"{location}.human_attestation: source checksum differs")
        if attestation.annotator_id != submission.annotator_id:
            _record_error(errors, f"{location}.human_attestation: annotator ID mismatch")
        if record.eligibility is not None:
            _record_error(errors, f"{location}: initial input cannot set Gold eligibility")
        if record.lineage_parent_id is not None or record.lineage_parent_dataset_id is not None:
            _record_error(errors, f"{location}: source lineage is prohibited in submission")
        if record.annotation_status != "complete":
            _record_error(errors, f"{location}: signed final record must be complete")

        expected_signoff_ids = {
            "entity_annotation_ids": [entity.annotation_id for entity in record.entities],
            "relation_annotation_ids": [relation.annotation_id for relation in record.relations],
            "evidence_ids": [evidence.evidence_id for evidence in record.evidence],
        }
        for field, final_ids in expected_signoff_ids.items():
            listed_ids = getattr(attestation, field)
            if len(set(listed_ids)) != len(listed_ids) or set(listed_ids) != set(final_ids):
                _record_error(
                    errors,
                    f"{location}.human_attestation.{field}: must include every final item once",
                )

        provenance_items: list[tuple[str, AnnotationProvenance | None]] = [
            ("record.gold_provenance", record.gold_provenance),
            *(
                (f"record.entities[{index}].provenance", entity.provenance)
                for index, entity in enumerate(record.entities)
            ),
            *(
                (f"record.relations[{index}].provenance", relation.provenance)
                for index, relation in enumerate(record.relations)
            ),
            *(
                (f"record.evidence[{index}].provenance", evidence.provenance)
                for index, evidence in enumerate(record.evidence)
            ),
        ]
        for relative_location, provenance in provenance_items:
            errors.extend(
                _provenance_errors_v6(
                    provenance,
                    annotator_id=submission.annotator_id,
                    guideline_version=R605_SINGLE_GUIDELINE_VERSION_V6,
                    location=f"{location}.{relative_location}",
                )
            )
        for group_name, group in (
            ("entities", record.entities),
            ("relations", record.relations),
            ("evidence", record.evidence),
        ):
            for annotation_index, annotation in enumerate(group):
                if (
                    annotation.annotation_status != "complete"
                    or annotation.review_status != "unreviewed"
                ):
                    _record_error(
                        errors,
                        f"{location}.record.{group_name}[{annotation_index}]: must remain "
                        "complete and unreviewed",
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
                _record_error(
                    errors,
                    f"{location}.record.entities[{entity_index}]: mapping must be not_assessed",
                )

        if ai.used:
            ai_document_count += 1
            proposal_count += len(ai.proposals)
            if ai.prompt_template_sha256 != context.ai_prompt_template_sha256:
                _record_error(errors, f"{location}.ai_assistance: prompt template mismatch")
            if source is not None:
                request_bytes = _decode_b64(
                    ai.request_bytes_b64 or "", field_name="request_bytes_b64"
                )
                if request_bytes != render_r605_ai_request_bytes_v2(context, document_id):
                    _record_error(
                        errors,
                        f"{location}.ai_assistance: raw request contains inputs outside the "
                        "approved source/ontology/guideline/template rendering",
                    )
            finals = _final_annotation_map(record)
            for proposal in ai.proposals:
                try:
                    proposal_normalized = _normalize_proposal_payload(
                        proposal.annotation_kind,
                        proposal.proposal_payload,
                        document_id=document_id,
                    )
                except R605SingleAnnotatorV6Error as exc:
                    _record_error(errors, f"{location}.ai_assistance: {exc}")
                    continue
                if proposal.decision == "reject":
                    if proposal.final_annotation_id is not None:
                        _record_error(
                            errors,
                            f"{location}.ai_assistance: rejected proposal has final ID",
                        )
                    continue
                final = finals.get((proposal.annotation_kind, proposal.final_annotation_id or ""))
                if final is None:
                    _record_error(
                        errors,
                        f"{location}.ai_assistance: decision must point to a same-kind final item",
                    )
                    continue
                is_same_payload = canonical_proposal_payload_bytes(
                    proposal_normalized
                ) == canonical_proposal_payload_bytes(final["payload"])
                if proposal.decision == "accept" and not is_same_payload:
                    _record_error(
                        errors,
                        f"{location}.ai_assistance: accept does not match final annotation payload",
                    )
                if proposal.decision == "edit" and is_same_payload:
                    _record_error(
                        errors,
                        f"{location}.ai_assistance: edit must differ from proposal payload",
                    )

        gold_result = gold_validator.validate_record(record)
        errors.extend(
            f"{location}.gold:{diagnostic.code}:{diagnostic.location or '$'}"
            for diagnostic in gold_result.errors
        )
        if ai.used:
            request_hashes[document_id] = ai.request_sha256 or ""
            response_hashes[document_id] = ai.response_sha256 or ""

    return R605SingleAnnotatorValidationReportV2(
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
        self_attested_document_count=sum(
            item.human_attestation.self_attested for item in submission.records
        ),
        ai_assisted_document_count=ai_document_count,
        proposal_count=proposal_count,
        request_sha256_by_document=request_hashes,
        response_sha256_by_document=response_hashes,
        missing_document_ids=missing_ids,
        duplicate_document_ids=duplicate_ids,
        errors=errors,
    )


def read_r605_single_annotator_status_v6(
    artifact_root: Path = R605_V6_OUTPUT_ROOT,
    *,
    parent_artifact_root: Path | None = None,
    v4_artifact_root: Path | None = None,
    repository_root: Path,
) -> dict[str, Any]:
    verification = verify_r605_single_annotator_artifacts_v6(
        artifact_root,
        parent_artifact_root=parent_artifact_root,
        v4_artifact_root=v4_artifact_root,
        repository_root=repository_root,
    )
    return {
        "status_scope": "prepared_artifact_only_no_submissions_stored",
        "artifact_version": verification["artifact_version"],
        "source_document_count": verification["source_document_count"],
        "human_reviewed": verification["human_reviewed"],
        "human_self_attestations": verification["human_self_attestations"],
        "ai_assisted_documents": verification["ai_assisted_documents"],
        "recorded_ai_proposals": verification["recorded_ai_proposals"],
        "adjudicated": verification["adjudicated"],
        "eligible_gold": verification["eligible_gold"],
        "independence_status": "NOT_ESTABLISHED_SINGLE_ANNOTATOR",
        "inter_annotator_agreement": "NOT_ESTIMABLE",
        "expert_validation": "NOT_ESTABLISHED",
        "cryptographic_identity_authentication": "NOT_PROVIDED",
        "r7_final_test": verification["r7_final_test"],
    }


__all__ = [
    "R605_AI_PROMPT_TEMPLATE_V2_PATH",
    "R605_GUIDELINE_V4_PATH",
    "R605_PROTOCOL_V5_PATH",
    "R605_SINGLE_SUBMISSION_FORMAT_ID_V2",
    "R605_SINGLE_SUBMISSION_FORMAT_VERSION_V2",
    "R605_V6_OUTPUT_ROOT",
    "R605AIAssistanceProvenanceV2",
    "R605AIProposalDecisionV2",
    "R605HumanSelfAttestationV2",
    "R605SingleAnnotatorSubmissionV2",
    "R605SingleAnnotatorValidationReportV2",
    "R605SingleAnnotatorV6Error",
    "build_ai_assistance_provenance_v2",
    "canonical_proposal_payload_bytes",
    "load_r605_single_artifact_context_v6",
    "prepare_r605_single_annotator_artifacts_v6",
    "read_r605_single_annotator_status_v6",
    "render_r605_ai_request_bytes_v2",
    "sha256_bytes",
    "validate_single_annotator_submission_v2_bytes",
    "verify_r605_single_annotator_artifacts_v6",
]
