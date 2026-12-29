"""R6-05C protocol v6 and immutable artifact v7 for the synthetic pilot."""

from __future__ import annotations

import copy
import shutil
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from medtext2kg.datasets import r6_05_pilot
from medtext2kg.datasets import r6_05_single_annotator as v5
from medtext2kg.datasets import r6_05_single_annotator_v6 as v6
from medtext2kg.evaluation.gold_contract import GOLD_CONTRACT_V2_ID, GOLD_CONTRACT_V2_VERSION
from medtext2kg.evaluation.gold_validator import GoldDatasetValidator
from medtext2kg.ontology.r3_schema import load_r3_ontology

R605_V7_ARTIFACT_VERSION = "v7"
R605_V7_DATASET_ID = "r6_05_single_annotator_ai_assisted_v7"
R605_V7_PROTOCOL_ID = "r6_05_single_annotator_ai_assisted_protocol_v6"
R605_V7_PROTOCOL_VERSION = "6.0.0"
R605_V7_GUIDELINE_ID = "r6_05_single_annotator_ai_assisted_guideline_v5"
R605_V7_GUIDELINE_VERSION = "v5"
R605_V7_ANNOTATOR_ID = "HuaNgocThinh"
R605_V7_MANIFEST_VERSION = "r6_05_single_annotator_ai_assisted_package_manifest_v7"
R605_V7_OUTPUT_ROOT = v6.R605_V6_OUTPUT_ROOT.with_name(
    "r6-05-pilot-annotation-preparation-v7"
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
R605_PROTOCOL_V6_PATH = (
    _REPOSITORY_ROOT
    / "configs"
    / "evaluation"
    / "r6_05_single_annotator_ai_assisted_protocol_v6.yaml"
)
R605_GUIDELINE_V5_PATH = (
    _REPOSITORY_ROOT
    / "configs"
    / "benchmarks"
    / "r6_05_single_annotator_ai_assisted_guideline_v5.md"
)

_BLANK_FORM_V7 = copy.deepcopy(v6._BLANK_FORM_V6)  # noqa: SLF001
_BLANK_FORM_V7["human_attestation"].update(
    {
        "self_attested": False,
        "attested_at": None,
        "attestation_type": "self_declared",
        "annotator_id": R605_V7_ANNOTATOR_ID,
    }
)


class R605SingleAnnotatorV7Error(ValueError):
    """Artifact v7, protocol v6, or output-safety validation error."""


class R605SingleArtifactContextV7(BaseModel):
    """Verified artifact bytes used by the approved request renderer."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    artifact_root: Path
    artifact_version: Literal["v7"]
    dataset_id: str
    artifact_manifest_sha256: str
    protocol_id: str
    protocol_sha256: str
    protocol_bytes: bytes
    guideline_id: str
    guideline_version: str
    guideline_sha256: str
    guideline_bytes: bytes
    guideline_bytes: bytes
    ai_prompt_template_id: str
    ai_prompt_template_version: str
    ai_prompt_template_sha256: str
    gold_contract_id: str
    gold_contract_version: str
    gold_contract_sha256: str
    ontology_id: str
    ontology_version: str
    ontology_sha256: str
    source_documents: tuple[v5.R605SourceIdentity, ...]
    ontology_path: Path
    ontology_bytes: bytes
    ai_prompt_template_bytes: bytes


class R605SingleAnnotatorSubmissionV2V7(v6.R605SingleAnnotatorSubmissionV2):
    """Existing submission v2 envelope bound to immutable artifact v7."""

    artifact_version: Literal["v7"]


def _canonical_json_bytes(payload: Any) -> bytes:
    return v6._canonical_json_bytes(payload)  # noqa: SLF001


def _jsonl_bytes(records: list[dict[str, Any]]) -> bytes:
    return v6._jsonl_bytes(records)


def _artifact_entries(files: dict[str, bytes]) -> list[dict[str, Any]]:
    return [
        {
            "relative_path": relative_path,
            "size_bytes": len(payload),
            "sha256": v6.sha256_bytes(payload),
            "required": True,
            "producer": "r6_05_single_annotator_preparation_v7",
        }
        for relative_path, payload in sorted(files.items())
    ]


def _expected_review_state_v7() -> dict[str, Any]:
    return {
        "workflow_id": "r6_05_single_annotator_ai_assisted",
        "protocol_id": R605_V7_PROTOCOL_ID,
        "guideline_id": R605_V7_GUIDELINE_ID,
        "pilot_permission": "OPEN_SYNTHETIC_ONLY",
        "annotator_assignment": R605_V7_ANNOTATOR_ID,
        "human_reviewed": 0,
        "human_self_attestations": 0,
        "annotation_submissions": 0,
        "ai_assisted_documents": 0,
        "recorded_ai_proposals": 0,
        "accepted_ai_proposals": 0,
        "edited_ai_proposals": 0,
        "rejected_ai_proposals": 0,
        "adjudicated": 0,
        "eligible_gold": 0,
        "independence_status": "NOT_ESTABLISHED_SINGLE_ANNOTATOR",
        "inter_annotator_agreement": "NOT_ESTIMABLE",
        "expert_validation": "NOT_ESTABLISHED",
        "cryptographic_identity_authentication": "NOT_PROVIDED",
        "project_model_inference": "PROHIBITED",
        "model_runtime_for_artifact_preparation": "NOT_EXECUTED",
        "r7_final_test": "SEALED_NOT_ACCESSED",
    }


def _validate_protocol_v6(protocol_bytes: bytes) -> dict[str, Any]:
    try:
        protocol = yaml.safe_load(protocol_bytes)
    except yaml.YAMLError as exc:
        raise R605SingleAnnotatorV7Error(f"protocol v6 YAML is malformed: {exc}") from exc
    if not isinstance(protocol, dict):
        raise R605SingleAnnotatorV7Error("protocol v6 must be a YAML object")
    scope = protocol.get("scope")
    ontology = protocol.get("ontology")
    request = protocol.get("ai_request")
    workflow = protocol.get("annotation_workflow")
    execution = protocol.get("execution")
    gold = protocol.get("gold_contract")
    planning = protocol.get("sample_size_planning")
    sections = (scope, ontology, request, workflow, execution, gold, planning)
    if not all(isinstance(value, dict) for value in sections):
        raise R605SingleAnnotatorV7Error("protocol v6 has malformed top-level sections")
    attestation = workflow.get("human_attestation")
    annotator = workflow.get("annotator")
    provenance = workflow.get("ai_provenance")
    if not all(isinstance(value, dict) for value in (attestation, annotator, provenance)):
        raise R605SingleAnnotatorV7Error("protocol v6 has malformed workflow sections")
    required_exclusions = {
        "Teacher or Student predictions",
        "candidate references or candidate graphs",
        "retrieved context",
        "condition labels",
        "evaluation outputs or evaluator results",
    }
    exclusions = request.get("do_not_include")
    if not isinstance(exclusions, list) or not all(
        isinstance(item, str) for item in exclusions
    ):
        raise R605SingleAnnotatorV7Error(
            "protocol v6 AI request exclusions must be a list of strings"
        )
    if (
        protocol.get("protocol_id") != R605_V7_PROTOCOL_ID
        or protocol.get("protocol_version") != R605_V7_PROTOCOL_VERSION
        or protocol.get("status")
        != "APPROVED_FOR_SYNTHETIC_ANNOTATION_PILOT_MODEL_RESEARCH_AND_R7_BLOCKED"
        or scope.get("population") != "existing_synthetic_only"
        or scope.get("parent_source_artifact_version") != "v6"
        or scope.get("planned_source_units") != 104
        or scope.get("source_additions") != "prohibited"
        or scope.get("source_text_changes") != "prohibited"
        or scope.get("source_family_grouping_required") is not True
        or scope.get("scenario_family_count") != 52
        or scope.get("source_documents_per_scenario_family") != 2
        or scope.get("authoring_template_count") != 52
        or scope.get("source_documents_per_authoring_template") != 2
        or scope.get("claims") != "descriptive_only"
        or scope.get("clinical_population_generalization") != "prohibited"
        or protocol.get("conditions") != ["B0", "B1", "C0", "C1"]
        or ontology.get("id") != r6_05_pilot.R605_ONTOLOGY_ID
        or ontology.get("version") != r6_05_pilot.R605_ONTOLOGY_VERSION
        or ontology.get("entity_types")
        != ["Patient", "Disease", "Drug", "Symptom", "Test"]
        or ontology.get("relation_types")
        != ["HAS_DISEASE", "HAS_SYMPTOM", "TAKES", "TREATS", "UNDERWENT_TEST", "INDICATES"]
        or request.get("exact_inputs")
        != [
            "exact source document text",
            "R3 ontology v3.0.0",
            "this workflow's guideline v5",
            "the bound prompt template v2",
        ]
        or set(exclusions) != required_exclusions
        or request.get("provider_calls_during_artifact_preparation") != "prohibited"
        or workflow.get("human_annotators_per_document") != 1
        or workflow.get("human_decision_owner") is not True
        or annotator.get("stable_id") != R605_V7_ANNOTATOR_ID
            or annotator.get("id_status") != "self_declared"
        or attestation.get("attestation_type") != "self_declared"
        or attestation.get("cryptographic_identity_authentication") != "not_provided"
        or attestation.get("digital_signature") != "not_provided"
        or workflow.get("ai_role") != "proposal_only"
        or workflow.get("ai_proposal_assistance") != "permitted_for_existing_synthetic_sources"
        or workflow.get("human_may_accept_edit_or_reject_each_proposal") is not True
        or workflow.get("ai_output_auto_acceptance") != "prohibited"
        or workflow.get("ai_is_second_annotator") is not False
        or workflow.get("ai_is_adjudicator") is not False
        or workflow.get("ai_is_human_reviewer") is not False
        or workflow.get("independent_double_annotation") != "not_performed"
        or workflow.get("adjudication") != "not_performed"
        or workflow.get("eligible_gold") is not False
        or provenance.get("raw_request_bytes_required") is not True
        or provenance.get("raw_response_bytes_required") is not True
        or provenance.get("proposal_payload_required") is not True
        or gold.get("id") != GOLD_CONTRACT_V2_ID
        or gold.get("version") != GOLD_CONTRACT_V2_VERSION
        or gold.get("concept_mapping_status") != "not_assessed"
        or gold.get("concept_mapping_accuracy_claim") is not False
        or planning.get("approved_sensitivity_scenario") != "d_0_30"
        or planning.get("alpha_two_sided") != 0.05
        or planning.get("power") != 0.80
        or planning.get("planning_cluster_size") != 2
        or planning.get("planning_icc") != 0.05
        or planning.get("planned_attrition") != 0.10
        or planning.get("target_source_units_to_collect") != 104
        or execution.get("synthetic_human_annotation_pilot") != "authorized"
        or execution.get("synthetic_ai_proposal_assistance") != "authorized"
        or execution.get("project_model_inference") != "prohibited"
        or execution.get("clinical_text_inference") != "prohibited"
        or execution.get("training") != "prohibited"
        or execution.get("gpu") != "prohibited"
        or execution.get("calibration") != "prohibited"
        or execution.get("ablation") != "prohibited"
        or execution.get("evaluator_replay") != "prohibited"
        or execution.get("model_runtime_for_artifact_preparation") != "NOT_EXECUTED"
        or execution.get("r7_final_test") != "SEALED"
        or execution.get("r7_access") != "prohibited"
    ):
        raise R605SingleAnnotatorV7Error("protocol v6 does not match the approved pilot policy")
    return protocol


def _validate_guideline_v5(guideline_bytes: bytes) -> None:
    try:
        text = guideline_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise R605SingleAnnotatorV7Error("guideline v5 must be UTF-8") from exc
    required = (
        "R6-05C Single-Annotator AI-Assisted Pilot Guideline v5",
        R605_V7_PROTOCOL_ID,
        f"`{R605_V7_ANNOTATOR_ID}`",
        "self-declared ID and attestation do not authenticate identity cryptographically",
        "AI proposal assistance is permitted",
        "Teacher or Student predictions",
        "candidate references",
        "retrieved context",
        "condition labels",
        "evaluation output",
        "not_assessed",
        "R7 remains sealed.",
    )
    if any(phrase not in text for phrase in required):
        raise R605SingleAnnotatorV7Error("guideline v5 is missing an approved pilot constraint")


def prepare_r605_single_annotator_artifacts_v7(
    *,
    output_root: Path | None = None,
    v6_artifact_root: Path | None = None,
    v5_artifact_root: Path | None = None,
    v4_artifact_root: Path | None = None,
    repository_root: Path,
) -> dict[str, Any]:
    """Create immutable v7 from v6, leaving all prior artifact roots untouched."""

    output_root = output_root or R605_V7_OUTPUT_ROOT
    v6_artifact_root = v6_artifact_root or v6.R605_V6_OUTPUT_ROOT
    v5_artifact_root = v5_artifact_root or v5.R605_V5_OUTPUT_ROOT
    v4_artifact_root = v4_artifact_root or r6_05_pilot.R605_V4_OUTPUT_ROOT
    r6_05_pilot._assert_safe_output_root(  # noqa: SLF001
        output_root,
        repository_root,
        approved_root=R605_V7_OUTPUT_ROOT,
    )
    parent_result = v6.verify_r605_single_annotator_artifacts_v6(
        v6_artifact_root,
        parent_artifact_root=v5_artifact_root,
        v4_artifact_root=v4_artifact_root,
        repository_root=repository_root,
    )
    if parent_result.get("valid") is not True or parent_result.get("artifact_version") != "v6":
        raise R605SingleAnnotatorV7Error("v7 preparation requires a verified v6 parent artifact")

    try:
        parent_manifest_bytes = (v6_artifact_root / "artifact_manifest.json").read_bytes()
        parent_manifest = v6._strict_json_bytes(  # noqa: SLF001
            parent_manifest_bytes, filename="v6 artifact manifest"
        )
        source_bytes = (v6_artifact_root / "source_documents.jsonl").read_bytes()
        registry = r6_05_pilot._read_jsonl(v6_artifact_root / "source_registry.jsonl")  # noqa: SLF001
        coverage_bytes = (v6_artifact_root / "schema_coverage_summary.json").read_bytes()
        leakage_bytes = (v6_artifact_root / "leakage_audit.json").read_bytes()
        protocol_bytes = R605_PROTOCOL_V6_PATH.read_bytes()
        guideline_bytes = R605_GUIDELINE_V5_PATH.read_bytes()
        parent_contract_bytes = (
            v6_artifact_root / parent_manifest["gold_contract_file"]
        ).read_bytes()
        parent_ontology_bytes = (v6_artifact_root / parent_manifest["ontology_file"]).read_bytes()
        parent_prompt_bytes = (
            v6_artifact_root / parent_manifest["ai_prompt_template_file"]
        ).read_bytes()
        parent_schema_bytes = (v6_artifact_root / "submission_schema.json").read_bytes()
    except (KeyError, OSError, TypeError) as exc:
        raise R605SingleAnnotatorV7Error(f"could not read a verified v6 input: {exc}") from exc

    _validate_protocol_v6(protocol_bytes)
    _validate_guideline_v5(guideline_bytes)
    v6._validate_prompt_template_v2(parent_prompt_bytes)  # noqa: SLF001
    sources = v5._read_jsonl(source_bytes, filename="v6 source_documents.jsonl")  # noqa: SLF001
    if len(sources) != 104 or len({item.get("document_id") for item in sources}) != 104:
        raise R605SingleAnnotatorV7Error("v6 parent must contain 104 unique source documents")
    source_sha_by_id = {item["document_id"]: item["source_sha256"] for item in sources}
    guideline_sha256 = v6.sha256_bytes(guideline_bytes)
    updated_registry = [
        {
            **item,
            "dataset_id": R605_V7_DATASET_ID,
            "protocol_id": R605_V7_PROTOCOL_ID,
            "guideline_id": R605_V7_GUIDELINE_ID,
            "guideline_version": R605_V7_GUIDELINE_VERSION,
            "guideline_sha256": guideline_sha256,
            "lifecycle": "PENDING_SINGLE_ANNOTATOR_AI_ASSISTED_HUMAN_REVIEW",
        }
        for item in registry
    ]
    family_counts = Counter(item.get("scenario_family_id") for item in updated_registry)
    template_counts = Counter(item.get("authoring_template_id") for item in updated_registry)
    if (
        len(updated_registry) != 104
        or len({item.get("document_id") for item in updated_registry}) != 104
        or len(family_counts) != 52
        or set(family_counts.values()) != {2}
        or len(template_counts) != 52
        or set(template_counts.values()) != {2}
        or any(
            item.get("source_sha256") != source_sha_by_id.get(item.get("document_id"))
            for item in updated_registry
        )
    ):
        raise R605SingleAnnotatorV7Error("v6 lineage/source registry is not the approved 52x2 set")

    packet_rows = [
        {
            "document_id": record["document_id"],
            "source_sha256": record["source_sha256"],
            "source_text": record["source_text"],
            "ontology_id": r6_05_pilot.R605_ONTOLOGY_ID,
            "ontology_version": r6_05_pilot.R605_ONTOLOGY_VERSION,
            "guideline_id": R605_V7_GUIDELINE_ID,
            "guideline_version": R605_V7_GUIDELINE_VERSION,
            "protocol_id": R605_V7_PROTOCOL_ID,
            "protocol_version": R605_V7_PROTOCOL_VERSION,
            "blank_annotation_form": _BLANK_FORM_V7,
        }
        for record in sources
    ]
    files: dict[str, bytes] = {
        "source_documents.jsonl": source_bytes,
        "source_registry.jsonl": _jsonl_bytes(updated_registry),
        "schema_coverage_summary.json": coverage_bytes,
        "leakage_audit.json": leakage_bytes,
        "review_state.json": _canonical_json_bytes(_expected_review_state_v7()),
        f"protocol/{R605_PROTOCOL_V6_PATH.name}": protocol_bytes,
        f"gold_contract/{r6_05_pilot.R605_GOLD_CONTRACT_V2_PATH.name}": parent_contract_bytes,
        f"ontology/{r6_05_pilot.R605_ONTOLOGY_PATH.name}": parent_ontology_bytes,
        "annotator_packet/documents.jsonl": _jsonl_bytes(packet_rows),
        "annotator_packet/blank_annotation_form.json": _canonical_json_bytes(_BLANK_FORM_V7),
        "annotator_packet/annotation_guideline.md": guideline_bytes,
        f"ai_assistance/{v6.R605_AI_PROMPT_TEMPLATE_V2_PATH.name}": parent_prompt_bytes,
        "submission_schema.json": parent_schema_bytes,
    }
    manifest = {
        "manifest_version": R605_V7_MANIFEST_VERSION,
        "dataset_id": R605_V7_DATASET_ID,
        "artifact_version": R605_V7_ARTIFACT_VERSION,
        "parent_artifact_version": "v6",
        "parent_manifest_sha256": v6.sha256_bytes(parent_manifest_bytes),
        "source_documents_sha256": v6.sha256_bytes(source_bytes),
        "source_document_count": 104,
        "scenario_family_count": 52,
        "authoring_template_count": 52,
        "protocol_id": R605_V7_PROTOCOL_ID,
        "protocol_version": R605_V7_PROTOCOL_VERSION,
        "protocol_file": f"protocol/{R605_PROTOCOL_V6_PATH.name}",
        "protocol_sha256": v6.sha256_bytes(protocol_bytes),
        "guideline_id": R605_V7_GUIDELINE_ID,
        "guideline_version": R605_V7_GUIDELINE_VERSION,
        "guideline_file": "annotator_packet/annotation_guideline.md",
        "guideline_sha256": guideline_sha256,
        "ai_prompt_template_id": v6.R605_AI_PROMPT_TEMPLATE_ID_V2,
        "ai_prompt_template_version": v6.R605_AI_PROMPT_TEMPLATE_VERSION_V2,
        "ai_prompt_template_file": f"ai_assistance/{v6.R605_AI_PROMPT_TEMPLATE_V2_PATH.name}",
        "ai_prompt_template_sha256": v6.sha256_bytes(parent_prompt_bytes),
        "annotator_id": R605_V7_ANNOTATOR_ID,
        "annotator_id_status": "owner_declared_self_declared_not_cryptographically_authenticated",
        "gold_contract_id": GOLD_CONTRACT_V2_ID,
        "gold_contract_version": GOLD_CONTRACT_V2_VERSION,
        "gold_contract_file": f"gold_contract/{r6_05_pilot.R605_GOLD_CONTRACT_V2_PATH.name}",
        "gold_contract_sha256": v6.sha256_bytes(parent_contract_bytes),
        "ontology_id": r6_05_pilot.R605_ONTOLOGY_ID,
        "ontology_version": r6_05_pilot.R605_ONTOLOGY_VERSION,
        "ontology_file": f"ontology/{r6_05_pilot.R605_ONTOLOGY_PATH.name}",
        "ontology_sha256": v6.sha256_bytes(parent_ontology_bytes),
        "submission_schema_sha256": v6.sha256_bytes(parent_schema_bytes),
        "workflow_id": "r6_05_single_annotator_ai_assisted",
        "pilot_permission": "OPEN_SYNTHETIC_ONLY",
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
        result = verify_r605_single_annotator_artifacts_v7(
            staging_root,
            v6_artifact_root=v6_artifact_root,
            v5_artifact_root=v5_artifact_root,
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


def verify_r605_single_annotator_artifacts_v7(
    artifact_root: Path = R605_V7_OUTPUT_ROOT,
    *,
    v6_artifact_root: Path | None = None,
    v5_artifact_root: Path | None = None,
    v4_artifact_root: Path | None = None,
    repository_root: Path,
) -> dict[str, Any]:
    """Verify v7 payloads, protocol permission, lineage, and v6 source identity."""

    v6_artifact_root = v6_artifact_root or v6.R605_V6_OUTPUT_ROOT
    v5_artifact_root = v5_artifact_root or v5.R605_V5_OUTPUT_ROOT
    v4_artifact_root = v4_artifact_root or r6_05_pilot.R605_V4_OUTPUT_ROOT
    if not artifact_root.is_dir():
        raise R605SingleAnnotatorV7Error(f"v7 artifact root is unavailable: {artifact_root}")
    try:
        v6._reject_symlink_path(artifact_root)  # noqa: SLF001
        manifest_path = artifact_root / "artifact_manifest.json"
        manifest_bytes = manifest_path.read_bytes()
    except OSError as exc:
        raise R605SingleAnnotatorV7Error(f"could not read v7 manifest: {exc}") from exc
    manifest = v6._strict_json_bytes(manifest_bytes, filename="v7 artifact manifest")  # noqa: SLF001
    if not isinstance(manifest, dict) or not isinstance(manifest.get("entries"), list):
        raise R605SingleAnnotatorV7Error("v7 manifest must have object identity and entries")
    entry_by_path: dict[str, dict[str, Any]] = {}
    for entry in manifest["entries"]:
        if not isinstance(entry, dict):
            raise R605SingleAnnotatorV7Error("v7 manifest entry must be an object")
        relative_path = entry.get("relative_path")
        if not isinstance(relative_path, str) or relative_path in entry_by_path:
            raise R605SingleAnnotatorV7Error("v7 manifest has missing or duplicate file paths")
        pure_path = PurePosixPath(relative_path)
        if pure_path.is_absolute() or ".." in pure_path.parts or "\\" in relative_path:
            raise R605SingleAnnotatorV7Error("v7 manifest contains an unsafe relative path")
        entry_by_path[relative_path] = entry
    actual_paths: set[str] = set()
    for path in artifact_root.rglob("*"):
        if path.is_symlink():
            raise R605SingleAnnotatorV7Error(f"v7 artifact contains a symlink: {path}")
        if path.is_file() and path != manifest_path:
            actual_paths.add(path.relative_to(artifact_root).as_posix())
    expected_paths = {
        "source_documents.jsonl",
        "source_registry.jsonl",
        "schema_coverage_summary.json",
        "leakage_audit.json",
        "review_state.json",
        f"protocol/{R605_PROTOCOL_V6_PATH.name}",
        f"gold_contract/{r6_05_pilot.R605_GOLD_CONTRACT_V2_PATH.name}",
        f"ontology/{r6_05_pilot.R605_ONTOLOGY_PATH.name}",
        "annotator_packet/documents.jsonl",
        "annotator_packet/blank_annotation_form.json",
        "annotator_packet/annotation_guideline.md",
        f"ai_assistance/{v6.R605_AI_PROMPT_TEMPLATE_V2_PATH.name}",
        "submission_schema.json",
    }
    if actual_paths != expected_paths or set(entry_by_path) != expected_paths:
        raise R605SingleAnnotatorV7Error("v7 package file set differs from its approved file set")
    for relative_path, entry in entry_by_path.items():
        payload = (artifact_root / PurePosixPath(relative_path)).read_bytes()
        if entry.get("size_bytes") != len(payload) or entry.get("sha256") != v6.sha256_bytes(
            payload
        ):
            raise R605SingleAnnotatorV7Error(f"v7 payload checksum mismatch: {relative_path}")

    expected_files = {
        "protocol_file": f"protocol/{R605_PROTOCOL_V6_PATH.name}",
        "guideline_file": "annotator_packet/annotation_guideline.md",
        "ai_prompt_template_file": f"ai_assistance/{v6.R605_AI_PROMPT_TEMPLATE_V2_PATH.name}",
        "gold_contract_file": f"gold_contract/{r6_05_pilot.R605_GOLD_CONTRACT_V2_PATH.name}",
        "ontology_file": f"ontology/{r6_05_pilot.R605_ONTOLOGY_PATH.name}",
    }
    if any(manifest.get(key) != value for key, value in expected_files.items()):
        raise R605SingleAnnotatorV7Error("v7 manifest has an unsupported policy path")
    if (
        manifest.get("manifest_version") != R605_V7_MANIFEST_VERSION
        or manifest.get("dataset_id") != R605_V7_DATASET_ID
        or manifest.get("artifact_version") != "v7"
        or manifest.get("parent_artifact_version") != "v6"
        or manifest.get("workflow_id") != "r6_05_single_annotator_ai_assisted"
        or manifest.get("root_mode") != "relative_paths_only"
        or manifest.get("pilot_permission") != "OPEN_SYNTHETIC_ONLY"
        or manifest.get("annotator_id") != R605_V7_ANNOTATOR_ID
        or manifest.get("annotator_id_status")
        != "owner_declared_self_declared_not_cryptographically_authenticated"
        or manifest.get("source_document_count") != 104
        or manifest.get("scenario_family_count") != 52
        or manifest.get("authoring_template_count") != 52
    ):
        raise R605SingleAnnotatorV7Error("v7 manifest identity, permission, or counts are invalid")

    parent_result = v6.verify_r605_single_annotator_artifacts_v6(
        v6_artifact_root,
        parent_artifact_root=v5_artifact_root,
        v4_artifact_root=v4_artifact_root,
        repository_root=repository_root,
    )
    if parent_result.get("valid") is not True or parent_result.get("artifact_version") != "v6":
        raise R605SingleAnnotatorV7Error("v7 parent is not a verified v6 artifact")
    parent_manifest_bytes = (v6_artifact_root / "artifact_manifest.json").read_bytes()
    source_bytes = (artifact_root / "source_documents.jsonl").read_bytes()
    parent_source_bytes = (v6_artifact_root / "source_documents.jsonl").read_bytes()
    if (
        manifest.get("parent_manifest_sha256") != v6.sha256_bytes(parent_manifest_bytes)
        or manifest.get("parent_manifest_sha256") != parent_result.get("manifest_sha256")
        or source_bytes != parent_source_bytes
        or manifest.get("source_documents_sha256") != v6.sha256_bytes(source_bytes)
        or (artifact_root / "schema_coverage_summary.json").read_bytes()
        != (v6_artifact_root / "schema_coverage_summary.json").read_bytes()
        or (artifact_root / "leakage_audit.json").read_bytes()
        != (v6_artifact_root / "leakage_audit.json").read_bytes()
    ):
        raise R605SingleAnnotatorV7Error("v7 parent/source lineage differs from immutable v6 bytes")

    policy_paths = {
        key: artifact_root / value for key, value in expected_files.items()
    }
    protocol_bytes = policy_paths["protocol_file"].read_bytes()
    guideline_bytes = policy_paths["guideline_file"].read_bytes()
    prompt_bytes = policy_paths["ai_prompt_template_file"].read_bytes()
    contract_bytes = policy_paths["gold_contract_file"].read_bytes()
    ontology_bytes = policy_paths["ontology_file"].read_bytes()
    parent_manifest = v6._strict_json_bytes(  # noqa: SLF001
        parent_manifest_bytes, filename="v6 parent manifest"
    )
    parent_schema_bytes = (v6_artifact_root / "submission_schema.json").read_bytes()
    if (
        manifest.get("protocol_id") != R605_V7_PROTOCOL_ID
        or manifest.get("protocol_version") != R605_V7_PROTOCOL_VERSION
        or manifest.get("protocol_sha256") != v6.sha256_bytes(protocol_bytes)
        or protocol_bytes != R605_PROTOCOL_V6_PATH.read_bytes()
        or manifest.get("guideline_id") != R605_V7_GUIDELINE_ID
        or manifest.get("guideline_version") != R605_V7_GUIDELINE_VERSION
        or manifest.get("guideline_sha256") != v6.sha256_bytes(guideline_bytes)
        or guideline_bytes != R605_GUIDELINE_V5_PATH.read_bytes()
        or manifest.get("ai_prompt_template_id") != v6.R605_AI_PROMPT_TEMPLATE_ID_V2
        or manifest.get("ai_prompt_template_version") != v6.R605_AI_PROMPT_TEMPLATE_VERSION_V2
        or manifest.get("ai_prompt_template_sha256") != v6.sha256_bytes(prompt_bytes)
        or prompt_bytes
        != (v6_artifact_root / parent_manifest["ai_prompt_template_file"]).read_bytes()
        or manifest.get("gold_contract_id") != GOLD_CONTRACT_V2_ID
        or manifest.get("gold_contract_version") != GOLD_CONTRACT_V2_VERSION
        or manifest.get("gold_contract_sha256") != v6.sha256_bytes(contract_bytes)
        or contract_bytes
        != (v6_artifact_root / parent_manifest["gold_contract_file"]).read_bytes()
        or manifest.get("ontology_id") != r6_05_pilot.R605_ONTOLOGY_ID
        or manifest.get("ontology_version") != r6_05_pilot.R605_ONTOLOGY_VERSION
        or manifest.get("ontology_sha256") != v6.sha256_bytes(ontology_bytes)
        or ontology_bytes != (v6_artifact_root / parent_manifest["ontology_file"]).read_bytes()
        or manifest.get("submission_schema_sha256") != v6.sha256_bytes(parent_schema_bytes)
        or (artifact_root / "submission_schema.json").read_bytes() != parent_schema_bytes
    ):
        raise R605SingleAnnotatorV7Error("v7 policy/checksum bindings differ from approved inputs")
    _validate_protocol_v6(protocol_bytes)
    _validate_guideline_v5(guideline_bytes)
    v6._validate_prompt_template_v2(prompt_bytes)  # noqa: SLF001

    source_records = v5._read_jsonl(source_bytes, filename="v7 source_documents.jsonl")  # noqa: SLF001
    if len(source_records) != 104:
        raise R605SingleAnnotatorV7Error("v7 source count must be exactly 104")
    source_by_id: dict[str, dict[str, Any]] = {}
    for item in source_records:
        source = v5.R605SourceIdentity.model_validate(item)
        if source.document_id in source_by_id:
            raise R605SingleAnnotatorV7Error("v7 source IDs are duplicated")
        if v6.sha256_bytes(source.source_text.encode("utf-8")) != source.source_sha256:
            raise R605SingleAnnotatorV7Error(f"v7 source checksum mismatch: {source.document_id}")
        source_by_id[source.document_id] = item

    registry = r6_05_pilot._read_jsonl(artifact_root / "source_registry.jsonl")  # noqa: SLF001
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
            or item.get("dataset_id") != R605_V7_DATASET_ID
            or item.get("protocol_id") != R605_V7_PROTOCOL_ID
            or item.get("guideline_id") != R605_V7_GUIDELINE_ID
            or item.get("guideline_version") != R605_V7_GUIDELINE_VERSION
            or item.get("guideline_sha256") != manifest.get("guideline_sha256")
            or item.get("lifecycle") != "PENDING_SINGLE_ANNOTATOR_AI_ASSISTED_HUMAN_REVIEW"
        ):
            raise R605SingleAnnotatorV7Error("v7 internal source registry binding is invalid")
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
        raise R605SingleAnnotatorV7Error("v7 internal lineage is not the approved 52x2 layout")

    packets = v5._read_jsonl(  # noqa: SLF001
        (artifact_root / "annotator_packet/documents.jsonl").read_bytes(),
        filename="v7 annotator packet documents.jsonl",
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
    for packet in packets:
        r6_05_pilot._reject_forbidden_packet_keys(packet, location="v7 annotator packet")  # noqa: SLF001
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
            or packet.get("guideline_id") != R605_V7_GUIDELINE_ID
            or packet.get("guideline_version") != R605_V7_GUIDELINE_VERSION
            or packet.get("protocol_id") != R605_V7_PROTOCOL_ID
            or packet.get("protocol_version") != R605_V7_PROTOCOL_VERSION
            or packet.get("blank_annotation_form") != _BLANK_FORM_V7
        ):
            raise R605SingleAnnotatorV7Error(
                "v7 packet identity, blankness, or contents are invalid"
            )
        packet_ids.add(document_id)
    if len(packets) != 104 or packet_ids != set(source_by_id):
        raise R605SingleAnnotatorV7Error("v7 packet must contain every source exactly once")
    blank_form = v6._strict_json_bytes(  # noqa: SLF001
        (artifact_root / "annotator_packet/blank_annotation_form.json").read_bytes(),
        filename="v7 blank annotation form",
    )
    if blank_form != _BLANK_FORM_V7:
        raise R605SingleAnnotatorV7Error("v7 blank form contains annotation or attestation data")
    review_state = v6._strict_json_bytes(  # noqa: SLF001
        (artifact_root / "review_state.json").read_bytes(), filename="v7 review state"
    )
    if review_state != _expected_review_state_v7():
        raise R605SingleAnnotatorV7Error("v7 prepared-package counters must all remain zero")

    return {
        "valid": True,
        "artifact_root": str(artifact_root),
        "artifact_version": "v7",
        "dataset_id": R605_V7_DATASET_ID,
        "manifest_sha256": v6.sha256_bytes(manifest_bytes),
        "source_documents_sha256": v6.sha256_bytes(source_bytes),
        "source_document_count": 104,
        "scenario_family_count": 52,
        "authoring_template_count": 52,
        "parent_manifest_sha256": v6.sha256_bytes(parent_manifest_bytes),
        "protocol_id": R605_V7_PROTOCOL_ID,
        "protocol_sha256": v6.sha256_bytes(protocol_bytes),
        "guideline_id": R605_V7_GUIDELINE_ID,
        "guideline_version": R605_V7_GUIDELINE_VERSION,
        "guideline_sha256": v6.sha256_bytes(guideline_bytes),
        "ai_prompt_template_id": v6.R605_AI_PROMPT_TEMPLATE_ID_V2,
        "ai_prompt_template_version": v6.R605_AI_PROMPT_TEMPLATE_VERSION_V2,
        "ai_prompt_template_sha256": v6.sha256_bytes(prompt_bytes),
        "annotator_id": R605_V7_ANNOTATOR_ID,
        "annotator_id_status": "self_declared_not_cryptographically_authenticated",
        "gold_contract_id": GOLD_CONTRACT_V2_ID,
        "gold_contract_version": GOLD_CONTRACT_V2_VERSION,
        "gold_contract_sha256": v6.sha256_bytes(contract_bytes),
        "ontology_sha256": v6.sha256_bytes(ontology_bytes),
        "submission_schema_sha256": v6.sha256_bytes(parent_schema_bytes),
        "manifest_entry_count": len(entry_by_path),
        "pilot_permission": "OPEN_SYNTHETIC_ONLY",
        "human_reviewed": 0,
        "human_self_attestations": 0,
        "annotation_submissions": 0,
        "ai_assisted_documents": 0,
        "recorded_ai_proposals": 0,
        "accepted_ai_proposals": 0,
        "edited_ai_proposals": 0,
        "rejected_ai_proposals": 0,
        "adjudicated": 0,
        "eligible_gold": 0,
        "independence_status": "NOT_ESTABLISHED_SINGLE_ANNOTATOR",
        "inter_annotator_agreement": "NOT_ESTIMABLE",
        "expert_validation": "NOT_ESTABLISHED",
        "cryptographic_identity_authentication": "NOT_PROVIDED",
        "project_model_inference": "PROHIBITED",
        "r7_final_test": "SEALED_NOT_ACCESSED",
    }


def load_r605_single_artifact_context_v7(
    artifact_root: Path = R605_V7_OUTPUT_ROOT,
    *,
    v6_artifact_root: Path | None = None,
    v5_artifact_root: Path | None = None,
    v4_artifact_root: Path | None = None,
    repository_root: Path,
) -> R605SingleArtifactContextV7:
    verification = verify_r605_single_annotator_artifacts_v7(
        artifact_root,
        v6_artifact_root=v6_artifact_root,
        v5_artifact_root=v5_artifact_root,
        v4_artifact_root=v4_artifact_root,
        repository_root=repository_root,
    )
    if verification.get("valid") is not True or verification.get("artifact_version") != "v7":
        raise R605SingleAnnotatorV7Error("v7 renderer requires a verified v7 artifact")
    manifest_bytes = (artifact_root / "artifact_manifest.json").read_bytes()
    manifest = v6._strict_json_bytes(manifest_bytes, filename="v7 artifact manifest")  # noqa: SLF001
    source_bytes = (artifact_root / "source_documents.jsonl").read_bytes()
    source_records = v5._read_jsonl(source_bytes, filename="v7 source documents")  # noqa: SLF001
    sources = tuple(v5.R605SourceIdentity.model_validate(item) for item in source_records)
    return R605SingleArtifactContextV7(
        artifact_root=artifact_root,
        artifact_version="v7",
        dataset_id=manifest["dataset_id"],
        artifact_manifest_sha256=v6.sha256_bytes(manifest_bytes),
        protocol_id=manifest["protocol_id"],
        protocol_sha256=manifest["protocol_sha256"],
        protocol_bytes=(artifact_root / manifest["protocol_file"]).read_bytes(),
        guideline_id=manifest["guideline_id"],
        guideline_version=manifest["guideline_version"],
        guideline_sha256=manifest["guideline_sha256"],
        source_documents=sources,
        ai_prompt_template_id=manifest["ai_prompt_template_id"],
        ai_prompt_template_version=manifest["ai_prompt_template_version"],
        ai_prompt_template_sha256=manifest["ai_prompt_template_sha256"],
        gold_contract_id=manifest["gold_contract_id"],
        gold_contract_version=manifest["gold_contract_version"],
        gold_contract_sha256=manifest["gold_contract_sha256"],
        ontology_id=manifest["ontology_id"],
        ontology_version=manifest["ontology_version"],
        ontology_sha256=manifest["ontology_sha256"],
        ontology_path=artifact_root / manifest["ontology_file"],
        ontology_bytes=(artifact_root / manifest["ontology_file"]).read_bytes(),
        guideline_bytes=(artifact_root / manifest["guideline_file"]).read_bytes(),
        ai_prompt_template_bytes=(artifact_root / manifest["ai_prompt_template_file"]).read_bytes(),
    )


def render_r605_ai_request_bytes_v3(
    context: R605SingleArtifactContextV7,
    document_id: str,
) -> bytes:
    """Render the approved v2 prompt with v7 source, ontology, and guideline bytes."""

    source = next(
        (item for item in context.source_documents if item.document_id == document_id), None
    )
    if source is None:
        raise R605SingleAnnotatorV7Error("document ID is not present in verified artifact v7")
    try:
        template = context.ai_prompt_template_bytes.decode("utf-8")
        ontology_text = context.ontology_bytes.decode("utf-8")
        guideline_text = context.guideline_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise R605SingleAnnotatorV7Error("v7 request inputs must be UTF-8") from exc
    replacements = (
        ("{{ontology_yaml}}", ontology_text),
        ("{{guideline_markdown}}", guideline_text),
        ("{{source_text}}", source.source_text),
    )
    for marker, value in replacements:
        if template.count(marker) != 1:
            raise R605SingleAnnotatorV7Error(f"prompt template marker is not unique: {marker}")
        template = template.replace(marker, value, 1)
    return template.encode("utf-8")


def _invalid_submission_report_v7(
    raw_bytes: bytes,
    context: R605SingleArtifactContextV7,
    errors: list[str],
) -> v6.R605SingleAnnotatorValidationReportV2:
    return v6.R605SingleAnnotatorValidationReportV2(
        valid=False,
        artifact_version="v7",
        submission_sha256=v6.sha256_bytes(raw_bytes),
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


def validate_single_annotator_submission_v2_bytes_v7(
    raw_bytes: bytes,
    context: R605SingleArtifactContextV7,
) -> v6.R605SingleAnnotatorValidationReportV2:
    """Validate submission format v2 against a previously verified artifact v7.

    The envelope and nested Gold/provenance models reuse the existing v2 schema.
    This v7-bound subclass changes only the envelope's artifact-version literal.
    """

    try:
        payload = v6._strict_json_bytes(  # noqa: SLF001
            raw_bytes, filename="single-annotator submission v2 for artifact v7"
        )
        submission = R605SingleAnnotatorSubmissionV2V7.model_validate(payload)
    except (v6.R605SingleAnnotatorV6Error, ValidationError) as exc:
        if isinstance(exc, ValidationError):
            errors = [
                "schema:"
                f"{'.'.join(str(part) for part in item.get('loc', ())) or '$'}:"
                f"{item.get('type', 'invalid')}"
                for item in exc.errors()
            ]
        else:
            errors = [f"json:{exc}"]
        return _invalid_submission_report_v7(raw_bytes, context, errors)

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
            errors.append(f"{field}: does not match verified v7 artifact")
    if submission.annotator_id != R605_V7_ANNOTATOR_ID:
        errors.append("annotator_id: does not match the v7 self-declared assignment")

    source_by_id = {source.document_id: source for source in context.source_documents}
    document_ids = [item.record.source_document_id for item in submission.records]
    counts = Counter(document_ids)
    duplicate_ids = sorted(document_id for document_id, count in counts.items() if count > 1)
    missing_ids = sorted(set(source_by_id) - set(document_ids))
    unknown_ids = sorted(set(document_ids) - set(source_by_id))
    if duplicate_ids:
        errors.append(f"duplicate document IDs: {duplicate_ids}")
    if missing_ids:
        errors.append(f"missing document IDs: {missing_ids}")
    if unknown_ids:
        errors.append(f"unknown document IDs: {unknown_ids}")

    gold_validator = GoldDatasetValidator(load_r3_ontology(context.ontology_path))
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
                errors.append(f"{location}: source identity/text differs from v7 artifact")
            if attestation.source_sha256 != source.source_sha256:
                errors.append(f"{location}.human_attestation: source checksum differs")
        if (
            attestation.annotator_id != R605_V7_ANNOTATOR_ID
            or attestation.annotator_id != submission.annotator_id
        ):
            errors.append(f"{location}.human_attestation: annotator ID mismatch")
        if record.eligibility is not None:
            errors.append(f"{location}: initial input cannot set Gold eligibility")
        if record.lineage_parent_id is not None or record.lineage_parent_dataset_id is not None:
            errors.append(f"{location}: source lineage is prohibited in submission")
        if record.annotation_status != "complete":
            errors.append(f"{location}: initial annotation cannot claim adjudication")

        expected_signoff_ids = {
            "entity_annotation_ids": [entity.annotation_id for entity in record.entities],
            "relation_annotation_ids": [relation.annotation_id for relation in record.relations],
            "evidence_ids": [evidence.evidence_id for evidence in record.evidence],
        }
        for field, final_ids in expected_signoff_ids.items():
            listed_ids = getattr(attestation, field)
            if len(set(listed_ids)) != len(listed_ids) or set(listed_ids) != set(final_ids):
                errors.append(
                    f"{location}.human_attestation.{field}: must include every final item once"
                )

        provenance_items = [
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
                v6._provenance_errors_v6(  # noqa: SLF001
                    provenance,
                    annotator_id=R605_V7_ANNOTATOR_ID,
                    guideline_version=R605_V7_GUIDELINE_VERSION,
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
                    errors.append(
                        f"{location}.record.{group_name}[{annotation_index}]: must remain "
                        "complete and unreviewed"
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
                    f"{location}.record.entities[{entity_index}]: mapping must be not_assessed"
                )

        if ai.used:
            ai_document_count += 1
            proposal_count += len(ai.proposals)
            if ai.prompt_template_sha256 != context.ai_prompt_template_sha256:
                errors.append(f"{location}.ai_assistance: prompt template mismatch")
            if source is not None:
                request_bytes = v6._decode_b64(  # noqa: SLF001
                    ai.request_bytes_b64 or "", field_name="request_bytes_b64"
                )
                expected_request = render_r605_ai_request_bytes_v3(context, document_id)
                if request_bytes != expected_request:
                    errors.append(
                        f"{location}.ai_assistance: request bytes differ from approved v7 renderer"
                    )
            finals = v6._final_annotation_map(record)  # noqa: SLF001
            for proposal in ai.proposals:
                try:
                    proposal_normalized = v6._normalize_proposal_payload(  # noqa: SLF001
                        proposal.annotation_kind,
                        proposal.proposal_payload,
                        document_id=document_id,
                    )
                except v6.R605SingleAnnotatorV6Error as exc:
                    errors.append(f"{location}.ai_assistance: {exc}")
                    continue
                if proposal.decision == "reject":
                    if proposal.final_annotation_id is not None:
                        errors.append(
                            f"{location}.ai_assistance: rejected proposal has a final ID"
                        )
                    continue
                final = finals.get((proposal.annotation_kind, proposal.final_annotation_id or ""))
                if final is None:
                    errors.append(
                        f"{location}.ai_assistance: decision must point to a same-kind final item"
                    )
                    continue
                same_payload = (
                    v6.canonical_proposal_payload_bytes(proposal_normalized)
                    == v6.canonical_proposal_payload_bytes(final["payload"])
                )
                if proposal.decision == "accept" and not same_payload:
                    errors.append(
                        f"{location}.ai_assistance: accept does not match final annotation payload"
                    )
                if proposal.decision == "edit" and same_payload:
                    errors.append(
                        f"{location}.ai_assistance: edit must differ from proposal payload"
                    )

        gold_result = gold_validator.validate_record(record)
        errors.extend(
            f"{location}.gold:{diagnostic.code}:{diagnostic.location or '$'}"
            for diagnostic in gold_result.errors
        )
        if ai.used:
            request_hashes[document_id] = ai.request_sha256 or ""
            response_hashes[document_id] = ai.response_sha256 or ""

    return v6.R605SingleAnnotatorValidationReportV2(
        valid=not errors,
        artifact_version="v7",
        submission_sha256=v6.sha256_bytes(raw_bytes),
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


def read_r605_single_annotator_status_v7(
    artifact_root: Path = R605_V7_OUTPUT_ROOT,
    *,
    v6_artifact_root: Path | None = None,
    v5_artifact_root: Path | None = None,
    v4_artifact_root: Path | None = None,
    repository_root: Path,
) -> dict[str, Any]:
    verification = verify_r605_single_annotator_artifacts_v7(
        artifact_root,
        v6_artifact_root=v6_artifact_root,
        v5_artifact_root=v5_artifact_root,
        v4_artifact_root=v4_artifact_root,
        repository_root=repository_root,
    )
    return {
        "status_scope": "prepared_artifact_only_no_submissions_stored",
        "artifact_version": verification["artifact_version"],
        "pilot_permission": verification["pilot_permission"],
        "annotator_id": verification["annotator_id"],
        "annotator_id_status": verification["annotator_id_status"],
        "source_document_count": verification["source_document_count"],
        "human_reviewed": verification["human_reviewed"],
        "human_self_attestations": verification["human_self_attestations"],
        "annotation_submissions": verification["annotation_submissions"],
        "ai_assisted_documents": verification["ai_assisted_documents"],
        "recorded_ai_proposals": verification["recorded_ai_proposals"],
        "accepted_ai_proposals": verification["accepted_ai_proposals"],
        "edited_ai_proposals": verification["edited_ai_proposals"],
        "rejected_ai_proposals": verification["rejected_ai_proposals"],
        "adjudicated": verification["adjudicated"],
        "eligible_gold": verification["eligible_gold"],
        "independence_status": verification["independence_status"],
        "inter_annotator_agreement": verification["inter_annotator_agreement"],
        "expert_validation": verification["expert_validation"],
        "cryptographic_identity_authentication": verification[
            "cryptographic_identity_authentication"
        ],
        "project_model_inference": verification["project_model_inference"],
        "r7_final_test": verification["r7_final_test"],
    }


__all__ = [
    "R605_GUIDELINE_V5_PATH",
    "R605_PROTOCOL_V6_PATH",
    "R605_V7_ANNOTATOR_ID",
    "R605_V7_OUTPUT_ROOT",
    "R605SingleAnnotatorV7Error",
    "R605SingleAnnotatorSubmissionV2V7",
    "load_r605_single_artifact_context_v7",
    "prepare_r605_single_annotator_artifacts_v7",
    "read_r605_single_annotator_status_v7",
    "render_r605_ai_request_bytes_v3",
    "validate_single_annotator_submission_v2_bytes_v7",
    "verify_r605_single_annotator_artifacts_v7",
]
