"""Source-only preparation for the R6-05 synthetic annotation pilot.

This module writes fresh synthetic source text and blinded blank annotation
packets. It does not create annotations, candidate graphs, Gold, model output,
or evaluation results, and it never loads a model.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

R605_DATASET_ID = "r6_05_fresh_synthetic_pilot_v1"
R605_PROTOCOL_ID = "r6_05_pilot_protocol_v1"
R605_GUIDELINE_ID = "r6_05_pilot_annotation_guideline_v1"
R605_GUIDELINE_VERSION = "v1"
R605_ONTOLOGY_ID = "r3_ontology_v1"
R605_ONTOLOGY_VERSION = "3.0.0"
R605_SOURCE_COUNT = 104
R605_V1_OUTPUT_ROOT = Path(
    "/Users/huangocthinh/Library/Mobile Documents/com~apple~CloudDocs/Workspace/"
    "MedText2KG-r6-artifacts/r6-05-pilot-annotation-preparation-v1"
)
R605_V2_OUTPUT_ROOT = R605_V1_OUTPUT_ROOT.with_name("r6-05-pilot-annotation-preparation-v2")
R605_OUTPUT_ROOT = R605_V2_OUTPUT_ROOT
R605_PROTOCOL_PATH = (
    Path(__file__).resolve().parents[3]
    / "configs"
    / "evaluation"
    / "r6_05_pilot_protocol_v1.yaml"
)

R605_ENTITY_TYPES = ("Patient", "Disease", "Drug", "Symptom", "Test")
R605_RELATION_ENDPOINTS = {
    "HAS_DISEASE": ("Patient", "Disease"),
    "HAS_SYMPTOM": ("Patient", "Symptom"),
    "TAKES": ("Patient", "Drug"),
    "TREATS": ("Drug", "Disease"),
    "UNDERWENT_TEST": ("Patient", "Test"),
    "INDICATES": ("Test", "Disease"),
}

_DISEASES = (
    "hypertension",
    "asthma",
    "migraine",
    "chronic kidney disease",
    "iron deficiency anemia",
    "osteoarthritis",
    "atrial fibrillation",
    "hypothyroidism",
    "eczema",
    "gastroesophageal reflux disease",
    "epilepsy",
    "psoriasis",
    "heart failure",
    "osteoporosis",
    "rheumatoid arthritis",
    "sleep apnea",
    "ulcerative colitis",
    "type 2 diabetes",
)
_DRUGS = (
    "amlodipine",
    "metformin",
    "lisinopril",
    "levothyroxine",
    "albuterol",
    "omeprazole",
    "atorvastatin",
    "apixaban",
    "sertraline",
    "gabapentin",
    "losartan",
    "naproxen",
    "insulin glargine",
    "furosemide",
    "amoxicillin",
    "sumatriptan",
    "clopidogrel",
    "hydroxychloroquine",
)
_SYMPTOMS = (
    "dizziness",
    "nausea",
    "shortness of breath",
    "joint stiffness",
    "blurred vision",
    "a dry cough",
    "palpitations",
    "abdominal discomfort",
    "tingling in the hands",
    "a skin rash",
    "muscle cramps",
    "poor sleep",
    "light sensitivity",
    "ankle swelling",
    "wheezing",
    "loss of appetite",
    "fatigue",
    "chest tightness",
)
_TESTS = (
    "electrocardiogram",
    "spirometry",
    "complete blood count",
    "thyroid function panel",
    "chest radiograph",
    "urine culture",
    "bone density scan",
    "echocardiogram",
    "liver enzyme panel",
    "sleep study",
    "stool calprotectin assay",
    "hemoglobin A1c test",
    "brain MRI",
    "skin prick test",
    "lipid panel",
    "renal ultrasound",
    "joint fluid analysis",
)

# These source-only sentence frames are new R6-05 authoring material. Their
# relation allocation stays in memory and is never written to registry/packets.
_FRAMES: dict[str, tuple[str, ...]] = {
    "HAS_DISEASE": (
        "In a fictional intake note, the patient is documented as having {disease}.",
        "The synthetic chart identifies {disease} as a diagnosis held by the fictional patient.",
        "A made-up follow-up summary states that the patient has {disease}.",
        "For this invented case, the record lists {disease} among the patient's conditions.",
    ),
    "HAS_SYMPTOM": (
        "The fictional patient reports {symptom} in the visit narrative.",
        "An invented triage entry records that the patient is experiencing {symptom}.",
        "The synthetic case note says the patient complains of {symptom}.",
        "In this fictional encounter, the patient describes {symptom}.",
    ),
    "TAKES": (
        "The made-up medication reconciliation states that the patient takes {drug}.",
        "A synthetic care note records {drug} as a medicine the fictional patient is taking.",
        "In the invented chart, the patient is currently taking {drug}.",
        "The fictional patient confirms taking {drug} during the medication review.",
    ),
    "TREATS": (
        "The synthetic formulary note states that {drug} treats {disease}.",
        "In a fictional reference entry, {drug} is described as a treatment for {disease}.",
        "The invented care summary says clinicians use {drug} to treat {disease}.",
        "A fictional treatment guide lists {drug} for management of {disease}.",
    ),
    "UNDERWENT_TEST": (
        "A made-up encounter log records that the fictional patient underwent {test}.",
        "The synthetic visit summary says the patient had {test} performed.",
        "In this invented case, {test} was performed on the fictional patient.",
        "The fictional chart confirms that the patient underwent {test}.",
    ),
    "INDICATES": (
        "The synthetic report explicitly states that a positive {test} finding "
        "indicates {disease}.",
        "In the invented result note, {test} is said to indicate {disease}.",
        "A fictional diagnostic summary says the result of {test} indicates {disease}.",
        "The synthetic report links a {test} result to {disease}, stating that "
        "it indicates the condition.",
    ),
}

_BLANK_ANNOTATION_FORM = {
    "entities": [],
    "relations": [],
    "uncertainties_or_scope_notes": "",
}
_FORBIDDEN_PACKET_KEYS = frozenset(
    {
        "candidate",
        "candidate_label",
        "candidate_reference",
        "condition",
        "condition_label",
        "expected_graph",
        "gold",
        "model_output",
        "prediction",
        "predictions",
        "retrieved_context",
        "source_authoring_label",
    }
)


class R605PreparationError(ValueError):
    """Raised when an R6-05 preparation or artifact-safety rule fails."""


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _verify_protocol_binding(
    manifest: dict[str, Any], packaged_protocol_bytes: bytes, expected_protocol_bytes: bytes
) -> str:
    """Require the package's exact protocol bytes and manifest hash to match the repo file."""
    expected_hash = _sha256(expected_protocol_bytes)
    if manifest.get("protocol_sha256") != expected_hash:
        raise R605PreparationError("manifest protocol checksum does not match repository protocol")
    if packaged_protocol_bytes != expected_protocol_bytes:
        raise R605PreparationError("packaged protocol bytes do not match repository protocol")
    if _sha256(packaged_protocol_bytes) != expected_hash:
        raise R605PreparationError("packaged protocol checksum mismatch")
    return expected_hash


def _canonical_json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _jsonl_bytes(records: tuple[dict[str, Any], ...]) -> bytes:
    return b"".join(_canonical_json_bytes(record) for record in records)


def _parse_protocol_bytes(protocol_bytes: bytes) -> dict[str, Any]:
    try:
        protocol = yaml.safe_load(protocol_bytes)
    except yaml.YAMLError as exc:
        raise R605PreparationError(f"could not parse R6-05 protocol YAML: {exc}") from exc
    if not isinstance(protocol, dict):
        raise R605PreparationError("R6-05 protocol must be a YAML object")
    ontology = protocol.get("ontology")
    scope = protocol.get("scope")
    sample_size = protocol.get("sample_size_planning")
    annotation = protocol.get("annotation")
    execution = protocol.get("execution")
    if not isinstance(ontology, dict):
        raise R605PreparationError("R6-05 protocol is missing its ontology object")
    if not isinstance(scope, dict):
        raise R605PreparationError("R6-05 protocol is missing its scope object")
    if not all(isinstance(item, dict) for item in (sample_size, annotation, execution)):
        raise R605PreparationError("R6-05 protocol is missing a required gate object")
    if (
        protocol.get("protocol_id") != R605_PROTOCOL_ID
        or ontology.get("id") != R605_ONTOLOGY_ID
        or ontology.get("version") != R605_ONTOLOGY_VERSION
        or tuple(ontology.get("entity_types", ())) != R605_ENTITY_TYPES
        or tuple(ontology.get("relation_types", ())) != tuple(R605_RELATION_ENDPOINTS)
        or scope.get("planned_source_units") != R605_SOURCE_COUNT
        or scope.get("source_family_grouping_required") is not True
        or scope.get("require_fresh_scenario_families") is not True
        or scope.get("source_population_created") is not True
        or scope.get("human_annotations_created") is not False
        or scope.get("candidate_references_created") is not False
        or scope.get("eligible_human_gold_created") is not False
        or protocol.get("conditions") != ["B0", "B1", "C0", "C1"]
        or sample_size.get("approved_sensitivity_scenario") != "d_0_30"
        or sample_size.get("planning_cluster_size") != 2
        or sample_size.get("target_source_units_to_collect") != R605_SOURCE_COUNT
        or annotation.get("reviewer_assignments") != "pending"
        or execution.get("r7_final_test") != "SEALED"
        or execution.get("r7_access") != "prohibited"
    ):
        raise R605PreparationError(
            "R6-05 protocol identity, ontology schema, or planned source count changed"
        )
    return protocol


def _load_protocol(protocol_path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        protocol_bytes = protocol_path.read_bytes()
    except OSError as exc:
        raise R605PreparationError(f"could not read R6-05 protocol: {exc}") from exc
    return _parse_protocol_bytes(protocol_bytes), protocol_bytes


def _render_sources() -> tuple[tuple[dict[str, str], ...], dict[str, int], dict[str, int]]:
    relation_counts: Counter[str] = Counter()
    template_counts: Counter[str] = Counter()
    sources: list[dict[str, str]] = []
    for ordinal in range(R605_SOURCE_COUNT):
        relation = tuple(R605_RELATION_ENDPOINTS)[ordinal % len(R605_RELATION_ENDPOINTS)]
        local_index = relation_counts[relation]
        relation_counts[relation] += 1
        frame_index = local_index % len(_FRAMES[relation])
        frame = _FRAMES[relation][frame_index]
        authoring_template_id = f"r605-{relation.casefold()}-frame-{frame_index + 1:02d}"
        template_counts[authoring_template_id] += 1
        disease = _DISEASES[local_index % len(_DISEASES)]
        drug = _DRUGS[local_index % len(_DRUGS)]
        symptom = _SYMPTOMS[local_index % len(_SYMPTOMS)]
        test = _TESTS[local_index % len(_TESTS)]
        source_text = frame.format(
            disease=disease,
            drug=drug,
            symptom=symptom,
            test=test,
        )
        document_id = f"r6-05-doc-{ordinal + 1:04d}"
        sources.append(
            {
                "document_id": document_id,
                "source_text": source_text,
                "source_sha256": _sha256(source_text.encode("utf-8")),
                "authoring_template_id": authoring_template_id,
            }
        )
    return (
        tuple(sources),
        dict(sorted(relation_counts.items())),
        dict(sorted(template_counts.items())),
    )


def _source_registry(
    sources: tuple[dict[str, str], ...], guideline_sha256: str
) -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            "dataset_id": R605_DATASET_ID,
            "protocol_id": R605_PROTOCOL_ID,
            "ontology_id": R605_ONTOLOGY_ID,
            "ontology_version": R605_ONTOLOGY_VERSION,
            "guideline_id": R605_GUIDELINE_ID,
            "guideline_version": R605_GUIDELINE_VERSION,
            "guideline_sha256": guideline_sha256,
            "document_id": source["document_id"],
            "source_sha256": source["source_sha256"],
            "scenario_family_id": f"r6-05-family-{index + 1:04d}",
            "authoring_template_id": source["authoring_template_id"],
            "parent_lineage_id": None,
            "transformation_lineage_id": None,
            "lifecycle": "PENDING_INDEPENDENT_HUMAN_ANNOTATION",
        }
        for index, source in enumerate(sources)
    )


def _source_document_records(
    sources: tuple[dict[str, str], ...],
) -> tuple[dict[str, str], ...]:
    """Remove internal authoring lineage from the distributable source payload."""
    return tuple(
        {
            "document_id": source["document_id"],
            "source_text": source["source_text"],
            "source_sha256": source["source_sha256"],
        }
        for source in sources
    )


def _packet_documents(
    sources: tuple[dict[str, str], ...],
) -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            "document_id": source["document_id"],
            "source_sha256": source["source_sha256"],
            "source_text": source["source_text"],
            "ontology_id": R605_ONTOLOGY_ID,
            "ontology_version": R605_ONTOLOGY_VERSION,
            "guideline_id": R605_GUIDELINE_ID,
            "guideline_version": R605_GUIDELINE_VERSION,
            "blank_annotation_form": _BLANK_ANNOTATION_FORM,
        }
        for source in sources
    )


def _schema_coverage(relation_counts: dict[str, int]) -> dict[str, Any]:
    entity_counts: Counter[str] = Counter()
    for relation, count in relation_counts.items():
        for entity_type in R605_RELATION_ENDPOINTS[relation]:
            entity_counts[entity_type] += count
    return {
        "summary_type": "source_authoring_opportunity_coverage_not_annotation",
        "ontology_id": R605_ONTOLOGY_ID,
        "ontology_version": R605_ONTOLOGY_VERSION,
        "source_document_count": R605_SOURCE_COUNT,
        "entity_type_opportunity_counts": {name: entity_counts[name] for name in R605_ENTITY_TYPES},
        "relation_type_opportunity_counts": {
            name: relation_counts.get(name, 0) for name in R605_RELATION_ENDPOINTS
        },
        "all_entity_types_included_by_design": all(
            entity_counts[name] > 0 for name in R605_ENTITY_TYPES
        ),
        "all_relation_types_included_by_design": all(
            relation_counts.get(name, 0) > 0 for name in R605_RELATION_ENDPOINTS
        ),
        "annotation_confirmed_coverage": False,
        "candidate_graph_created": False,
        "eligible_gold": 0,
        "interpretation": (
            "Counts describe the private source-authoring allocation only. "
            "They are not per-document "
            "labels, annotations, expected graphs, model output, or measured annotation coverage."
        ),
    }


def _leakage_audit(
    sources: tuple[dict[str, str], ...],
    registry: tuple[dict[str, Any], ...],
    template_counts: dict[str, int],
    *,
    planning_cluster_size: int,
    source_family_grouping_required: bool,
) -> dict[str, Any]:
    ids = [source["document_id"] for source in sources]
    families = {record["scenario_family_id"] for record in registry}
    exact = Counter(source["source_sha256"] for source in sources)
    normalized = Counter(
        _sha256(" ".join(source["source_text"].casefold().split()).encode("utf-8"))
        for source in sources
    )
    return {
        "audit_version": "r6_05_source_only_leakage_audit_v2",
        "scenario_unit_count": len(sources),
        "source_family_count": len(families),
        "authoring_template_count": len(template_counts),
        "authoring_template_document_counts": template_counts,
        "maximum_documents_per_authoring_template": max(template_counts.values(), default=0),
        "source_family_grouping_required": source_family_grouping_required,
        "unique_document_ids": len(set(ids)),
        "unique_scenario_families": len(families),
        "duplicate_document_ids": len(ids) - len(set(ids)),
        "exact_duplicate_groups": sum(count > 1 for count in exact.values()),
        "normalized_duplicate_groups": sum(count > 1 for count in normalized.values()),
        "reused_parent_lineage_count": 0,
        "r6_04_planning_cluster_size": planning_cluster_size,
        "template_cluster_size_assumption_compatible": all(
            count <= planning_cluster_size for count in template_counts.values()
        ),
        "grouping_assessment_status": "BLOCKED_OWNER_DECISION_REQUIRED",
        "semantic_independence_established": False,
        "grouping_assessment": (
            "Each source has a unique scenario_family_id, while 24 authoring templates repeat "
            "across 4 or 5 documents each. R6-04's planning_cluster_size is 2 and its report "
            "requires a justified cluster definition. If templates define clusters, the observed "
            "template group sizes exceed that assumption; if they do not, owner approval is needed "
            "to treat them as non-semantic authoring strata. Unique family IDs do not establish "
            "semantic independence."
        ),
        "owner_decision_options": [
            "Treat authoring_template_id as a clustering key and separately approve updated "
            "cluster-size/ICC planning before any powered interpretation.",
            "Approve authoring templates as non-semantic strata and document why "
            "scenario_family_id remains the relevant cluster, without claiming semantic "
            "independence from template repetition.",
        ],
        "r2_historical_overlap": "UNVERIFIED_RESTRICTED_HISTORICAL_SOURCE_NOT_ACCESSED",
        "r3_historical_overlap": "UNVERIFIED_RESTRICTED_HISTORICAL_SOURCE_NOT_ACCESSED",
        "r6_02_fixture_overlap": "UNVERIFIED_NOT_CROSS_COMPARED",
        "r7_final_test": "SEALED_NOT_ACCESSED_NOT_HASHED",
        "candidate_references_or_predictions_used": False,
        "within_population_checks_pass": (
            len(ids) == len(set(ids))
            and len(families) == len(registry)
            and all(count == 1 for count in exact.values())
            and all(count == 1 for count in normalized.values())
        ),
        "limitations": [
            "This audit checks IDs, source-family uniqueness, and exact/normalized duplicates "
            "within this new population.",
            "Semantic similarity and overlap with restricted historical R2/R3 material "
            "remain unverified.",
            "The R6-02 fixture specification was reviewed for project context; no fixture text, "
            "labels, or candidate references were used to author this population.",
            "Cross-set overlap with R6-02 was not measured.",
        ],
    }


def _adjudication_form() -> dict[str, Any]:
    return {
        "form_id": "r6_05_blank_adjudication_form_v1",
        "protocol_id": R605_PROTOCOL_ID,
        "status": "BLANK_PENDING_TWO_INDEPENDENT_SUBMISSIONS",
        "document_id": None,
        "source_sha256": None,
        "guideline_version": R605_GUIDELINE_VERSION,
        "submission_1_reference": None,
        "submission_2_reference": None,
        "adjudicator": {
            "pseudonymous_reviewer_id": None,
            "qualification_and_training": None,
            "timestamp": None,
        },
        "decision": None,
        "rationale": None,
        "adjudicated_entities": [],
        "adjudicated_relations": [],
    }


def _payload_files(
    *,
    sources: tuple[dict[str, str], ...],
    registry: tuple[dict[str, Any], ...],
    protocol_bytes: bytes,
    guideline_bytes: bytes,
    relation_counts: dict[str, int],
    template_counts: dict[str, int],
    planning_cluster_size: int,
    source_family_grouping_required: bool,
) -> dict[str, bytes]:
    source_bytes = _jsonl_bytes(_source_document_records(sources))
    registry_bytes = _jsonl_bytes(registry)
    packet_bytes = _jsonl_bytes(_packet_documents(sources))
    coverage_bytes = _canonical_json_bytes(_schema_coverage(relation_counts))
    leakage_bytes = _canonical_json_bytes(
        _leakage_audit(
            sources,
            registry,
            template_counts,
            planning_cluster_size=planning_cluster_size,
            source_family_grouping_required=source_family_grouping_required,
        )
    )
    review_state_bytes = _canonical_json_bytes(
        {
            "protocol_id": R605_PROTOCOL_ID,
            "reviewer_assignments": "PENDING_UNASSIGNED",
            "human_reviewed": 0,
            "adjudicated": 0,
            "eligible_gold": 0,
            "model_runtime": "NOT_EXECUTED",
            "tokenizer_provenance": "INCOMPLETE",
            "r7_final_test": "SEALED_NOT_ACCESSED",
        }
    )
    adjudication_bytes = _canonical_json_bytes(_adjudication_form())
    files: dict[str, bytes] = {
        "source_documents.jsonl": source_bytes,
        "source_registry.jsonl": registry_bytes,
        "leakage_audit.json": leakage_bytes,
        "schema_coverage_summary.json": coverage_bytes,
        "review_state.json": review_state_bytes,
        "protocol/r6_05_pilot_protocol_v1.yaml": protocol_bytes,
        "adjudication/blank_adjudication_form.json": adjudication_bytes,
    }
    for packet_name in ("annotator_packet_01", "annotator_packet_02"):
        prefix = f"{packet_name}/"
        files[prefix + "documents.jsonl"] = packet_bytes
        files[prefix + "blank_annotation_form.json"] = _canonical_json_bytes(_BLANK_ANNOTATION_FORM)
        files[prefix + "annotation_guideline.md"] = guideline_bytes
    return files


def _assert_safe_output_root(output_root: Path, repository_root: Path) -> Path:
    if output_root != R605_V2_OUTPUT_ROOT:
        raise R605PreparationError(
            f"output root must be the approved v2 external location: {R605_V2_OUTPUT_ROOT}"
        )
    if not output_root.is_absolute():
        raise R605PreparationError("output root must be absolute")
    for component in reversed((output_root, *output_root.parents)):
        if component.is_symlink():
            raise R605PreparationError(f"refusing symlink in output path: {component}")
    resolved_root = output_root.resolve(strict=False)
    resolved_repository = repository_root.resolve()
    if resolved_root == resolved_repository or resolved_repository in resolved_root.parents:
        raise R605PreparationError("refusing to write artifacts inside the repository")
    if not output_root.parent.is_dir():
        raise R605PreparationError(
            f"approved external parent directory is not accessible: {output_root.parent}"
        )
    if output_root.exists():
        raise R605PreparationError(
            f"artifact root already exists; refusing overwrite: {output_root}"
        )
    return resolved_root


def _write_exclusive(path: Path, payload: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "wb") as target:
        target.write(payload)
        target.flush()
        os.fsync(target.fileno())


def prepare_r605_artifacts(
    *,
    output_root: Path = R605_V2_OUTPUT_ROOT,
    repository_root: Path,
    protocol_path: Path = R605_PROTOCOL_PATH,
    guideline_path: Path,
) -> dict[str, Any]:
    """Create the approved external population and two blinded blank packets."""
    _assert_safe_output_root(output_root, repository_root)
    protocol, protocol_bytes = _load_protocol(protocol_path)
    try:
        guideline_bytes = guideline_path.read_bytes()
    except OSError as exc:
        raise R605PreparationError(f"could not read annotation guideline: {exc}") from exc
    try:
        guideline_text = guideline_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise R605PreparationError("annotation guideline must be UTF-8") from exc
    if R605_GUIDELINE_VERSION not in guideline_text:
        raise R605PreparationError("annotation guideline version does not match R6-05 contract")

    sources, relation_counts, template_counts = _render_sources()
    if len(sources) != R605_SOURCE_COUNT:
        raise R605PreparationError("internal source authoring count does not equal 104")
    guideline_sha256 = _sha256(guideline_bytes)
    registry = _source_registry(sources, guideline_sha256)
    sample_size = protocol.get("sample_size_planning", {})
    scope = protocol.get("scope", {})
    files = _payload_files(
        sources=sources,
        registry=registry,
        protocol_bytes=protocol_bytes,
        guideline_bytes=guideline_bytes,
        relation_counts=relation_counts,
        template_counts=template_counts,
        planning_cluster_size=sample_size.get("planning_cluster_size", 0),
        source_family_grouping_required=scope.get("source_family_grouping_required") is True,
    )
    manifest = {
        "manifest_version": "r6_05_pilot_annotation_package_manifest_v2",
        "dataset_id": R605_DATASET_ID,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(protocol_bytes),
        "authoring_template_count": len(template_counts),
        "root_mode": "relative_paths_only",
        "entries": [
            {
                "relative_path": relative_path,
                "size_bytes": len(payload),
                "sha256": _sha256(payload),
                "required": True,
                "producer": "r6_05_source_only_preparation_cli",
            }
            for relative_path, payload in sorted(files.items())
        ],
    }
    files["artifact_manifest.json"] = _canonical_json_bytes(manifest)

    output_root.mkdir(mode=0o700)
    for relative_path, payload in sorted(files.items()):
        destination = output_root / PurePosixPath(relative_path)
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        _write_exclusive(destination, payload)
    return verify_r605_artifacts(
        output_root,
        repository_root=repository_root,
        protocol_path=protocol_path,
    )


def _reject_forbidden_packet_keys(value: Any, *, location: str) -> None:
    if isinstance(value, dict):
        forbidden = sorted(
            str(key) for key in value if str(key).casefold() in _FORBIDDEN_PACKET_KEYS
        )
        if forbidden:
            raise R605PreparationError(
                f"packet contains forbidden field(s) {forbidden} at {location}"
            )
        for key, child in value.items():
            _reject_forbidden_packet_keys(child, location=f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_forbidden_packet_keys(child, location=f"{location}[{index}]")


def _read_jsonl(path: Path) -> tuple[dict[str, Any], ...]:
    records: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise R605PreparationError(f"could not read {path.name}: {exc}") from exc
    for line_number, line in enumerate(lines, start=1):
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise R605PreparationError(
                f"invalid JSON in {path.name} at line {line_number}: {exc}"
            ) from exc
        if not isinstance(value, dict):
            raise R605PreparationError(f"expected an object in {path.name} line {line_number}")
        records.append(value)
    return tuple(records)


def _verify_manifest_files(output_root: Path, manifest: dict[str, Any]) -> int:
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise R605PreparationError("artifact manifest entries must be a list")
    expected_files: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise R605PreparationError("artifact manifest entries must be objects")
        relative = entry.get("relative_path")
        if not isinstance(relative, str) or not relative or "\\" in relative or "\x00" in relative:
            raise R605PreparationError("artifact manifest contains an invalid relative path")
        safe_path = PurePosixPath(relative)
        if safe_path.is_absolute() or ".." in safe_path.parts or relative in expected_files:
            raise R605PreparationError(f"unsafe or duplicate manifest path: {relative}")
        expected_files.add(relative)
        target = output_root / safe_path
        if target.is_symlink() or not target.is_file():
            raise R605PreparationError(f"manifest file is missing or unsafe: {relative}")
        payload = target.read_bytes()
        if len(payload) != entry.get("size_bytes") or _sha256(payload) != entry.get("sha256"):
            raise R605PreparationError(f"manifest checksum mismatch: {relative}")
    expected_files.add("artifact_manifest.json")
    actual_files = {
        path.relative_to(output_root).as_posix()
        for path in output_root.rglob("*")
        if path.is_file()
    }
    if actual_files != expected_files:
        raise R605PreparationError(
            "artifact file set differs from manifest: "
            f"missing={sorted(expected_files - actual_files)}, "
            f"unexpected={sorted(actual_files - expected_files)}"
        )
    return len(entries)


def verify_r605_artifacts(
    output_root: Path = R605_V2_OUTPUT_ROOT,
    *,
    repository_root: Path,
    protocol_path: Path = R605_PROTOCOL_PATH,
) -> dict[str, Any]:
    """Verify either immutable v1 or provenance-bound v2 R6-05 artifacts."""
    if output_root not in (R605_V1_OUTPUT_ROOT, R605_V2_OUTPUT_ROOT):
        raise R605PreparationError("artifact verification requires an approved R6-05 root")
    if not output_root.is_dir() or output_root.is_symlink():
        raise R605PreparationError(f"artifact root is missing or unsafe: {output_root}")
    for component in reversed((output_root, *output_root.parents)):
        if component.is_symlink():
            raise R605PreparationError(f"refusing symlink in artifact path: {component}")
    resolved_root = output_root.resolve()
    resolved_repository = repository_root.resolve()
    if resolved_root == resolved_repository or resolved_repository in resolved_root.parents:
        raise R605PreparationError("artifact root resolves inside the repository")
    for path in output_root.rglob("*"):
        if path.is_symlink():
            raise R605PreparationError(f"refusing symlink in artifact package: {path}")

    manifest_path = output_root / "artifact_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise R605PreparationError(f"artifact manifest is unreadable: {exc}") from exc
    expected_manifest_version = (
        "r6_05_pilot_annotation_package_manifest_v1"
        if output_root == R605_V1_OUTPUT_ROOT
        else "r6_05_pilot_annotation_package_manifest_v2"
    )
    if (
        not isinstance(manifest, dict)
        or manifest.get("manifest_version") != expected_manifest_version
        or manifest.get("root_mode") != "relative_paths_only"
        or manifest.get("dataset_id") != R605_DATASET_ID
        or manifest.get("protocol_id") != R605_PROTOCOL_ID
    ):
        raise R605PreparationError("artifact manifest has an unsupported structure")
    manifest_entry_count = _verify_manifest_files(output_root, manifest)

    protocol_bytes: bytes | None = None
    protocol_sha256: str | None = None
    protocol: dict[str, Any] | None = None
    is_v2 = output_root == R605_V2_OUTPUT_ROOT
    if is_v2:
        try:
            protocol_bytes = protocol_path.read_bytes()
            packaged_protocol_bytes = (
                output_root / "protocol" / "r6_05_pilot_protocol_v1.yaml"
            ).read_bytes()
        except OSError as exc:
            raise R605PreparationError(
                f"could not read protocol bytes for verification: {exc}"
            ) from exc
        protocol_sha256 = _verify_protocol_binding(
            manifest, packaged_protocol_bytes, protocol_bytes
        )
        protocol = _parse_protocol_bytes(protocol_bytes)

    source_records = _read_jsonl(output_root / "source_documents.jsonl")
    registry = _read_jsonl(output_root / "source_registry.jsonl")
    if len(source_records) != R605_SOURCE_COUNT or len(registry) != R605_SOURCE_COUNT:
        raise R605PreparationError("expected 104 source documents and 104 registry entries")
    source_keys = {"document_id", "source_text", "source_sha256"}
    registry_keys = {
        "dataset_id",
        "protocol_id",
        "ontology_id",
        "ontology_version",
        "guideline_id",
        "guideline_version",
        "guideline_sha256",
        "document_id",
        "source_sha256",
        "scenario_family_id",
        "parent_lineage_id",
        "transformation_lineage_id",
        "lifecycle",
    }
    if is_v2:
        registry_keys.add("authoring_template_id")
    if any(set(record) != source_keys for record in source_records):
        raise R605PreparationError(
            "source documents must contain only IDs, source text, and checksum"
        )
    if any(set(record) != registry_keys for record in registry):
        raise R605PreparationError("source registry contains unsupported or missing fields")
    sources_by_id = {record.get("document_id"): record for record in source_records}
    registry_by_id = {record.get("document_id"): record for record in registry}
    if len(sources_by_id) != R605_SOURCE_COUNT or len(registry_by_id) != R605_SOURCE_COUNT:
        raise R605PreparationError("source and registry document IDs must be unique")
    if set(sources_by_id) != set(registry_by_id):
        raise R605PreparationError("source IDs do not match source-registry IDs")
    for document_id, source in sources_by_id.items():
        if not isinstance(document_id, str) or not isinstance(source.get("source_text"), str):
            raise R605PreparationError("source records require string document_id and source_text")
        digest = _sha256(source["source_text"].encode("utf-8"))
        if source.get("source_sha256") != digest:
            raise R605PreparationError(f"source checksum mismatch: {document_id}")
        registered = registry_by_id[document_id]
        if registered.get("source_sha256") != digest:
            raise R605PreparationError(f"source registry checksum mismatch: {document_id}")
        if (
            registered.get("dataset_id") != R605_DATASET_ID
            or registered.get("protocol_id") != R605_PROTOCOL_ID
            or registered.get("ontology_id") != R605_ONTOLOGY_ID
            or registered.get("ontology_version") != R605_ONTOLOGY_VERSION
            or registered.get("guideline_id") != R605_GUIDELINE_ID
            or registered.get("guideline_version") != R605_GUIDELINE_VERSION
            or registered.get("lifecycle") != "PENDING_INDEPENDENT_HUMAN_ANNOTATION"
        ):
            raise R605PreparationError(f"registry identity/lifecycle mismatch: {document_id}")
    families = [record.get("scenario_family_id") for record in registry]
    if len(set(families)) != R605_SOURCE_COUNT or any(not family for family in families):
        raise R605PreparationError("scenario-family lineage IDs must be present and unique")
    if any(
        record.get("parent_lineage_id") is not None
        or record.get("transformation_lineage_id") is not None
        for record in registry
    ):
        raise R605PreparationError("fresh source registry must not carry parent lineage")
    template_counts: Counter[str] = Counter()
    if is_v2:
        for record in registry:
            template_id = record.get("authoring_template_id")
            if not isinstance(template_id, str) or not template_id:
                raise R605PreparationError("v2 source registry requires authoring template IDs")
            template_counts[template_id] += 1
        if manifest.get("authoring_template_count") != len(template_counts):
            raise R605PreparationError("manifest authoring-template count mismatch")
    expected_packet_keys = {
        "document_id",
        "source_sha256",
        "source_text",
        "ontology_id",
        "ontology_version",
        "guideline_id",
        "guideline_version",
        "blank_annotation_form",
    }
    expected_source_ids = set(sources_by_id)

    for packet_name in ("annotator_packet_01", "annotator_packet_02"):
        packet_path = output_root / packet_name / "documents.jsonl"
        packet_records = _read_jsonl(packet_path)
        if len(packet_records) != R605_SOURCE_COUNT:
            raise R605PreparationError(f"{packet_name} must contain exactly 104 source units")
        packet_ids: set[str] = set()
        guideline_path = output_root / packet_name / "annotation_guideline.md"
        guideline_sha256 = _sha256(guideline_path.read_bytes())
        if any(record.get("guideline_sha256") != guideline_sha256 for record in registry):
            raise R605PreparationError(f"{packet_name} guideline checksum differs from registry")
        for record in packet_records:
            _reject_forbidden_packet_keys(record, location=packet_name)
            if set(record) != expected_packet_keys:
                raise R605PreparationError(f"{packet_name} contains unsupported packet fields")
            document_id = record.get("document_id")
            source = sources_by_id.get(document_id)
            if source is None or record.get("source_text") != source.get("source_text"):
                raise R605PreparationError(f"{packet_name} source mismatch: {document_id}")
            if record.get("source_sha256") != source.get("source_sha256"):
                raise R605PreparationError(f"{packet_name} checksum mismatch: {document_id}")
            if record.get("blank_annotation_form") != _BLANK_ANNOTATION_FORM:
                raise R605PreparationError(f"{packet_name} contains a nonblank annotation form")
            if (
                record.get("ontology_id") != R605_ONTOLOGY_ID
                or record.get("ontology_version") != R605_ONTOLOGY_VERSION
                or record.get("guideline_id") != R605_GUIDELINE_ID
                or record.get("guideline_version") != R605_GUIDELINE_VERSION
            ):
                raise R605PreparationError(
                    f"{packet_name} has mismatched ontology/guideline identity"
                )
            packet_ids.add(document_id)
        if len(packet_ids) != R605_SOURCE_COUNT or packet_ids != expected_source_ids:
            raise R605PreparationError(f"{packet_name} does not contain every source exactly once")
        form = json.loads((output_root / packet_name / "blank_annotation_form.json").read_text())
        if form != _BLANK_ANNOTATION_FORM:
            raise R605PreparationError(f"{packet_name} top-level annotation form is not blank")

    coverage = json.loads((output_root / "schema_coverage_summary.json").read_text())
    if (
        coverage.get("source_document_count") != R605_SOURCE_COUNT
        or set(coverage.get("entity_type_opportunity_counts", {})) != set(R605_ENTITY_TYPES)
        or set(coverage.get("relation_type_opportunity_counts", {}))
        != set(R605_RELATION_ENDPOINTS)
        or sum(coverage.get("relation_type_opportunity_counts", {}).values())
        != R605_SOURCE_COUNT
        or coverage.get("all_entity_types_included_by_design") is not True
        or coverage.get("all_relation_types_included_by_design") is not True
        or coverage.get("annotation_confirmed_coverage") is not False
        or coverage.get("eligible_gold") != 0
    ):
        raise R605PreparationError("schema coverage summary does not meet the source-only contract")
    leakage = json.loads((output_root / "leakage_audit.json").read_text())
    if (
        leakage.get("within_population_checks_pass") is not True
        or leakage.get("unique_document_ids") != R605_SOURCE_COUNT
        or leakage.get("unique_scenario_families") != R605_SOURCE_COUNT
        or leakage.get("r7_final_test") != "SEALED_NOT_ACCESSED_NOT_HASHED"
    ):
        raise R605PreparationError("within-population leakage audit did not pass")
    if is_v2:
        sample_size = (protocol or {}).get("sample_size_planning", {})
        scope = (protocol or {}).get("scope", {})
        if (
            leakage.get("scenario_unit_count") != R605_SOURCE_COUNT
            or leakage.get("source_family_count") != len(families)
            or leakage.get("authoring_template_count") != len(template_counts)
            or leakage.get("authoring_template_document_counts")
            != dict(sorted(template_counts.items()))
            or leakage.get("r6_04_planning_cluster_size")
            != sample_size.get("planning_cluster_size")
            or leakage.get("source_family_grouping_required")
            != (scope.get("source_family_grouping_required") is True)
            or leakage.get("grouping_assessment_status") != "BLOCKED_OWNER_DECISION_REQUIRED"
            or leakage.get("semantic_independence_established") is not False
            or leakage.get("template_cluster_size_assumption_compatible")
            is not all(
                count <= sample_size.get("planning_cluster_size", 0)
                for count in template_counts.values()
            )
            or manifest.get("authoring_template_count") != len(template_counts)
        ):
            raise R605PreparationError("template lineage or grouping audit mismatch")
    review_state = json.loads((output_root / "review_state.json").read_text())
    if (
        review_state.get("human_reviewed") != 0
        or review_state.get("adjudicated") != 0
        or review_state.get("eligible_gold") != 0
        or review_state.get("reviewer_assignments") != "PENDING_UNASSIGNED"
        or review_state.get("tokenizer_provenance") != "INCOMPLETE"
        or review_state.get("r7_final_test") != "SEALED_NOT_ACCESSED"
    ):
        raise R605PreparationError("review state does not match the pending/blocked protocol")
    adjudication = json.loads(
        (output_root / "adjudication" / "blank_adjudication_form.json").read_text()
    )
    if (
        adjudication.get("decision") is not None
        or adjudication.get("rationale") is not None
        or adjudication.get("adjudicator", {}).get("pseudonymous_reviewer_id") is not None
        or adjudication.get("adjudicator", {}).get("qualification_and_training") is not None
        or adjudication.get("adjudicator", {}).get("timestamp") is not None
    ):
        raise R605PreparationError("adjudication form must remain unassigned and blank")

    manifest_sha256 = _sha256(manifest_path.read_bytes())
    return {
        "valid": True,
        "artifact_root": str(output_root),
        "artifact_version": "v2" if is_v2 else "v1",
        "source_document_count": len(source_records),
        "scenario_family_count": len(families),
        "authoring_template_count": len(template_counts) if is_v2 else None,
        "maximum_documents_per_authoring_template": (
            max(template_counts.values(), default=0) if is_v2 else None
        ),
        "grouping_assessment_status": (
            leakage.get("grouping_assessment_status") if is_v2 else "NOT_IN_V1_LEGACY"
        ),
        "semantic_independence_established": (
            leakage.get("semantic_independence_established") if is_v2 else None
        ),
        "protocol_sha256": protocol_sha256,
        "packet_count": 2,
        "packet_document_count_each": R605_SOURCE_COUNT,
        "manifest_entry_count": manifest_entry_count,
        "manifest_sha256": manifest_sha256,
        "human_reviewed": 0,
        "adjudicated": 0,
        "eligible_gold": 0,
        "model_runtime": "NOT_EXECUTED",
        "r7_final_test": "SEALED_NOT_ACCESSED_NOT_HASHED",
    }


__all__ = [
    "R605_V1_OUTPUT_ROOT",
    "R605_V2_OUTPUT_ROOT",
    "R605_OUTPUT_ROOT",
    "R605PreparationError",
    "prepare_r605_artifacts",
    "verify_r605_artifacts",
]
