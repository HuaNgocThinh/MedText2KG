"""Source-only preparation for the R6-05 synthetic annotation pilot.

This module writes fresh synthetic source text and blinded blank annotation
packets. It does not create annotations, candidate graphs, Gold, model output,
or evaluation results, and it never loads a model.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

R605_V1_DATASET_ID = "r6_05_fresh_synthetic_pilot_v1"
R605_DATASET_ID = "r6_05_fresh_synthetic_pilot_v3"
R605_V1_PROTOCOL_ID = "r6_05_pilot_protocol_v1"
R605_V2_PROTOCOL_ID = "r6_05_pilot_protocol_v2"
R605_V3_PROTOCOL_ID = "r6_05_pilot_protocol_v3"
R605_PROTOCOL_ID = R605_V2_PROTOCOL_ID
R605_GUIDELINE_ID = "r6_05_pilot_annotation_guideline_v1"
R605_GUIDELINE_VERSION = "v1"
R605_V2_GUIDELINE_ID = "r6_05_pilot_annotation_guideline_v2"
R605_V2_GUIDELINE_VERSION = "v2"
R605_ONTOLOGY_ID = "r3_ontology_v1"
R605_ONTOLOGY_VERSION = "3.0.0"
R605_SOURCE_COUNT = 104
R605_V4_DATASET_ID = "r6_05_fresh_synthetic_pilot_v4"
R605_V1_OUTPUT_ROOT = Path(
    "/Users/huangocthinh/Library/Mobile Documents/com~apple~CloudDocs/Workspace/"
    "MedText2KG-r6-artifacts/r6-05-pilot-annotation-preparation-v1"
)
R605_V2_OUTPUT_ROOT = R605_V1_OUTPUT_ROOT.with_name("r6-05-pilot-annotation-preparation-v2")
R605_V3_OUTPUT_ROOT = R605_V1_OUTPUT_ROOT.with_name("r6-05-pilot-annotation-preparation-v3")
R605_V4_OUTPUT_ROOT = R605_V1_OUTPUT_ROOT.with_name("r6-05-pilot-annotation-preparation-v4")
R605_OUTPUT_ROOT = R605_V3_OUTPUT_ROOT
R605_PROTOCOL_V1_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "evaluation" / "r6_05_pilot_protocol_v1.yaml"
)
R605_PROTOCOL_V2_PATH = R605_PROTOCOL_V1_PATH.with_name("r6_05_pilot_protocol_v2.yaml")
R605_PROTOCOL_V3_PATH = R605_PROTOCOL_V1_PATH.with_name("r6_05_pilot_protocol_v3.yaml")
R605_PROTOCOL_PATH = R605_PROTOCOL_V2_PATH
R605_GUIDELINE_V1_PATH = (
    Path(__file__).resolve().parents[3]
    / "configs"
    / "benchmarks"
    / "r6_05_pilot_annotation_guideline_v1.md"
)
R605_GUIDELINE_V2_PATH = R605_GUIDELINE_V1_PATH.with_name(
    "r6_05_pilot_annotation_guideline_v2.md"
)
R605_GOLD_CONTRACT_V2_PATH = (
    Path(__file__).resolve().parents[3]
    / "configs"
    / "evaluation"
    / "r5_05_gold_validation_contract_v2.yaml"
)
R605_ONTOLOGY_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "ontology" / "r3_ontology_v1.yaml"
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

# Each row is one family-specific authoring template with two source realizations.
# Relation type stays in the authoring plan and is not persisted per document.
_FAMILY_PLANS: tuple[tuple[str, str, str, str], ...] = (
    (
        "r605-v3-template-001",
        "HAS_DISEASE",
        "In the fabricated intake, hypertension is named as a condition the fictional patient has.",
        "A fictional chart entry says the patient has hypertension.",
    ),
    (
        "r605-v3-template-002",
        "HAS_DISEASE",
        "The mock clinic summary lists asthma for its fictional patient.",
        "Within this invented case, the patient's diagnosis is asthma.",
    ),
    (
        "r605-v3-template-003",
        "HAS_DISEASE",
        "A fictional patient is recorded in the sample narrative as having migraine.",
        "The made-up history note states that the patient has migraine.",
    ),
    (
        "r605-v3-template-004",
        "HAS_DISEASE",
        "For this invented visit, chronic kidney disease is documented as a condition "
        "the patient has.",
        "The synthetic record attributes chronic kidney disease to the fictional patient.",
    ),
    (
        "r605-v3-template-005",
        "HAS_DISEASE",
        "A training vignette identifies iron deficiency anemia as the patient's diagnosis.",
        "The fictional note records that its patient has iron deficiency anemia.",
    ),
    (
        "r605-v3-template-006",
        "HAS_DISEASE",
        "The mock chart marks osteoarthritis as a condition of the fictional patient.",
        "A synthetic case description reports osteoarthritis in the patient.",
    ),
    (
        "r605-v3-template-007",
        "HAS_DISEASE",
        "A fictional follow-up records that the patient has atrial fibrillation.",
        "The invented assessment names atrial fibrillation as the patient's condition.",
    ),
    (
        "r605-v3-template-008",
        "HAS_DISEASE",
        "Hypothyroidism is listed as a diagnosis for the fictional patient in this "
        "synthetic record.",
        "The made-up chart states that the patient has hypothyroidism.",
    ),
    (
        "r605-v3-template-009",
        "HAS_DISEASE",
        "The artificial outpatient vignette attributes eczema to its fictional patient.",
        "In the created case note, the patient is described as having eczema.",
    ),
    (
        "r605-v3-template-010",
        "HAS_SYMPTOM",
        "The fictional patient describes dizziness during the mock visit.",
        "A synthetic triage line records dizziness as something the patient is experiencing.",
    ),
    (
        "r605-v3-template-011",
        "HAS_SYMPTOM",
        "In this constructed encounter, the patient reports nausea.",
        "The invented visit note records nausea in the fictional patient's own complaint.",
    ),
    (
        "r605-v3-template-012",
        "HAS_SYMPTOM",
        "A mock clinician's note says the fictional patient is experiencing shortness of breath.",
        "The created scenario includes the patient's report of shortness of breath.",
    ),
    (
        "r605-v3-template-013",
        "HAS_SYMPTOM",
        "The fictional case says the patient complains of joint stiffness.",
        "The synthetic encounter document records joint stiffness as a patient-reported symptom.",
    ),
    (
        "r605-v3-template-014",
        "HAS_SYMPTOM",
        "The made-up patient reports blurred vision in the invented appointment.",
        "The fictional appointment record notes blurred vision among the patient's complaints.",
    ),
    (
        "r605-v3-template-015",
        "HAS_SYMPTOM",
        "At synthetic check-in, the fictional patient reports a dry cough.",
        "The constructed record says a dry cough is being experienced by the patient.",
    ),
    (
        "r605-v3-template-016",
        "HAS_SYMPTOM",
        "The mock narrative documents palpitations in the fictional patient's symptom report.",
        "The invented triage statement says the patient is having palpitations.",
    ),
    (
        "r605-v3-template-017",
        "HAS_SYMPTOM",
        "In a fictional visit record, abdominal discomfort is reported by the patient.",
        "The synthetic case records that its patient feels abdominal discomfort.",
    ),
    (
        "r605-v3-template-018",
        "HAS_SYMPTOM",
        "The fabricated clinical vignette records fatigue as a symptom the patient has.",
        "The created note includes the fictional patient's report of fatigue.",
    ),
    (
        "r605-v3-template-019",
        "TAKES",
        "The fictional medication log states that the patient takes amlodipine.",
        "In the mock reconciliation, amlodipine is confirmed as a medicine the patient takes.",
    ),
    (
        "r605-v3-template-020",
        "TAKES",
        "A synthetic care record lists metformin as currently taken by the fictional patient.",
        "The invented patient says they take metformin in the mock medication review.",
    ),
    (
        "r605-v3-template-021",
        "TAKES",
        "The fictional chart states that lisinopril is taken by its patient.",
        "A constructed medication review confirms the patient takes lisinopril.",
    ),
    (
        "r605-v3-template-022",
        "TAKES",
        "The mock clinic record lists levothyroxine among the medicines the fictional "
        "patient takes.",
        "In this synthetic scenario, the patient reports taking levothyroxine.",
    ),
    (
        "r605-v3-template-023",
        "TAKES",
        "The created reconciliation identifies albuterol as a drug the patient takes.",
        "A fictional patient is documented as taking albuterol in the mock record.",
    ),
    (
        "r605-v3-template-024",
        "TAKES",
        "According to the fabricated medication note, the patient takes omeprazole.",
        "The synthetic list marks omeprazole as taken by the fictional patient.",
    ),
    (
        "r605-v3-template-025",
        "TAKES",
        "The mock review notes the fictional patient takes atorvastatin.",
        "A made-up chart records atorvastatin as one of the patient's current medicines.",
    ),
    (
        "r605-v3-template-026",
        "TAKES",
        "In an invented case file, the patient is recorded taking apixaban.",
        "The synthetic history explicitly says the fictional patient takes apixaban.",
    ),
    (
        "r605-v3-template-027",
        "TAKES",
        "A fictional medicine reconciliation confirms that the patient takes sertraline.",
        "The constructed patient record includes an explicit statement that sertraline is taken.",
    ),
    (
        "r605-v3-template-028",
        "TREATS",
        "A mock treatment guide states that amlodipine treats hypertension.",
        "In the invented formulary note, hypertension is treated with amlodipine.",
    ),
    (
        "r605-v3-template-029",
        "TREATS",
        "The fictional drug reference says metformin treats type 2 diabetes.",
        "A synthetic care guide identifies type 2 diabetes as treated with metformin.",
    ),
    (
        "r605-v3-template-030",
        "TREATS",
        "A mock therapy memo identifies albuterol as a treatment for asthma.",
        "The constructed clinical handbook says albuterol treats asthma.",
    ),
    (
        "r605-v3-template-031",
        "TREATS",
        "A fictional therapy note names levothyroxine for treatment of hypothyroidism.",
        "In the synthetic reference, hypothyroidism is treated with levothyroxine.",
    ),
    (
        "r605-v3-template-032",
        "TREATS",
        "The fabricated drug guide describes sumatriptan as treating migraine.",
        "A made-up clinical reference states that migraine is treated with sumatriptan.",
    ),
    (
        "r605-v3-template-033",
        "TREATS",
        "The invented care summary says naproxen treats osteoarthritis.",
        "A fictional medication monograph lists naproxen as therapy for osteoarthritis.",
    ),
    (
        "r605-v3-template-034",
        "TREATS",
        "A synthetic treatment bulletin states hydroxychloroquine treats rheumatoid arthritis.",
        "The artificial therapeutic reference describes rheumatoid arthritis as treated "
        "by hydroxychloroquine.",
    ),
    (
        "r605-v3-template-035",
        "TREATS",
        "The mock therapeutic record names mesalamine as a treatment for ulcerative colitis.",
        "In a fictional drug guide, mesalamine treats ulcerative colitis.",
    ),
    (
        "r605-v3-template-036",
        "TREATS",
        "A constructed treatment card states hydrocortisone treats eczema.",
        "A synthetic clinical reference uses hydrocortisone to treat eczema.",
    ),
    (
        "r605-v3-template-037",
        "UNDERWENT_TEST",
        "The fictional encounter log records the patient underwent an electrocardiogram.",
        "A synthetic visit note says an electrocardiogram was performed on the patient.",
    ),
    (
        "r605-v3-template-038",
        "UNDERWENT_TEST",
        "In the fabricated case, the patient completed spirometry.",
        "The mock procedure record confirms spirometry was performed for the fictional patient.",
    ),
    (
        "r605-v3-template-039",
        "UNDERWENT_TEST",
        "A fictional patient is documented as having undergone a complete blood count.",
        "The invented chart records a complete blood count test on the patient.",
    ),
    (
        "r605-v3-template-040",
        "UNDERWENT_TEST",
        "The mock record states that the fictional patient underwent a thyroid function panel.",
        "In this constructed visit, a thyroid function panel was performed on the patient.",
    ),
    (
        "r605-v3-template-041",
        "UNDERWENT_TEST",
        "The synthetic encounter note records a chest radiograph completed for the "
        "fictional patient.",
        "A made-up imaging log confirms that the patient underwent a chest radiograph.",
    ),
    (
        "r605-v3-template-042",
        "UNDERWENT_TEST",
        "A fictional service record says the patient underwent a bone density scan.",
        "The constructed visit summary reports a bone density scan was performed on the patient.",
    ),
    (
        "r605-v3-template-043",
        "UNDERWENT_TEST",
        "The invented clinical note documents an echocardiogram performed for its patient.",
        "A mock encounter entry confirms the fictional patient underwent an echocardiogram.",
    ),
    (
        "r605-v3-template-044",
        "UNDERWENT_TEST",
        "In the fictional record, the patient had a renal ultrasound performed.",
        "The created appointment note documents the patient underwent a renal ultrasound.",
    ),
    (
        "r605-v3-template-045",
        "INDICATES",
        "A synthetic report states the spirometry result indicates asthma.",
        "The fictional interpretation says a spirometry finding indicates asthma.",
    ),
    (
        "r605-v3-template-046",
        "INDICATES",
        "The mock laboratory summary says a complete blood count result indicates iron "
        "deficiency anemia.",
        "A constructed report interprets the complete blood count as indicating iron "
        "deficiency anemia.",
    ),
    (
        "r605-v3-template-047",
        "INDICATES",
        "In the fabricated diagnostic note, the thyroid function panel indicates hypothyroidism.",
        "The invented report explicitly states that a thyroid function panel result "
        "indicates hypothyroidism.",
    ),
    (
        "r605-v3-template-048",
        "INDICATES",
        "A fictional imaging interpretation states the chest radiograph indicates pneumonia.",
        "The synthetic report says its chest radiograph result indicates pneumonia.",
    ),
    (
        "r605-v3-template-049",
        "INDICATES",
        "The mock diagnostic record reports that hemoglobin A1c indicates type 2 diabetes.",
        "A constructed lab note says a hemoglobin A1c result indicates type 2 diabetes.",
    ),
    (
        "r605-v3-template-050",
        "INDICATES",
        "An invented imaging summary says the bone density scan indicates osteoporosis.",
        "The fictional report interprets its bone density scan result as indicating osteoporosis.",
    ),
    (
        "r605-v3-template-051",
        "INDICATES",
        "The synthetic diagnostic summary says a sleep study finding indicates sleep apnea.",
        "A mock report explicitly states that a sleep study result indicates sleep apnea.",
    ),
    (
        "r605-v3-template-052",
        "INDICATES",
        "The created laboratory interpretation says a urine culture result indicates "
        "urinary tract infection.",
        "A fictional report states that the urine culture indicates urinary tract infection.",
    ),
)

_BLANK_ANNOTATION_FORM = {
    "entities": [],
    "relations": [],
    "uncertainties_or_scope_notes": "",
}
_BLANK_ANNOTATION_FORM_V2 = {
    "entities": [],
    "relations": [],
    "concept_mapping_default": {
        "status": "not_assessed",
        "concept_id": None,
        "ontology_id": None,
        "ontology_version": None,
        "provenance": None,
    },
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


def _parse_protocol_bytes(
    protocol_bytes: bytes,
    *,
    expected_protocol_id: str = R605_V2_PROTOCOL_ID,
) -> dict[str, Any]:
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
    family_grouping = scope.get("scenario_family_grouping") if isinstance(scope, dict) else None
    template_lineage = scope.get("authoring_template_lineage") if isinstance(scope, dict) else None
    if not isinstance(ontology, dict):
        raise R605PreparationError("R6-05 protocol is missing its ontology object")
    if not isinstance(scope, dict):
        raise R605PreparationError("R6-05 protocol is missing its scope object")
    if not all(isinstance(item, dict) for item in (sample_size, annotation, execution)):
        raise R605PreparationError("R6-05 protocol is missing a required gate object")
    if not isinstance(family_grouping, dict) or not isinstance(template_lineage, dict):
        raise R605PreparationError("R6-05 v2 protocol is missing approved lineage definitions")
    if (
        protocol.get("protocol_id") != expected_protocol_id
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
        or family_grouping.get("owner_decision_status") != "APPROVED"
        or family_grouping.get("cluster_id_field") != "scenario_family_id"
        or not isinstance(family_grouping.get("definition"), str)
        or "two distinct" not in family_grouping.get("definition", "")
        or family_grouping.get("source_documents_per_cluster") != 2
        or family_grouping.get("scenario_family_count") != 52
        or template_lineage.get("templates_per_scenario_family") != 1
        or not isinstance(template_lineage.get("definition"), str)
        or template_lineage.get("source_documents_per_template") != 2
        or template_lineage.get("template_reuse_across_families") is not False
        or template_lineage.get("template_id_exposure") != "registry_and_audit_only"
        or protocol.get("conditions") != ["B0", "B1", "C0", "C1"]
        or sample_size.get("approved_sensitivity_scenario") != "d_0_30"
        or sample_size.get("alpha_two_sided") != 0.05
        or sample_size.get("power") != 0.80
        or sample_size.get("planning_cluster_size") != 2
        or sample_size.get("planning_icc") != 0.05
        or sample_size.get("planned_attrition") != 0.10
        or sample_size.get("target_source_units_to_collect") != R605_SOURCE_COUNT
        or scope.get("claims") != "descriptive_only"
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
    if len(_FAMILY_PLANS) != 52:
        raise R605PreparationError("R6-05 v3 must define exactly 52 family templates")
    relation_counts: Counter[str] = Counter()
    template_counts: Counter[str] = Counter()
    sources: list[dict[str, str]] = []
    family_ids: set[str] = set()
    template_ids: set[str] = set()
    normalized_texts: set[str] = set()
    template_signatures: set[tuple[str, str]] = set()
    for family_index, (template_id, relation, first_text, second_text) in enumerate(
        _FAMILY_PLANS, start=1
    ):
        family_id = f"r6-05-v3-family-{family_index:04d}"
        if relation not in R605_RELATION_ENDPOINTS:
            raise R605PreparationError(f"unsupported relation in source plan: {relation}")
        if family_id in family_ids or template_id in template_ids:
            raise R605PreparationError("family and authoring-template IDs must be unique")
        family_ids.add(family_id)
        template_ids.add(template_id)
        normalized_pair = tuple(
            " ".join(text.casefold().split()) for text in (first_text, second_text)
        )
        if normalized_pair[0] == normalized_pair[1]:
            raise R605PreparationError(f"family {family_id} has duplicate source realizations")
        signature = tuple(sorted(normalized_pair))
        if signature in template_signatures:
            raise R605PreparationError("authoring templates must be unique across families")
        template_signatures.add(signature)
        for normalized_text in normalized_pair:
            if normalized_text in normalized_texts:
                raise R605PreparationError("normalized source text must be unique in v3")
            normalized_texts.add(normalized_text)
        relation_counts[relation] += 2
        template_counts[template_id] = 2
        for realization_index, source_text in enumerate((first_text, second_text), start=1):
            document_id = f"r6-05-v3-doc-{(family_index - 1) * 2 + realization_index:04d}"
            sources.append(
                {
                    "document_id": document_id,
                    "scenario_family_id": family_id,
                    "authoring_template_id": template_id,
                    "source_text": source_text,
                    "source_sha256": _sha256(source_text.encode("utf-8")),
                }
            )
    if len(sources) != R605_SOURCE_COUNT:
        raise R605PreparationError("52 paired families must produce exactly 104 source units")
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
            "scenario_family_id": source["scenario_family_id"],
            "authoring_template_id": source["authoring_template_id"],
            "parent_lineage_id": None,
            "transformation_lineage_id": None,
            "lifecycle": "PENDING_INDEPENDENT_HUMAN_ANNOTATION",
        }
        for source in sources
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
    relation_counts: dict[str, int],
    *,
    planning_cluster_size: int,
    source_family_grouping_required: bool,
) -> dict[str, Any]:
    ids = [source.get("document_id", "") for source in sources]
    families = {record.get("scenario_family_id") for record in registry}
    family_counts = Counter(record.get("scenario_family_id") for record in registry)
    family_templates: dict[str, set[str]] = {}
    template_families: dict[str, set[str]] = {}
    for record in registry:
        family_id = str(record.get("scenario_family_id", ""))
        template_id = str(record.get("authoring_template_id", ""))
        family_templates.setdefault(family_id, set()).add(template_id)
        template_families.setdefault(template_id, set()).add(family_id)
    exact = Counter(source["source_sha256"] for source in sources)
    normalized = Counter(
        _sha256(" ".join(source["source_text"].casefold().split()).encode("utf-8"))
        for source in sources
    )
    normalized_text_by_family: dict[str, set[str]] = {}
    for source in sources:
        normalized_text_by_family.setdefault(source["scenario_family_id"], set()).add(
            " ".join(source["source_text"].casefold().split())
        )
    family_template_bijection = (
        len(families) == len(template_counts)
        and all(len(template_ids) == 1 for template_ids in family_templates.values())
        and all(len(family_ids) == 1 for family_ids in template_families.values())
    )
    return {
        "audit_version": "r6_05_source_only_leakage_audit_v3",
        "scenario_unit_count": len(sources),
        "source_document_count": len(sources),
        "source_family_count": len(families),
        "scenario_family_count": len(families),
        "authoring_template_count": len(template_counts),
        "authoring_template_document_counts": template_counts,
        "scenario_family_document_counts": dict(sorted(family_counts.items())),
        "maximum_documents_per_authoring_template": max(template_counts.values(), default=0),
        "relation_type_source_support": relation_counts,
        "source_family_grouping_required": source_family_grouping_required,
        "source_family_cluster_id_field": "scenario_family_id",
        "source_family_cluster_size": planning_cluster_size,
        "scenario_families_with_exactly_two_documents": sum(
            count == 2 for count in family_counts.values()
        ),
        "templates_with_exactly_two_documents": sum(
            count == 2 for count in template_counts.values()
        ),
        "family_template_bijection": family_template_bijection,
        "templates_reused_across_families": sum(
            len(family_ids) > 1 for family_ids in template_families.values()
        ),
        "families_with_duplicate_normalized_realizations": sum(
            len(texts) != 2 for texts in normalized_text_by_family.values()
        ),
        "scenario_family_realizations_are_distinct": all(
            len(texts) == 2 for texts in normalized_text_by_family.values()
        ),
        "unique_document_ids": len(set(ids)),
        "unique_scenario_families": len(families),
        "duplicate_document_ids": len(ids) - len(set(ids)),
        "missing_document_ids": sum(not document_id for document_id in ids),
        "exact_duplicate_groups": sum(count > 1 for count in exact.values()),
        "normalized_duplicate_groups": sum(count > 1 for count in normalized.values()),
        "reused_parent_lineage_count": 0,
        "r6_04_planning_cluster_size": planning_cluster_size,
        "template_cluster_size_assumption_compatible": all(
            count <= planning_cluster_size for count in template_counts.values()
        ),
        "grouping_assessment_status": "OWNER_APPROVED_GROUPING_APPLIED",
        "semantic_independence_established": False,
        "grouping_assessment": (
            "The owner-approved cluster is scenario_family_id, with exactly two source documents "
            "per family. Each family has one unique authoring template used by those "
            "two documents. "
            "This implements the approved grouping and cluster-size rule; identifiers and checksum "
            "uniqueness alone do not establish semantic independence."
        ),
        "r2_historical_overlap": "UNVERIFIED_RESTRICTED_HISTORICAL_SOURCE_NOT_ACCESSED",
        "r3_historical_overlap": "UNVERIFIED_RESTRICTED_HISTORICAL_SOURCE_NOT_ACCESSED",
        "r6_02_fixture_overlap": "UNVERIFIED_NOT_CROSS_COMPARED",
        "r7_final_test": "SEALED_NOT_ACCESSED_NOT_HASHED",
        "candidate_references_or_predictions_used": False,
        "within_population_checks_pass": (
            len(ids) == len(set(ids))
            and len(ids) == R605_SOURCE_COUNT
            and len(families) == 52
            and all(count == planning_cluster_size == 2 for count in family_counts.values())
            and all(count == 2 for count in template_counts.values())
            and family_template_bijection
            and all(len(texts) == 2 for texts in normalized_text_by_family.values())
            and not any(not document_id for document_id in ids)
            and all(count == 1 for count in exact.values())
            and all(count == 1 for count in normalized.values())
        ),
        "limitations": [
            "The audit verifies structural family/template grouping and within-population "
            "exact/normalized uniqueness.",
            "It does not establish semantic independence from restricted historical "
            "R2/R3 material or model pretraining contamination.",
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
    protocol_filename: str,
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
            relation_counts,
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
        f"protocol/{protocol_filename}": protocol_bytes,
        "adjudication/blank_adjudication_form.json": adjudication_bytes,
    }
    for packet_name in ("annotator_packet_01", "annotator_packet_02"):
        prefix = f"{packet_name}/"
        files[prefix + "documents.jsonl"] = packet_bytes
        files[prefix + "blank_annotation_form.json"] = _canonical_json_bytes(_BLANK_ANNOTATION_FORM)
        files[prefix + "annotation_guideline.md"] = guideline_bytes
    return files


def _assert_safe_output_root(
    output_root: Path,
    repository_root: Path,
    *,
    approved_root: Path | None = None,
) -> Path:
    approved_root = approved_root or R605_V3_OUTPUT_ROOT
    if output_root != approved_root:
        raise R605PreparationError(
            f"output root must be the approved external location: {approved_root}"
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


def _publish_directory_without_replacement(source: Path, destination: Path) -> None:
    """Atomically publish a verified same-filesystem directory without replacing a target."""

    if sys.platform == "darwin":
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        rename_exclusive = getattr(libc, "renamex_np", None)
        if rename_exclusive is not None:
            rename_exclusive.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
            rename_exclusive.restype = ctypes.c_int
            result = rename_exclusive(
                os.fsencode(source), os.fsencode(destination), 0x00000004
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
                -100,
                os.fsencode(source),
                -100,
                os.fsencode(destination),
                0x00000001,
            )
            if result == 0:
                return
            error_number = ctypes.get_errno()
            raise OSError(error_number, os.strerror(error_number), str(destination))

    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"artifact root already exists; refusing overwrite: {destination}")
    os.rename(source, destination)


def prepare_r605_artifacts(
    *,
    output_root: Path = R605_V3_OUTPUT_ROOT,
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
        protocol_filename=protocol_path.name,
        guideline_bytes=guideline_bytes,
        relation_counts=relation_counts,
        template_counts=template_counts,
        planning_cluster_size=sample_size.get("planning_cluster_size", 0),
        source_family_grouping_required=scope.get("source_family_grouping_required") is True,
    )
    manifest = {
        "manifest_version": "r6_05_pilot_annotation_package_manifest_v3",
        "dataset_id": R605_DATASET_ID,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(protocol_bytes),
        "authoring_template_count": len(template_counts),
        "protocol_file": f"protocol/{protocol_path.name}",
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


def prepare_r605_artifacts_v4(
    *,
    output_root: Path = R605_V4_OUTPUT_ROOT,
    repository_root: Path,
    protocol_path: Path = R605_PROTOCOL_V3_PATH,
    guideline_path: Path = R605_GUIDELINE_V2_PATH,
    gold_contract_path: Path = R605_GOLD_CONTRACT_V2_PATH,
    ontology_path: Path = R605_ONTOLOGY_PATH,
) -> dict[str, Any]:
    """Create an immutable v4 packet bound to deferred concept mapping policy."""

    _assert_safe_output_root(
        output_root,
        repository_root,
        approved_root=R605_V4_OUTPUT_ROOT,
    )
    parent_verification = verify_r605_artifacts(
        R605_V3_OUTPUT_ROOT,
        repository_root=repository_root,
    )
    source_bytes = (R605_V3_OUTPUT_ROOT / "source_documents.jsonl").read_bytes()
    source_records = _read_jsonl(R605_V3_OUTPUT_ROOT / "source_documents.jsonl")
    source_registry = _read_jsonl(R605_V3_OUTPUT_ROOT / "source_registry.jsonl")
    coverage = json.loads(
        (R605_V3_OUTPUT_ROOT / "schema_coverage_summary.json").read_text(encoding="utf-8")
    )
    try:
        protocol_bytes = protocol_path.read_bytes()
        guideline_bytes = guideline_path.read_bytes()
        contract_bytes = gold_contract_path.read_bytes()
        ontology_bytes = ontology_path.read_bytes()
    except OSError as exc:
        raise R605PreparationError(f"could not read a v4 policy binding file: {exc}") from exc

    protocol = _parse_protocol_bytes(
        protocol_bytes,
        expected_protocol_id=R605_V3_PROTOCOL_ID,
    )
    contract = yaml.safe_load(contract_bytes)
    if not isinstance(contract, dict) or not isinstance(protocol.get("gold_contract"), dict):
        raise R605PreparationError("v4 protocol and Gold contract bindings must be objects")
    concept_mapping = protocol.get("annotation", {}).get("concept_mapping", {})
    if (
        contract.get("contract_id") != "r5_05_gold_validation_contract_v2"
        or contract.get("contract_version") != "2.0.0"
        or protocol["gold_contract"].get("id") != contract.get("contract_id")
        or protocol["gold_contract"].get("version") != contract.get("contract_version")
        or protocol["gold_contract"].get("concept_mapping_status") != "not_assessed"
        or protocol["gold_contract"].get("concept_mapping_accuracy_claim") is not False
        or concept_mapping.get("initial_status") != "not_assessed"
        or concept_mapping.get("concept_id_required") is not False
        or concept_mapping.get("external_concept_lookup") != "prohibited"
        or concept_mapping.get("metric") != "not_applicable_to_r6_05"
    ):
        raise R605PreparationError("v4 protocol and Gold contract do not bind deferred mapping")
    try:
        guideline_text = guideline_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise R605PreparationError("v4 annotation guideline must be UTF-8") from exc
    if (
        "Guideline v2" not in guideline_text
        or "r6_05_pilot_protocol_v3" not in guideline_text
        or '"status": "not_assessed"' not in guideline_text
        or "Concept-mapping accuracy is not an R6-05 outcome." not in guideline_text
    ):
        raise R605PreparationError(
            "v4 annotation guideline does not state the approved mapping policy"
        )
    if not source_registry or len(source_records) != R605_SOURCE_COUNT:
        raise R605PreparationError("v3 parent artifact does not contain its 104 source records")

    registry_by_id = {record["document_id"]: record for record in source_registry}
    if len(registry_by_id) != R605_SOURCE_COUNT or set(registry_by_id) != {
        record["document_id"] for record in source_records
    }:
        raise R605PreparationError("v3 source and registry document IDs do not match")
    sources = tuple(
        {
            **source,
            "scenario_family_id": registry_by_id[source["document_id"]]["scenario_family_id"],
            "authoring_template_id": registry_by_id[source["document_id"]][
                "authoring_template_id"
            ],
        }
        for source in source_records
    )
    generated_source_bytes = _jsonl_bytes(_source_document_records(sources))
    if generated_source_bytes != source_bytes:
        raise R605PreparationError("v4 source serialization differs from immutable v3 bytes")

    relation_counts = coverage.get("relation_type_opportunity_counts")
    if not isinstance(relation_counts, dict):
        raise R605PreparationError("v3 source coverage summary is malformed")
    template_counts = dict(sorted(Counter(
        record["authoring_template_id"] for record in source_registry
    ).items()))
    if (
        len(template_counts) != 52
        or set(template_counts.values()) != {2}
        or coverage.get("relation_type_opportunity_counts")
        != {
            "HAS_DISEASE": 18,
            "HAS_SYMPTOM": 18,
            "TAKES": 18,
            "TREATS": 18,
            "UNDERWENT_TEST": 16,
            "INDICATES": 16,
        }
    ):
        raise R605PreparationError("v3 parent family/template or relation support is unsupported")

    guideline_sha256 = _sha256(guideline_bytes)
    updated_registry = tuple(
        {
            **record,
            "dataset_id": R605_V4_DATASET_ID,
            "protocol_id": R605_V3_PROTOCOL_ID,
            "guideline_id": R605_V2_GUIDELINE_ID,
            "guideline_version": R605_V2_GUIDELINE_VERSION,
            "guideline_sha256": guideline_sha256,
        }
        for record in source_registry
    )
    files = _payload_files(
        sources=sources,
        registry=updated_registry,
        protocol_bytes=protocol_bytes,
        protocol_filename=protocol_path.name,
        guideline_bytes=guideline_bytes,
        relation_counts=relation_counts,
        template_counts=template_counts,
        planning_cluster_size=protocol["sample_size_planning"]["planning_cluster_size"],
        source_family_grouping_required=(
            protocol["scope"].get("source_family_grouping_required") is True
        ),
    )
    files["source_documents.jsonl"] = source_bytes
    files["source_registry.jsonl"] = _jsonl_bytes(updated_registry)
    for packet_name in ("annotator_packet_01", "annotator_packet_02"):
        documents_path = f"{packet_name}/documents.jsonl"
        packet_records = [json.loads(line) for line in files[documents_path].splitlines()]
        for record in packet_records:
            record["guideline_id"] = R605_V2_GUIDELINE_ID
            record["guideline_version"] = R605_V2_GUIDELINE_VERSION
            record["blank_annotation_form"] = _BLANK_ANNOTATION_FORM_V2
        files[documents_path] = _jsonl_bytes(tuple(packet_records))
        files[f"{packet_name}/blank_annotation_form.json"] = _canonical_json_bytes(
            _BLANK_ANNOTATION_FORM_V2
        )
    files["review_state.json"] = _canonical_json_bytes(
        {
            "protocol_id": R605_V3_PROTOCOL_ID,
            "gold_contract_id": contract["contract_id"],
            "gold_contract_version": contract["contract_version"],
            "reviewer_assignments": "PENDING_UNASSIGNED",
            "human_reviewed": 0,
            "adjudicated": 0,
            "eligible_gold": 0,
            "model_runtime": "NOT_EXECUTED",
            "tokenizer_provenance": "INCOMPLETE",
            "r7_final_test": "SEALED_NOT_ACCESSED",
        }
    )
    adjudication = _adjudication_form()
    adjudication["protocol_id"] = R605_V3_PROTOCOL_ID
    adjudication["guideline_version"] = R605_V2_GUIDELINE_VERSION
    files["adjudication/blank_adjudication_form.json"] = _canonical_json_bytes(adjudication)
    leakage = json.loads(files["leakage_audit.json"])
    leakage["audit_version"] = "r6_05_source_only_leakage_audit_v4"
    files["leakage_audit.json"] = _canonical_json_bytes(leakage)
    files[f"gold_contract/{gold_contract_path.name}"] = contract_bytes
    files[f"ontology/{ontology_path.name}"] = ontology_bytes

    manifest = {
        "manifest_version": "r6_05_pilot_annotation_package_manifest_v4",
        "dataset_id": R605_V4_DATASET_ID,
        "parent_artifact_version": "v3",
        "parent_manifest_sha256": parent_verification["manifest_sha256"],
        "source_documents_sha256": _sha256(source_bytes),
        "protocol_id": R605_V3_PROTOCOL_ID,
        "protocol_file": f"protocol/{protocol_path.name}",
        "protocol_sha256": _sha256(protocol_bytes),
        "guideline_id": R605_V2_GUIDELINE_ID,
        "guideline_version": R605_V2_GUIDELINE_VERSION,
        "guideline_file": "annotator_packet_01/annotation_guideline.md",
        "guideline_sha256": guideline_sha256,
        "gold_contract_id": contract["contract_id"],
        "gold_contract_version": contract["contract_version"],
        "gold_contract_file": f"gold_contract/{gold_contract_path.name}",
        "gold_contract_sha256": _sha256(contract_bytes),
        "ontology_id": R605_ONTOLOGY_ID,
        "ontology_version": R605_ONTOLOGY_VERSION,
        "ontology_file": f"ontology/{ontology_path.name}",
        "ontology_sha256": _sha256(ontology_bytes),
        "authoring_template_count": 52,
        "root_mode": "relative_paths_only",
        "entries": [
            {
                "relative_path": relative_path,
                "size_bytes": len(payload),
                "sha256": _sha256(payload),
                "required": True,
                "producer": "r6_05_source_only_preparation_cli_v4",
            }
            for relative_path, payload in sorted(files.items())
        ],
    }
    files["artifact_manifest.json"] = _canonical_json_bytes(manifest)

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
        verification = verify_r605_artifacts(staging_root, repository_root=repository_root)
        _publish_directory_without_replacement(staging_root, output_root)
    except BaseException as exc:
        if staging_root is not None and staging_root.exists():
            try:
                shutil.rmtree(staging_root)
            except OSError as cleanup_error:
                exc.add_note(f"could not remove this run's staging directory: {cleanup_error}")
        raise
    verification["artifact_root"] = str(output_root)
    return verification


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
    output_root: Path = R605_V3_OUTPUT_ROOT,
    *,
    repository_root: Path,
    protocol_path: Path | None = None,
) -> dict[str, Any]:
    """Verify immutable v1-v4 packages against their original policy versions."""
    v4_staging_prefix = f".{R605_V4_OUTPUT_ROOT.name}.staging-"
    is_v4_staging = (
        output_root.parent == R605_V4_OUTPUT_ROOT.parent
        and output_root.name.startswith(v4_staging_prefix)
    )
    approved_roots = (
        R605_V1_OUTPUT_ROOT,
        R605_V2_OUTPUT_ROOT,
        R605_V3_OUTPUT_ROOT,
        R605_V4_OUTPUT_ROOT,
    )
    if output_root not in approved_roots and not is_v4_staging:
        raise R605PreparationError("artifact verification requires an approved R6-05 root")
    is_v1 = output_root == R605_V1_OUTPUT_ROOT
    is_v2 = output_root == R605_V2_OUTPUT_ROOT
    is_v3 = output_root == R605_V3_OUTPUT_ROOT
    is_v4 = output_root == R605_V4_OUTPUT_ROOT or is_v4_staging
    artifact_version = (
        "v1" if is_v1 else "v2" if is_v2 else "v3" if is_v3 else "v4"
    )
    expected_dataset_id = (
        R605_V4_DATASET_ID if is_v4 else R605_DATASET_ID if is_v3 else R605_V1_DATASET_ID
    )
    expected_protocol_id = (
        R605_V3_PROTOCOL_ID
        if is_v4
        else R605_V2_PROTOCOL_ID
        if is_v3
        else R605_V1_PROTOCOL_ID
    )
    expected_guideline_id = R605_V2_GUIDELINE_ID if is_v4 else R605_GUIDELINE_ID
    expected_guideline_version = R605_V2_GUIDELINE_VERSION if is_v4 else R605_GUIDELINE_VERSION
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
    expected_manifest_version = f"r6_05_pilot_annotation_package_manifest_{artifact_version}"
    if (
        not isinstance(manifest, dict)
        or manifest.get("manifest_version") != expected_manifest_version
        or manifest.get("root_mode") != "relative_paths_only"
        or manifest.get("dataset_id") != expected_dataset_id
        or manifest.get("protocol_id") != expected_protocol_id
    ):
        raise R605PreparationError("artifact manifest has an unsupported structure")
    manifest_entry_count = _verify_manifest_files(output_root, manifest)
    expected_payload_paths = {
        "adjudication/blank_adjudication_form.json",
        "annotator_packet_01/annotation_guideline.md",
        "annotator_packet_01/blank_annotation_form.json",
        "annotator_packet_01/documents.jsonl",
        "annotator_packet_02/annotation_guideline.md",
        "annotator_packet_02/blank_annotation_form.json",
        "annotator_packet_02/documents.jsonl",
        "leakage_audit.json",
        "review_state.json",
        "schema_coverage_summary.json",
        "source_documents.jsonl",
        "source_registry.jsonl",
    }
    if not is_v1:
        protocol_filename = (
            R605_PROTOCOL_V1_PATH.name
            if is_v2
            else R605_PROTOCOL_V2_PATH.name
            if is_v3
            else R605_PROTOCOL_V3_PATH.name
        )
        expected_payload_paths.add(f"protocol/{protocol_filename}")
    if is_v4:
        expected_payload_paths.update(
            {
                f"gold_contract/{R605_GOLD_CONTRACT_V2_PATH.name}",
                f"ontology/{R605_ONTOLOGY_PATH.name}",
            }
        )
    manifest_paths = {
        entry.get("relative_path")
        for entry in manifest.get("entries", [])
        if isinstance(entry, dict)
    }
    if manifest_paths != expected_payload_paths:
        raise R605PreparationError("artifact manifest payload file set is unsupported")

    protocol_bytes: bytes | None = None
    protocol_sha256: str | None = None
    protocol: dict[str, Any] | None = None
    expected_protocol_filename: str | None = None
    if is_v2 or is_v3 or is_v4:
        expected_protocol_path = (
            R605_PROTOCOL_V1_PATH
            if is_v2
            else R605_PROTOCOL_V2_PATH
            if is_v3
            else R605_PROTOCOL_V3_PATH
        )
        expected_protocol_filename = expected_protocol_path.name
        protocol_path = protocol_path or expected_protocol_path
        expected_packaged_path = f"protocol/{expected_protocol_filename}"
        if manifest.get("protocol_file") not in (None, expected_packaged_path):
            raise R605PreparationError("manifest protocol file does not match artifact version")
        try:
            protocol_bytes = protocol_path.read_bytes()
            packaged_protocol_bytes = (output_root / expected_packaged_path).read_bytes()
        except OSError as exc:
            raise R605PreparationError(
                f"could not read protocol bytes for verification: {exc}"
            ) from exc
        protocol_sha256 = _verify_protocol_binding(
            manifest, packaged_protocol_bytes, protocol_bytes
        )
        try:
            parsed_protocol = yaml.safe_load(protocol_bytes)
        except yaml.YAMLError as exc:
            raise R605PreparationError(f"could not parse bound protocol YAML: {exc}") from exc
        if not isinstance(parsed_protocol, dict):
            raise R605PreparationError("bound protocol must be a YAML object")
        if parsed_protocol.get("protocol_id") != expected_protocol_id:
            raise R605PreparationError("bound protocol ID does not match artifact version")
        protocol = (
            _parse_protocol_bytes(
                protocol_bytes,
                expected_protocol_id=expected_protocol_id,
            )
            if is_v3 or is_v4
            else parsed_protocol
        )
    elif "protocol_sha256" in manifest or "protocol_file" in manifest:
        raise R605PreparationError("legacy v1 manifest must not claim a protocol byte binding")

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
    if is_v2 or is_v3 or is_v4:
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
            registered.get("dataset_id") != expected_dataset_id
            or registered.get("protocol_id") != expected_protocol_id
            or registered.get("ontology_id") != R605_ONTOLOGY_ID
            or registered.get("ontology_version") != R605_ONTOLOGY_VERSION
            or registered.get("guideline_id") != expected_guideline_id
            or registered.get("guideline_version") != expected_guideline_version
            or registered.get("lifecycle") != "PENDING_INDEPENDENT_HUMAN_ANNOTATION"
        ):
            raise R605PreparationError(f"registry identity/lifecycle mismatch: {document_id}")
    families = [record.get("scenario_family_id") for record in registry]
    if any(not isinstance(family, str) or not family for family in families):
        raise R605PreparationError("scenario-family lineage IDs must be nonempty strings")
    family_counts = Counter(families)
    if not is_v3 and not is_v4 and len(family_counts) != R605_SOURCE_COUNT:
        raise R605PreparationError("v1/v2 scenario-family lineage IDs must be unique")
    if (is_v3 or is_v4) and (
        len(family_counts) != 52 or any(count != 2 for count in family_counts.values())
    ):
        raise R605PreparationError(
            "v3/v4 must contain 52 scenario families with two documents each"
        )
    if any(
        record.get("parent_lineage_id") is not None
        or record.get("transformation_lineage_id") is not None
        for record in registry
    ):
        raise R605PreparationError("fresh source registry must not carry parent lineage")
    template_counts: Counter[str] = Counter()
    if is_v2 or is_v3 or is_v4:
        for record in registry:
            template_id = record.get("authoring_template_id")
            if not isinstance(template_id, str) or not template_id:
                raise R605PreparationError("source registry requires authoring template IDs")
            template_counts[template_id] += 1
        if manifest.get("authoring_template_count") != len(template_counts):
            raise R605PreparationError("manifest authoring-template count mismatch")
        if is_v2 and (
            len(template_counts) != 24 or sorted(template_counts.values()) != [4] * 16 + [5] * 8
        ):
            raise R605PreparationError("v2 authoring-template lineage counts are unsupported")
        if is_v3 and (
            len(template_counts) != 52 or any(count != 2 for count in template_counts.values())
        ):
            raise R605PreparationError("v3 requires 52 templates with two documents each")
        if is_v4 and (
            len(template_counts) != 52 or any(count != 2 for count in template_counts.values())
        ):
            raise R605PreparationError("v4 requires 52 templates with two documents each")
    family_template_sets: dict[str, set[str]] = {}
    template_family_sets: dict[str, set[str]] = {}
    if is_v3 or is_v4:
        for record in registry:
            family_id = record["scenario_family_id"]
            template_id = record["authoring_template_id"]
            family_template_sets.setdefault(family_id, set()).add(template_id)
            template_family_sets.setdefault(template_id, set()).add(family_id)
        if any(len(ids) != 1 for ids in family_template_sets.values()) or any(
            len(ids) != 1 for ids in template_family_sets.values()
        ):
            raise R605PreparationError("v3/v4 templates must map one-to-one to scenario families")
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
    expected_form = _BLANK_ANNOTATION_FORM_V2 if is_v4 else _BLANK_ANNOTATION_FORM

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
            if record.get("blank_annotation_form") != expected_form:
                raise R605PreparationError(f"{packet_name} contains a nonblank annotation form")
            if (
                record.get("ontology_id") != R605_ONTOLOGY_ID
                or record.get("ontology_version") != R605_ONTOLOGY_VERSION
                or record.get("guideline_id") != expected_guideline_id
                or record.get("guideline_version") != expected_guideline_version
            ):
                raise R605PreparationError(
                    f"{packet_name} has mismatched ontology/guideline identity"
                )
            packet_ids.add(document_id)
        if len(packet_ids) != R605_SOURCE_COUNT or packet_ids != expected_source_ids:
            raise R605PreparationError(f"{packet_name} does not contain every source exactly once")
        form = json.loads((output_root / packet_name / "blank_annotation_form.json").read_text())
        if form != expected_form:
            raise R605PreparationError(f"{packet_name} top-level annotation form is not blank")

    coverage = json.loads((output_root / "schema_coverage_summary.json").read_text())
    if (
        coverage.get("source_document_count") != R605_SOURCE_COUNT
        or set(coverage.get("entity_type_opportunity_counts", {})) != set(R605_ENTITY_TYPES)
        or set(coverage.get("relation_type_opportunity_counts", {})) != set(R605_RELATION_ENDPOINTS)
        or sum(coverage.get("relation_type_opportunity_counts", {}).values()) != R605_SOURCE_COUNT
        or coverage.get("all_entity_types_included_by_design") is not True
        or coverage.get("all_relation_types_included_by_design") is not True
        or coverage.get("annotation_confirmed_coverage") is not False
        or coverage.get("eligible_gold") != 0
    ):
        raise R605PreparationError("schema coverage summary does not meet the source-only contract")
    relation_support = coverage.get("relation_type_opportunity_counts", {})
    if (is_v3 or is_v4) and relation_support != {
        "HAS_DISEASE": 18,
        "HAS_SYMPTOM": 18,
        "TAKES": 18,
        "TREATS": 18,
        "UNDERWENT_TEST": 16,
        "INDICATES": 16,
    }:
        raise R605PreparationError("v3/v4 relation support allocation differs from approved design")

    guideline_sha256: str | None = None
    gold_contract_sha256: str | None = None
    ontology_sha256: str | None = None
    if is_v4:
        try:
            source_bytes = (output_root / "source_documents.jsonl").read_bytes()
            guideline_bytes = (
                output_root / "annotator_packet_01" / "annotation_guideline.md"
            ).read_bytes()
            guideline_02_bytes = (
                output_root / "annotator_packet_02" / "annotation_guideline.md"
            ).read_bytes()
            contract_path = (
                output_root / "gold_contract" / R605_GOLD_CONTRACT_V2_PATH.name
            )
            contract_bytes = contract_path.read_bytes()
            ontology_path = output_root / "ontology" / R605_ONTOLOGY_PATH.name
            ontology_bytes = ontology_path.read_bytes()
            approved_contract_bytes = R605_GOLD_CONTRACT_V2_PATH.read_bytes()
            approved_ontology_bytes = R605_ONTOLOGY_PATH.read_bytes()
        except OSError as exc:
            raise R605PreparationError(f"could not read v4 policy/source bindings: {exc}") from exc

        try:
            contract = yaml.safe_load(contract_bytes)
            ontology_config = yaml.safe_load(ontology_bytes)
            approved_protocol = yaml.safe_load(protocol_bytes or b"")
        except yaml.YAMLError as exc:
            raise R605PreparationError(f"could not parse v4 policy binding: {exc}") from exc
        if not all(
            isinstance(value, dict) for value in (contract, ontology_config, approved_protocol)
        ):
            raise R605PreparationError("v4 policy bindings must be YAML objects")
        contract_ref = approved_protocol.get("gold_contract")
        mapping_policy = approved_protocol.get("annotation", {}).get("concept_mapping")
        if not isinstance(contract_ref, dict) or not isinstance(mapping_policy, dict):
            raise R605PreparationError("v4 protocol is missing deferred mapping policy")
        guideline_sha256 = _sha256(guideline_bytes)
        gold_contract_sha256 = _sha256(contract_bytes)
        ontology_sha256 = _sha256(ontology_bytes)
        if (
            guideline_bytes != R605_GUIDELINE_V2_PATH.read_bytes()
            or guideline_02_bytes != guideline_bytes
            or manifest.get("guideline_file") != "annotator_packet_01/annotation_guideline.md"
            or manifest.get("guideline_id") != R605_V2_GUIDELINE_ID
            or manifest.get("guideline_version") != R605_V2_GUIDELINE_VERSION
            or manifest.get("guideline_sha256") != guideline_sha256
            or contract_bytes != approved_contract_bytes
            or manifest.get("gold_contract_file")
            != f"gold_contract/{R605_GOLD_CONTRACT_V2_PATH.name}"
            or manifest.get("gold_contract_id") != "r5_05_gold_validation_contract_v2"
            or manifest.get("gold_contract_version") != "2.0.0"
            or manifest.get("gold_contract_sha256") != gold_contract_sha256
            or contract.get("contract_id") != manifest.get("gold_contract_id")
            or contract.get("contract_version") != manifest.get("gold_contract_version")
            or contract_ref.get("id") != manifest.get("gold_contract_id")
            or contract_ref.get("version") != manifest.get("gold_contract_version")
            or contract_ref.get("concept_mapping_status") != "not_assessed"
            or contract_ref.get("concept_mapping_accuracy_claim") is not False
            or contract.get("concept_mapping", {}).get("not_assessed", {}).get("concept_id")
            is not None
            or contract.get("concept_mapping", {}).get("not_assessed", {}).get("ontology_id")
            is not None
            or contract.get("concept_mapping", {}).get("not_assessed", {}).get(
                "ontology_version"
            )
            is not None
            or contract.get("concept_mapping", {}).get("not_assessed", {}).get("provenance")
            is not None
            or ontology_bytes != approved_ontology_bytes
            or manifest.get("ontology_file") != f"ontology/{R605_ONTOLOGY_PATH.name}"
            or manifest.get("ontology_id") != R605_ONTOLOGY_ID
            or manifest.get("ontology_version") != R605_ONTOLOGY_VERSION
            or manifest.get("ontology_sha256") != ontology_sha256
            or ontology_config.get("ontology_id") != R605_ONTOLOGY_ID
            or ontology_config.get("version") != R605_ONTOLOGY_VERSION
            or manifest.get("source_documents_sha256") != _sha256(source_bytes)
        ):
            raise R605PreparationError("v4 manifest and policy/source bindings do not agree")
        if (
            mapping_policy.get("initial_status") != "not_assessed"
            or mapping_policy.get("concept_id_required") is not False
            or mapping_policy.get("external_concept_lookup") != "prohibited"
            or mapping_policy.get("metric") != "not_applicable_to_r6_05"
        ):
            raise R605PreparationError("v4 protocol does not bind deferred concept mapping")
        parent_verification = verify_r605_artifacts(
            R605_V3_OUTPUT_ROOT,
            repository_root=repository_root,
        )
        try:
            parent_source_bytes = (
                R605_V3_OUTPUT_ROOT / "source_documents.jsonl"
            ).read_bytes()
        except OSError as exc:
            raise R605PreparationError(
                f"could not read immutable v3 source payload: {exc}"
            ) from exc
        if (
            manifest.get("parent_artifact_version") != "v3"
            or manifest.get("parent_manifest_sha256")
            != parent_verification.get("manifest_sha256")
            or source_bytes != parent_source_bytes
        ):
            raise R605PreparationError("v4 sources or parent binding differ from immutable v3")

    leakage = json.loads((output_root / "leakage_audit.json").read_text())
    unique_family_count = 52 if is_v3 or is_v4 else R605_SOURCE_COUNT
    if (
        leakage.get("within_population_checks_pass") is not True
        or leakage.get("unique_document_ids") != R605_SOURCE_COUNT
        or leakage.get("unique_scenario_families") != unique_family_count
        or leakage.get("r7_final_test") != "SEALED_NOT_ACCESSED_NOT_HASHED"
    ):
        raise R605PreparationError("within-population leakage audit did not pass")
    normalized_sources = [
        " ".join(record["source_text"].casefold().split()) for record in source_records
    ]
    source_digests = [record["source_sha256"] for record in source_records]
    if (
        len(set(source_digests)) != R605_SOURCE_COUNT
        or len(set(normalized_sources)) != R605_SOURCE_COUNT
    ):
        raise R605PreparationError("source documents contain exact or normalized duplicates")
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
            or manifest.get("authoring_template_count") != len(template_counts)
        ):
            raise R605PreparationError("template lineage or grouping audit mismatch")
    if is_v3 or is_v4:
        scope = (protocol or {}).get("scope", {})
        sample_size = (protocol or {}).get("sample_size_planning", {})
        expected_family_counts = dict(sorted(family_counts.items()))
        expected_template_counts = dict(sorted(template_counts.items()))
        if (
            manifest.get("protocol_file")
            != f"protocol/{R605_PROTOCOL_V3_PATH.name if is_v4 else R605_PROTOCOL_V2_PATH.name}"
            or manifest.get("authoring_template_count") != 52
            or leakage.get("scenario_unit_count") != R605_SOURCE_COUNT
            or leakage.get("source_document_count") != R605_SOURCE_COUNT
            or leakage.get("source_family_count") != 52
            or leakage.get("scenario_family_count") != 52
            or leakage.get("scenario_family_document_counts") != expected_family_counts
            or leakage.get("authoring_template_count") != 52
            or leakage.get("authoring_template_document_counts") != expected_template_counts
            or leakage.get("scenario_families_with_exactly_two_documents") != 52
            or leakage.get("templates_with_exactly_two_documents") != 52
            or leakage.get("family_template_bijection") is not True
            or leakage.get("templates_reused_across_families") != 0
            or leakage.get("families_with_duplicate_normalized_realizations") != 0
            or leakage.get("scenario_family_realizations_are_distinct") is not True
            or leakage.get("duplicate_document_ids") != 0
            or leakage.get("missing_document_ids") != 0
            or leakage.get("exact_duplicate_groups") != 0
            or leakage.get("normalized_duplicate_groups") != 0
            or leakage.get("r6_04_planning_cluster_size")
            != sample_size.get("planning_cluster_size")
            or leakage.get("source_family_grouping_required")
            is not (scope.get("source_family_grouping_required") is True)
            or leakage.get("source_family_cluster_id_field") != "scenario_family_id"
            or leakage.get("source_family_cluster_size") != 2
            or leakage.get("grouping_assessment_status") != "OWNER_APPROVED_GROUPING_APPLIED"
            or leakage.get("template_cluster_size_assumption_compatible") is not True
            or leakage.get("semantic_independence_established") is not False
            or leakage.get("relation_type_source_support") != relation_support
        ):
            raise R605PreparationError(
                f"{artifact_version} template lineage or grouping audit mismatch"
            )
    review_state = json.loads((output_root / "review_state.json").read_text())
    if (
        review_state.get("human_reviewed") != 0
        or review_state.get("adjudicated") != 0
        or review_state.get("eligible_gold") != 0
        or review_state.get("reviewer_assignments") != "PENDING_UNASSIGNED"
        or review_state.get("tokenizer_provenance") != "INCOMPLETE"
        or review_state.get("r7_final_test") != "SEALED_NOT_ACCESSED"
        or (
            is_v4
            and (
                review_state.get("protocol_id") != R605_V3_PROTOCOL_ID
                or review_state.get("gold_contract_id")
                != "r5_05_gold_validation_contract_v2"
                or review_state.get("gold_contract_version") != "2.0.0"
            )
        )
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
        "artifact_version": artifact_version,
        "source_document_count": len(source_records),
        "scenario_family_count": unique_family_count,
        "authoring_template_count": len(template_counts) if not is_v1 else None,
        "maximum_documents_per_authoring_template": (
            max(template_counts.values(), default=0) if not is_v1 else None
        ),
        "grouping_assessment_status": (
            leakage.get("grouping_assessment_status") if not is_v1 else "NOT_IN_V1_LEGACY"
        ),
        "semantic_independence_established": (
            leakage.get("semantic_independence_established") if not is_v1 else None
        ),
        "protocol_sha256": protocol_sha256,
        "guideline_sha256": guideline_sha256,
        "gold_contract_id": manifest.get("gold_contract_id") if is_v4 else None,
        "gold_contract_version": manifest.get("gold_contract_version") if is_v4 else None,
        "gold_contract_sha256": gold_contract_sha256,
        "ontology_sha256": ontology_sha256,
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
    "R605_V3_OUTPUT_ROOT",
    "R605_V4_OUTPUT_ROOT",
    "R605_OUTPUT_ROOT",
    "R605PreparationError",
    "prepare_r605_artifacts",
    "prepare_r605_artifacts_v4",
    "verify_r605_artifacts",
]
