from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from medtext2kg.datasets import r6_05_annotation_intake, r6_05_pilot
from medtext2kg.datasets.r6_05_annotation_intake import (
    R605_DEFAULT_HANDOFF_ROOT,
    R605IntakeError,
    R605IntakeRejected,
    empty_intake_status,
    load_r605_artifact_context,
    prepare_adjudication_handoff,
    read_intake_status,
    validate_submission_bytes,
    verify_adjudication_handoff,
)
from medtext2kg.evaluation.gold_contract import (
    GOLD_CONTRACT_V2_ID,
    GOLD_CONTRACT_V2_VERSION,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
GUIDELINE_PATH = (
    REPOSITORY_ROOT / "configs" / "benchmarks" / "r6_05_pilot_annotation_guideline_v1.md"
)


@pytest.fixture
def artifact_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    v3_root = tmp_path / "artifact-v3"
    monkeypatch.setattr(r6_05_pilot, "R605_V3_OUTPUT_ROOT", v3_root)
    prepared_v3 = r6_05_pilot.prepare_r605_artifacts(
        output_root=v3_root,
        repository_root=REPOSITORY_ROOT,
        protocol_path=r6_05_pilot.R605_PROTOCOL_V2_PATH,
        guideline_path=GUIDELINE_PATH,
    )
    assert prepared_v3["valid"] is True
    v4_root = tmp_path / "artifact-v4"
    monkeypatch.setattr(r6_05_pilot, "R605_V4_OUTPUT_ROOT", v4_root)
    prepared_v4 = r6_05_pilot.prepare_r605_artifacts_v4(
        output_root=v4_root,
        repository_root=REPOSITORY_ROOT,
    )
    assert prepared_v4["valid"] is True
    assert prepared_v4["artifact_version"] == "v4"
    assert prepared_v4["source_document_count"] == 104
    return load_r605_artifact_context(v4_root, repository_root=REPOSITORY_ROOT)


def _provenance(annotator_id: str, annotation_id: str) -> dict[str, object]:
    return {
        "annotation_id": f"prov-{annotation_id}",
        "source_type": "human",
        "independence": "unknown",
        "annotator_id": annotator_id,
        "annotator_role": "initial_annotator",
        "guideline_version": "v2",
        "review_status": "unreviewed",
    }


def _record(source, annotator_id: str, *, add_relation: bool = False) -> dict[str, object]:
    document_id = source.document_id
    record: dict[str, object] = {
        "sample_id": f"sample-{document_id}",
        "source_document_id": document_id,
        "source_document": {
            "document_id": document_id,
            "source_text": source.source_text,
            "text_encoding": "unicode_code_points",
            "source_sha256": source.source_sha256,
            "sentences": [],
        },
        "eligibility": "INSUFFICIENT_EVIDENCE",
        "annotation_status": "complete",
        "gold_provenance": _provenance(annotator_id, f"record-{document_id}"),
        "entities": [],
        "relations": [],
        "evidence": [],
    }
    if not add_relation:
        return record

    text = source.source_text
    disease_start = text.index("hypertension")
    patient_start = text.rindex("patient")
    record["entities"] = [
        {
            "annotation_id": "entity-patient-001",
            "source_document_id": document_id,
            "entity_type": "Patient",
            "mention": "patient",
            "span": {"start": patient_start, "end": patient_start + len("patient")},
            "concept_mapping": {
                "status": "not_assessed",
                "concept_id": None,
                "ontology_id": None,
                "ontology_version": None,
                "provenance": None,
            },
            "annotation_status": "complete",
            "review_status": "unreviewed",
            "evidence_ids": ["evidence-patient-001"],
            "provenance": _provenance(annotator_id, "entity-patient-001"),
        },
        {
            "annotation_id": "entity-disease-001",
            "source_document_id": document_id,
            "entity_type": "Disease",
            "mention": "hypertension",
            "span": {
                "start": disease_start,
                "end": disease_start + len("hypertension"),
            },
            "concept_mapping": {
                "status": "not_assessed",
                "concept_id": None,
                "ontology_id": None,
                "ontology_version": None,
                "provenance": None,
            },
            "annotation_status": "complete",
            "review_status": "unreviewed",
            "evidence_ids": ["evidence-disease-001"],
            "provenance": _provenance(annotator_id, "entity-disease-001"),
        },
    ]
    record["relations"] = [
        {
            "annotation_id": "relation-has-disease-001",
            "source_document_id": document_id,
            "source_entity_id": "entity-patient-001",
            "target_entity_id": "entity-disease-001",
            "relation_type": "HAS_DISEASE",
            "annotation_status": "complete",
            "review_status": "unreviewed",
            "evidence_ids": ["evidence-relation-001"],
            "provenance": _provenance(annotator_id, "relation-has-disease-001"),
        }
    ]
    record["evidence"] = [
        {
            "evidence_id": "evidence-patient-001",
            "source_document_id": document_id,
            "span": {"start": patient_start, "end": patient_start + len("patient")},
            "evidence_text": "patient",
            "entity_annotation_id": "entity-patient-001",
            "annotation_status": "complete",
            "review_status": "unreviewed",
            "provenance": _provenance(annotator_id, "evidence-patient-001"),
        },
        {
            "evidence_id": "evidence-disease-001",
            "source_document_id": document_id,
            "span": {
                "start": disease_start,
                "end": disease_start + len("hypertension"),
            },
            "evidence_text": "hypertension",
            "entity_annotation_id": "entity-disease-001",
            "annotation_status": "complete",
            "review_status": "unreviewed",
            "provenance": _provenance(annotator_id, "evidence-disease-001"),
        },
        {
            "evidence_id": "evidence-relation-001",
            "source_document_id": document_id,
            "span": {"start": 0, "end": len(text)},
            "evidence_text": text,
            "relation_annotation_id": "relation-has-disease-001",
            "annotation_status": "complete",
            "review_status": "unreviewed",
            "provenance": _provenance(annotator_id, "evidence-relation-001"),
        },
    ]
    return record


def _submission_bytes(
    context,
    annotator_id: str,
    submission_id: str,
    *,
    add_relation: bool = False,
) -> bytes:
    payload = {
        "format_id": "r6_05_initial_annotation_submission",
        "format_version": "2.0.0",
        "submission_id": submission_id,
        "annotator_id": annotator_id,
        "gold_contract_id": GOLD_CONTRACT_V2_ID,
        "gold_contract_version": GOLD_CONTRACT_V2_VERSION,
        "records": [
            _record(source, annotator_id, add_relation=add_relation and index == 0)
            for index, source in enumerate(context.source_documents)
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


def test_verified_artifact_context_binds_v4_protocol_guideline_contract_and_ontology(
    artifact_context,
):
    assert artifact_context.artifact_version == "v4"
    assert artifact_context.dataset_id == "r6_05_fresh_synthetic_pilot_v4"
    assert artifact_context.protocol_id == "r6_05_pilot_protocol_v3"
    assert (
        artifact_context.protocol_sha256
        == hashlib.sha256(r6_05_pilot.R605_PROTOCOL_V3_PATH.read_bytes()).hexdigest()
    )
    assert artifact_context.guideline_id == "r6_05_pilot_annotation_guideline_v2"
    assert artifact_context.guideline_version == "v2"
    assert (
        artifact_context.guideline_sha256
        == hashlib.sha256(r6_05_pilot.R605_GUIDELINE_V2_PATH.read_bytes()).hexdigest()
    )
    assert artifact_context.gold_contract_id == GOLD_CONTRACT_V2_ID
    assert artifact_context.gold_contract_version == GOLD_CONTRACT_V2_VERSION
    assert artifact_context.ontology_id == "r3_ontology_v1"
    assert artifact_context.ontology_version == "3.0.0"
    assert len(artifact_context.source_documents) == 104


def test_valid_submission_uses_gold_contract_evidence_and_r3_direction(artifact_context):
    raw = _submission_bytes(
        artifact_context,
        "annotator-a",
        "submission-a",
        add_relation=True,
    )

    report = validate_submission_bytes(raw, artifact_context)

    assert report.valid is True
    assert report.record_count == 104
    assert report.errors == []
    assert report.submission_sha256 == hashlib.sha256(raw).hexdigest()
    assert report.artifact_manifest_sha256 == artifact_context.artifact_manifest_sha256
    assert report.protocol_sha256 == artifact_context.protocol_sha256
    assert report.guideline_sha256 == artifact_context.guideline_sha256


def test_v4_intake_rejects_v3_artifact_and_v1_submission(artifact_context):
    v3_root = artifact_context.artifact_root.parent / "artifact-v3"
    with pytest.raises(R605IntakeError, match="requires a valid immutable R6-05 v4 artifact"):
        load_r605_artifact_context(v3_root, repository_root=REPOSITORY_ROOT)

    payload = json.loads(_submission_bytes(artifact_context, "annotator-a", "submission-a"))
    payload["format_version"] = "1.0.0"
    payload["gold_contract_id"] = "r5_05_gold_validation_contract_v1"
    payload["gold_contract_version"] = "1.0.0"
    payload["records"][0]["entities"] = []
    report = validate_submission_bytes(json.dumps(payload).encode("utf-8"), artifact_context)

    assert report.valid is False
    assert report.artifact_version == "v4"
    assert "GOLD_CONTRACT_SCHEMA_ERROR" in {item.code for item in report.errors}


def test_initial_submission_cannot_claim_assessed_or_adjudicated_mapping(artifact_context):
    payload = json.loads(
        _submission_bytes(
            artifact_context,
            "annotator-a",
            "submission-a",
            add_relation=True,
        )
    )
    payload["records"][0]["entities"][0]["concept_mapping"] = {
        "status": "mapped",
        "concept_id": "SYN:C001",
        "ontology_id": "synthetic_ontology",
        "ontology_version": "1.0",
        "provenance": {
            "annotation_id": "map-prov",
            "source_type": "human",
            "independence": "unknown",
            "annotator_id": "annotator-a",
            "guideline_version": "v2",
            "review_status": "unreviewed",
        },
    }
    report = validate_submission_bytes(json.dumps(payload).encode("utf-8"), artifact_context)

    assert report.valid is False
    assert "R605_CONCEPT_MAPPING_MUST_BE_NOT_ASSESSED" in {
        item.code for item in report.errors
    }


def test_wrong_relation_direction_is_rejected_by_r3_gold_validator(artifact_context):
    payload = json.loads(
        _submission_bytes(
            artifact_context,
            "annotator-a",
            "submission-a",
            add_relation=True,
        )
    )
    payload["records"][0]["relations"][0]["relation_type"] = "TREATS"
    raw = json.dumps(payload).encode("utf-8")

    report = validate_submission_bytes(raw, artifact_context)

    assert report.valid is False
    assert "INVALID_RELATION_DOMAIN" in {item.code for item in report.errors}


@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    [
        ("missing", "MISSING_DOCUMENT_ID"),
        ("duplicate", "DUPLICATE_DOCUMENT_ID"),
        ("checksum", "SOURCE_CHECKSUM_MISMATCH"),
        ("source_text", "SOURCE_TEXT_MISMATCH"),
        ("evidence", "SPAN_TEXT_MISMATCH"),
        ("condition", "FORBIDDEN_SUBMISSION_FIELD"),
        ("retrieved_context", "FORBIDDEN_SUBMISSION_FIELD"),
        ("unknown", "GOLD_CONTRACT_SCHEMA_ERROR"),
        ("lineage", "INTERNAL_LINEAGE_FORBIDDEN"),
    ],
)
def test_invalid_submission_mutations_fail_closed(artifact_context, mutation, expected_code):
    payload = json.loads(_submission_bytes(artifact_context, "annotator-a", "submission-a"))
    if mutation == "missing":
        payload["records"].pop()
    elif mutation == "duplicate":
        payload["records"].append(payload["records"][0])
    elif mutation == "checksum":
        payload["records"][0]["source_document"]["source_sha256"] = "0" * 64
    elif mutation == "source_text":
        payload["records"][0]["source_document"]["source_text"] += " changed"
    elif mutation == "evidence":
        payload = json.loads(
            _submission_bytes(
                artifact_context,
                "annotator-a",
                "submission-a",
                add_relation=True,
            )
        )
        payload["records"][0]["evidence"][0]["evidence_text"] = "wrong"
    elif mutation == "condition":
        payload["conditions"] = ["C0"]
    elif mutation == "retrieved_context":
        payload["retrieved_context"] = {"results": []}
    elif mutation == "unknown":
        payload["records"][0]["entities"].append({"unexpected_field": "fabricated"})
    elif mutation == "lineage":
        payload["records"][0]["lineage_parent_id"] = "internal-family-id"
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    report = validate_submission_bytes(raw, artifact_context)

    assert report.valid is False
    assert expected_code in {item.code for item in report.errors}


def test_duplicate_json_keys_are_rejected_before_validation(artifact_context):
    raw = b'{"format_id":"old","format_id":"r6_05_initial_annotation_submission"}'

    report = validate_submission_bytes(raw, artifact_context)

    assert report.valid is False
    assert "INVALID_SUBMISSION_JSON" in {item.code for item in report.errors}


def test_handoff_waits_until_both_submissions_are_complete_and_preserves_raw_bytes(
    tmp_path: Path, artifact_context
):
    raw_a = _submission_bytes(artifact_context, "annotator-a", "submission-a", add_relation=True)
    raw_b = _submission_bytes(artifact_context, "annotator-b", "submission-b")
    output_root = tmp_path / "handoff-v1"

    result = prepare_adjudication_handoff(
        raw_a,
        raw_b,
        output_root=output_root,
        repository_root=REPOSITORY_ROOT,
        context=artifact_context,
    )

    assert result.valid is True
    assert result.source_document_count == 104
    assert result.dual_submission_coverage == 104
    assert result.human_reviewed == 0
    assert result.adjudicated == 0
    assert result.eligible_gold == 0
    assert result.independence_status == "NOT_ESTABLISHED_BY_INTAKE"
    assert (output_root / "submissions/annotator_01.json").read_bytes() == raw_a
    assert (output_root / "submissions/annotator_02.json").read_bytes() == raw_b
    assert (
        output_root / "source/source_documents.jsonl"
    ).read_bytes() == artifact_context.source_documents_bytes
    metadata = json.loads((output_root / "adjudication/adjudication_metadata.json").read_text())
    assert metadata["status_version"] == "r6_05_annotation_handoff_status_v3"
    assert metadata["human_reviewed"] == 0
    assert metadata["dual_submission_coverage"] == 104
    assert metadata["adjudicated"] == 0
    assert metadata["eligible_gold"] == 0
    assert metadata["independence_status"] == "NOT_ESTABLISHED_BY_INTAKE"
    assert metadata["adjudicator"]["assigned"] is False
    assert metadata["protocol_sha256"] == artifact_context.protocol_sha256
    assert metadata["guideline_sha256"] == artifact_context.guideline_sha256
    manifest = json.loads((output_root / "handoff_manifest.json").read_text())
    assert manifest["manifest_version"] == "r6_05_annotation_handoff_manifest_v3"
    status = read_intake_status(
        output_root,
        repository_root=REPOSITORY_ROOT,
        context=artifact_context,
    )
    assert status["dual_submission_coverage"] == 104
    assert status["human_reviewed"] == 0
    assert (
        verify_adjudication_handoff(
            output_root,
            repository_root=REPOSITORY_ROOT,
            context=artifact_context,
        ).valid
        is True
    )


def test_handoff_is_not_written_if_either_submission_is_invalid(tmp_path: Path, artifact_context):
    raw_a = _submission_bytes(artifact_context, "annotator-a", "submission-a")
    payload_b = json.loads(_submission_bytes(artifact_context, "annotator-b", "submission-b"))
    payload_b["records"].pop()
    raw_b = json.dumps(payload_b).encode("utf-8")
    output_root = tmp_path / "must-not-exist"

    with pytest.raises(R605IntakeRejected):
        prepare_adjudication_handoff(
            raw_a,
            raw_b,
            output_root=output_root,
            repository_root=REPOSITORY_ROOT,
            context=artifact_context,
        )

    assert not output_root.exists()


def test_handoff_cannot_be_created_or_verified_inside_artifact_v4(
    tmp_path: Path,
    artifact_context,
):
    raw_a = _submission_bytes(artifact_context, "annotator-a", "submission-a")
    raw_b = _submission_bytes(artifact_context, "annotator-b", "submission-b")
    manifest_path = artifact_context.artifact_root / "artifact_manifest.json"
    manifest_before = manifest_path.read_bytes()
    verification_before = r6_05_pilot.verify_r605_artifacts(
        artifact_context.artifact_root,
        repository_root=REPOSITORY_ROOT,
    )
    assert verification_before["valid"] is True

    for forbidden_root in (
        artifact_context.artifact_root,
        artifact_context.artifact_root / "handoff-child",
    ):
        with pytest.raises(R605IntakeError, match="outside the immutable artifact v4 root"):
            prepare_adjudication_handoff(
                raw_a,
                raw_b,
                output_root=forbidden_root,
                repository_root=REPOSITORY_ROOT,
                context=artifact_context,
            )
        with pytest.raises(R605IntakeError, match="outside the immutable artifact v4 root"):
            verify_adjudication_handoff(
                forbidden_root,
                repository_root=REPOSITORY_ROOT,
                context=artifact_context,
            )

    verification_after = r6_05_pilot.verify_r605_artifacts(
        artifact_context.artifact_root,
        repository_root=REPOSITORY_ROOT,
    )
    assert verification_after["valid"] is True
    assert manifest_path.read_bytes() == manifest_before
    assert (
        verification_after["manifest_sha256"]
        == verification_before["manifest_sha256"]
    )
    assert not (artifact_context.artifact_root / "handoff-child").exists()


def test_default_handoff_path_is_an_external_sibling_and_allowed(tmp_path: Path, artifact_context):
    configured_artifact_root = R605_DEFAULT_HANDOFF_ROOT.parent / (
        "r6-05-pilot-annotation-preparation-v4"
    )
    assert R605_DEFAULT_HANDOFF_ROOT.parent == configured_artifact_root.parent
    assert R605_DEFAULT_HANDOFF_ROOT != configured_artifact_root
    assert configured_artifact_root not in R605_DEFAULT_HANDOFF_ROOT.parents
    assert R605_DEFAULT_HANDOFF_ROOT.name == "r6-05-annotation-intake-v3"

    sibling_root = tmp_path / "handoff-sibling"
    r6_05_annotation_intake._ensure_safe_handoff_root(
        sibling_root,
        repository_root=REPOSITORY_ROOT,
        artifact_root=artifact_context.artifact_root,
    )


def test_mid_write_failure_cleans_only_staging_and_can_be_retried(
    tmp_path: Path,
    artifact_context,
    monkeypatch: pytest.MonkeyPatch,
):
    raw_a = _submission_bytes(artifact_context, "annotator-a", "submission-a")
    raw_b = _submission_bytes(artifact_context, "annotator-b", "submission-b")
    output_root = tmp_path / "retryable-handoff"
    original_write = r6_05_annotation_intake._write_exclusive
    write_count = 0

    def fail_once(path: Path, payload: bytes) -> None:
        nonlocal write_count
        write_count += 1
        if write_count == 2:
            raise OSError("injected staging write failure")
        original_write(path, payload)

    monkeypatch.setattr(r6_05_annotation_intake, "_write_exclusive", fail_once)
    with pytest.raises(OSError, match="injected staging write failure"):
        prepare_adjudication_handoff(
            raw_a,
            raw_b,
            output_root=output_root,
            repository_root=REPOSITORY_ROOT,
            context=artifact_context,
        )

    assert list(tmp_path.glob(f".{output_root.name}.staging-*")) == []

    monkeypatch.setattr(r6_05_annotation_intake, "_write_exclusive", original_write)
    result = prepare_adjudication_handoff(
        raw_a,
        raw_b,
        output_root=output_root,
        repository_root=REPOSITORY_ROOT,
        context=artifact_context,
    )
    assert result.valid is True
    assert result.dual_submission_coverage == 104
    assert result.human_reviewed == 0


def test_handoff_verifier_detects_tampering_and_refuses_repository_output(
    tmp_path: Path, artifact_context
):
    raw_a = _submission_bytes(artifact_context, "annotator-a", "submission-a")
    raw_b = _submission_bytes(artifact_context, "annotator-b", "submission-b")
    output_root = tmp_path / "handoff-v1"
    prepare_adjudication_handoff(
        raw_a,
        raw_b,
        output_root=output_root,
        repository_root=REPOSITORY_ROOT,
        context=artifact_context,
    )
    (output_root / "submissions/annotator_01.json").write_bytes(raw_a + b" ")

    with pytest.raises(R605IntakeError, match="checksum mismatch"):
        verify_adjudication_handoff(
            output_root,
            repository_root=REPOSITORY_ROOT,
            context=artifact_context,
        )

    with pytest.raises(R605IntakeError, match="outside the repository"):
        prepare_adjudication_handoff(
            raw_a,
            raw_b,
            output_root=REPOSITORY_ROOT / "not-an-intake-output",
            repository_root=REPOSITORY_ROOT,
            context=artifact_context,
        )


def test_status_is_zero_without_real_submissions():
    assert empty_intake_status() == {
        "handoff_package_present": False,
        "submission_count": 0,
        "initial_annotation_record_count": 0,
        "dual_submission_coverage": 0,
        "human_reviewed": 0,
        "adjudicated": 0,
        "eligible_gold": 0,
        "independence_status": "NOT_ESTABLISHED",
    }


def test_submission_transport_model_is_strict(artifact_context):
    payload = json.loads(_submission_bytes(artifact_context, "annotator-a", "submission-a"))
    payload["model_output"] = {"records": []}

    report = validate_submission_bytes(
        json.dumps(payload).encode("utf-8"),
        artifact_context,
    )

    assert report.valid is False
    assert "FORBIDDEN_SUBMISSION_FIELD" in {item.code for item in report.errors}
