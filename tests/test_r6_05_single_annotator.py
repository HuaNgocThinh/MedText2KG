from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from medtext2kg.datasets import r6_05_pilot
from medtext2kg.datasets import r6_05_single_annotator as single
from medtext2kg.datasets.r6_05_single_annotator import (
    R605SingleAnnotatorError,
    load_r605_single_artifact_context,
    prepare_r605_single_annotator_artifacts_v5,
    read_r605_single_annotator_status,
    validate_single_annotator_submission_bytes,
    verify_r605_single_annotator_artifacts,
)
from medtext2kg.evaluation.gold_contract import GOLD_CONTRACT_V2_ID, GOLD_CONTRACT_V2_VERSION

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def single_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    v3_root = tmp_path / "v3"
    v4_root = tmp_path / "v4"
    v5_root = tmp_path / "v5"
    monkeypatch.setattr(r6_05_pilot, "R605_V3_OUTPUT_ROOT", v3_root)
    monkeypatch.setattr(r6_05_pilot, "R605_V4_OUTPUT_ROOT", v4_root)
    monkeypatch.setattr(single, "R605_V5_OUTPUT_ROOT", v5_root)
    v3_result = r6_05_pilot.prepare_r605_artifacts(
        output_root=v3_root,
        repository_root=REPOSITORY_ROOT,
        protocol_path=r6_05_pilot.R605_PROTOCOL_V2_PATH,
        guideline_path=(
            REPOSITORY_ROOT / "configs" / "benchmarks" / "r6_05_pilot_annotation_guideline_v1.md"
        ),
    )
    assert v3_result["valid"] is True
    v4_result = r6_05_pilot.prepare_r605_artifacts_v4(
        output_root=v4_root,
        repository_root=REPOSITORY_ROOT,
    )
    assert v4_result["valid"] is True
    v5_result = prepare_r605_single_annotator_artifacts_v5(
        output_root=v5_root,
        parent_artifact_root=v4_root,
        repository_root=REPOSITORY_ROOT,
    )
    assert v5_result["valid"] is True
    context = load_r605_single_artifact_context(
        v5_root,
        parent_artifact_root=v4_root,
        repository_root=REPOSITORY_ROOT,
    )
    return context, v4_root, v5_root


def _provenance(annotator_id: str, annotation_id: str) -> dict[str, object]:
    return {
        "annotation_id": f"provenance-{annotation_id}",
        "source_type": "human",
        "independence": "unknown",
        "annotator_id": annotator_id,
        "annotator_role": "single_annotator_ai_assisted",
        "annotated_at": "2026-12-24T10:00:00+07:00",
        "guideline_version": single.R605_SINGLE_GUIDELINE_VERSION,
        "review_status": "unreviewed",
        "reviewer_id": None,
        "adjudication_decision": None,
        "adjudicated_at": None,
    }


def _empty_document_record(source, annotator_id: str) -> dict[str, object]:
    document_id = source.document_id
    return {
        "sample_id": f"sample-{document_id}",
        "source_document_id": document_id,
        "source_document": {
            "document_id": document_id,
            "source_text": source.source_text,
            "text_encoding": "unicode_code_points",
            "source_sha256": source.source_sha256,
            "sentences": [],
        },
        "annotation_status": "complete",
        "gold_provenance": _provenance(annotator_id, f"record-{document_id}"),
        "entities": [],
        "relations": [],
        "evidence": [],
    }


def _annotated_document_record(source, annotator_id: str) -> dict[str, object]:
    text = source.source_text
    patient_start = text.index("fictional patient")
    disease_start = text.index("hypertension")
    patient_id = "entity-patient-001"
    disease_id = "entity-disease-001"
    relation_id = "relation-has-disease-001"
    evidence_patient_id = "evidence-patient-001"
    evidence_disease_id = "evidence-disease-001"
    evidence_relation_id = "evidence-relation-001"
    entities = [
        {
            "annotation_id": patient_id,
            "source_document_id": source.document_id,
            "entity_type": "Patient",
            "mention": "fictional patient",
            "span": {"start": patient_start, "end": patient_start + len("fictional patient")},
            "concept_mapping": {
                "status": "not_assessed",
                "concept_id": None,
                "ontology_id": None,
                "ontology_version": None,
                "provenance": None,
            },
            "annotation_status": "complete",
            "review_status": "unreviewed",
            "evidence_ids": [evidence_patient_id],
            "provenance": _provenance(annotator_id, patient_id),
        },
        {
            "annotation_id": disease_id,
            "source_document_id": source.document_id,
            "entity_type": "Disease",
            "mention": "hypertension",
            "span": {"start": disease_start, "end": disease_start + len("hypertension")},
            "concept_mapping": {
                "status": "not_assessed",
                "concept_id": None,
                "ontology_id": None,
                "ontology_version": None,
                "provenance": None,
            },
            "annotation_status": "complete",
            "review_status": "unreviewed",
            "evidence_ids": [evidence_disease_id],
            "provenance": _provenance(annotator_id, disease_id),
        },
    ]
    relations = [
        {
            "annotation_id": relation_id,
            "source_document_id": source.document_id,
            "source_entity_id": patient_id,
            "target_entity_id": disease_id,
            "relation_type": "HAS_DISEASE",
            "annotation_status": "complete",
            "review_status": "unreviewed",
            "evidence_ids": [evidence_relation_id],
            "provenance": _provenance(annotator_id, relation_id),
        }
    ]
    evidence = [
        {
            "evidence_id": evidence_patient_id,
            "source_document_id": source.document_id,
            "span": {"start": patient_start, "end": patient_start + len("fictional patient")},
            "evidence_text": "fictional patient",
            "entity_annotation_id": patient_id,
            "annotation_status": "complete",
            "review_status": "unreviewed",
            "provenance": _provenance(annotator_id, evidence_patient_id),
        },
        {
            "evidence_id": evidence_disease_id,
            "source_document_id": source.document_id,
            "span": {"start": disease_start, "end": disease_start + len("hypertension")},
            "evidence_text": "hypertension",
            "entity_annotation_id": disease_id,
            "annotation_status": "complete",
            "review_status": "unreviewed",
            "provenance": _provenance(annotator_id, evidence_disease_id),
        },
        {
            "evidence_id": evidence_relation_id,
            "source_document_id": source.document_id,
            "span": {"start": 0, "end": len(text)},
            "evidence_text": text,
            "relation_annotation_id": relation_id,
            "annotation_status": "complete",
            "review_status": "unreviewed",
            "provenance": _provenance(annotator_id, evidence_relation_id),
        },
    ]
    return {
        **_empty_document_record(source, annotator_id),
        "entities": entities,
        "relations": relations,
        "evidence": evidence,
    }


def _single_submission_bytes(context, *, ai_used: bool = True) -> bytes:
    annotator_id = "owner-assigned-synthetic-test-id"
    documents = []
    for index, source in enumerate(context.source_documents):
        record = (
            _annotated_document_record(source, annotator_id)
            if index == 0
            else _empty_document_record(source, annotator_id)
        )
        if index == 0 and ai_used:
            ai_assistance = {
                "used": True,
                "tool": "mock-assistant",
                "model": "synthetic-test-model",
                "version": "0.0.0-test",
                "generated_at": "2026-12-24T09:59:00+07:00",
                "prompt_template_sha256": context.ai_prompt_template_sha256,
                "response_sha256": hashlib.sha256(b"synthetic proposal response").hexdigest(),
                "proposals": [
                    {
                        "proposal_id": "proposal-disease-001",
                        "annotation_kind": "entity",
                        "proposal_sha256": hashlib.sha256(
                            b"synthetic proposal payload"
                        ).hexdigest(),
                        "decision": "edit",
                        "final_annotation_id": "entity-disease-001",
                    }
                ],
            }
        else:
            ai_assistance = {"used": False, "proposals": []}
        documents.append(
            {
                "record": record,
                "human_signoff": {
                    "signed": True,
                    "annotator_id": annotator_id,
                    "signed_at": "2026-12-24T10:00:00+07:00",
                    "source_sha256": source.source_sha256,
                    "entity_annotation_ids": [item["annotation_id"] for item in record["entities"]],
                    "relation_annotation_ids": [
                        item["annotation_id"] for item in record["relations"]
                    ],
                    "evidence_ids": [item["evidence_id"] for item in record["evidence"]],
                },
                "ai_assistance": ai_assistance,
            }
        )
    payload = {
        "format_id": single.R605_SINGLE_SUBMISSION_FORMAT_ID,
        "format_version": single.R605_SINGLE_SUBMISSION_FORMAT_VERSION,
        "submission_id": "synthetic-test-submission",
        "annotator_id": annotator_id,
        "artifact_version": context.artifact_version,
        "dataset_id": context.dataset_id,
        "artifact_manifest_sha256": context.artifact_manifest_sha256,
        "protocol_id": context.protocol_id,
        "protocol_sha256": context.protocol_sha256,
        "guideline_id": context.guideline_id,
        "guideline_version": context.guideline_version,
        "guideline_sha256": context.guideline_sha256,
        "ai_prompt_template_sha256": context.ai_prompt_template_sha256,
        "gold_contract_id": GOLD_CONTRACT_V2_ID,
        "gold_contract_version": GOLD_CONTRACT_V2_VERSION,
        "ontology_id": context.ontology_id,
        "ontology_version": context.ontology_version,
        "ontology_sha256": context.ontology_sha256,
        "records": documents,
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def test_v5_artifact_binds_new_policy_and_reuses_source_documents_byte_for_byte(single_context):
    context, v4_root, v5_root = single_context
    v4_source = (v4_root / "source_documents.jsonl").read_bytes()
    v5_source = (v5_root / "source_documents.jsonl").read_bytes()
    manifest_bytes = (v5_root / "artifact_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    protocol_bytes = (v5_root / manifest["protocol_file"]).read_bytes()
    guideline_bytes = (v5_root / manifest["guideline_file"]).read_bytes()
    prompt_bytes = (v5_root / manifest["ai_prompt_template_file"]).read_bytes()

    assert context.artifact_version == "v5"
    assert v5_source == v4_source
    assert manifest["parent_artifact_version"] == "v4"
    assert (
        manifest["parent_manifest_sha256"]
        == hashlib.sha256((v4_root / "artifact_manifest.json").read_bytes()).hexdigest()
    )
    assert manifest["source_documents_sha256"] == hashlib.sha256(v4_source).hexdigest()
    assert manifest["protocol_sha256"] == hashlib.sha256(protocol_bytes).hexdigest()
    assert manifest["guideline_sha256"] == hashlib.sha256(guideline_bytes).hexdigest()
    assert manifest["ai_prompt_template_sha256"] == hashlib.sha256(prompt_bytes).hexdigest()
    assert manifest["gold_contract_id"] == GOLD_CONTRACT_V2_ID
    assert manifest["gold_contract_version"] == GOLD_CONTRACT_V2_VERSION
    assert manifest["ontology_version"] == "3.0.0"
    packet_text = (v5_root / "annotator_packet/documents.jsonl").read_text()
    assert "scenario_family_id" not in packet_text
    assert "authoring_template_id" not in packet_text
    assert "condition_label" not in packet_text
    assert json.loads((v5_root / "review_state.json").read_text())["human_reviewed"] == 0
    assert (
        hashlib.sha256(manifest_bytes).hexdigest()
        == verify_r605_single_annotator_artifacts(
            v5_root,
            parent_artifact_root=v4_root,
            repository_root=REPOSITORY_ROOT,
        )["manifest_sha256"]
    )


def test_v5_verifier_rejects_payload_tampering(single_context):
    context, v4_root, v5_root = single_context
    packet_path = v5_root / "annotator_packet/documents.jsonl"
    packet_path.write_bytes(packet_path.read_bytes() + b" ")

    with pytest.raises(R605SingleAnnotatorError, match="payload checksum mismatch"):
        verify_r605_single_annotator_artifacts(
            v5_root,
            parent_artifact_root=v4_root,
            repository_root=REPOSITORY_ROOT,
        )
    assert context.artifact_version == "v5"


def test_v5_verifier_rejects_lineage_metadata_even_if_manifest_is_rehashed(single_context):
    _, v4_root, v5_root = single_context
    packet_path = v5_root / "annotator_packet/documents.jsonl"
    packets = [json.loads(line) for line in packet_path.read_text().splitlines()]
    packets[0]["authoring_template_id"] = "internal-template-id"
    packet_bytes = b"".join(
        (json.dumps(packet, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        for packet in packets
    )
    packet_path.write_bytes(packet_bytes)
    manifest_path = v5_root / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest["entries"]:
        if entry["relative_path"] == "annotator_packet/documents.jsonl":
            entry["size_bytes"] = len(packet_bytes)
            entry["sha256"] = hashlib.sha256(packet_bytes).hexdigest()
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    )

    with pytest.raises(ValueError, match="packet identity or blankness"):
        verify_r605_single_annotator_artifacts(
            v5_root,
            parent_artifact_root=v4_root,
            repository_root=REPOSITORY_ROOT,
        )


def test_v5_prepare_refuses_to_overwrite_existing_root(single_context):
    _, v4_root, v5_root = single_context
    manifest_path = v5_root / "artifact_manifest.json"
    before = manifest_path.read_bytes()
    with pytest.raises(r6_05_pilot.R605PreparationError, match="refusing overwrite"):
        prepare_r605_single_annotator_artifacts_v5(
            output_root=v5_root,
            parent_artifact_root=v4_root,
            repository_root=REPOSITORY_ROOT,
        )
    assert manifest_path.read_bytes() == before


def test_v5_prepare_cleans_only_its_staging_root_after_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    v3_root = tmp_path / "v3-parent"
    v4_root = tmp_path / "v4-parent"
    v5_root = tmp_path / "v5-failure"
    monkeypatch.setattr(r6_05_pilot, "R605_V3_OUTPUT_ROOT", v3_root)
    monkeypatch.setattr(r6_05_pilot, "R605_V4_OUTPUT_ROOT", v4_root)
    monkeypatch.setattr(single, "R605_V5_OUTPUT_ROOT", v5_root)
    r6_05_pilot.prepare_r605_artifacts(
        output_root=v3_root,
        repository_root=REPOSITORY_ROOT,
        protocol_path=r6_05_pilot.R605_PROTOCOL_V2_PATH,
        guideline_path=(
            REPOSITORY_ROOT / "configs" / "benchmarks" / "r6_05_pilot_annotation_guideline_v1.md"
        ),
    )
    r6_05_pilot.prepare_r605_artifacts_v4(
        output_root=v4_root,
        repository_root=REPOSITORY_ROOT,
    )
    original_write = r6_05_pilot._write_exclusive
    write_count = 0

    def fail_second_write(path: Path, payload: bytes) -> None:
        nonlocal write_count
        write_count += 1
        if write_count == 2:
            raise OSError("injected v5 staging failure")
        original_write(path, payload)

    monkeypatch.setattr(r6_05_pilot, "_write_exclusive", fail_second_write)
    with pytest.raises(OSError, match="injected v5 staging failure"):
        prepare_r605_single_annotator_artifacts_v5(
            output_root=v5_root,
            parent_artifact_root=v4_root,
            repository_root=REPOSITORY_ROOT,
        )

    assert not v5_root.exists()
    assert list(tmp_path.glob(f".{v5_root.name}.staging-*")) == []


def test_single_submission_validates_human_signoff_ai_decisions_and_gold_v2(single_context):
    context, _, _ = single_context
    raw = _single_submission_bytes(context)

    report = validate_single_annotator_submission_bytes(raw, context)

    assert report.valid is True
    assert report.record_count == 104
    assert report.signed_document_count == 104
    assert report.ai_assisted_document_count == 1
    assert report.recorded_ai_proposal_count == 1
    assert report.errors == []
    assert report.submission_sha256 == hashlib.sha256(raw).hexdigest()


def test_single_submission_without_ai_is_supported_and_does_not_invent_provenance(single_context):
    context, _, _ = single_context
    report = validate_single_annotator_submission_bytes(
        _single_submission_bytes(context, ai_used=False), context
    )

    assert report.valid is True
    assert report.ai_assisted_document_count == 0
    assert report.recorded_ai_proposal_count == 0


def test_single_submission_records_unknown_ai_identity_without_inventing_a_provider(single_context):
    context, _, _ = single_context
    payload = json.loads(_single_submission_bytes(context))
    payload["records"][0]["ai_assistance"].update(
        {"tool": "unknown", "model": "unknown", "version": "unknown"}
    )

    report = validate_single_annotator_submission_bytes(
        json.dumps(payload, ensure_ascii=False).encode("utf-8"), context
    )

    assert report.valid is True
    assert report.ai_assisted_document_count == 1


@pytest.mark.parametrize(
    ("mutation", "expected_fragment"),
    [
        ("artifact_hash", "artifact_manifest_sha256"),
        ("source_checksum", "source checksum differs from v5"),
        ("signoff", "must list every final item exactly once"),
        ("relation_direction", "INVALID_RELATION_DOMAIN"),
        ("evidence_text", "SPAN_TEXT_MISMATCH"),
        ("ai_prompt_hash", "prompt template checksum mismatch"),
        ("eligible_gold", "cannot set Gold eligibility"),
        ("reviewer", "provenance must identify this human annotator"),
        ("unknown_field", "schema:candidate_reference:extra_forbidden"),
    ],
)
def test_single_submission_rejects_policy_or_gold_contract_violations(
    single_context, mutation: str, expected_fragment: str
):
    context, _, _ = single_context
    payload = json.loads(_single_submission_bytes(context))
    first = payload["records"][0]
    if mutation == "artifact_hash":
        payload["artifact_manifest_sha256"] = "0" * 64
    elif mutation == "source_checksum":
        first["human_signoff"]["source_sha256"] = "0" * 64
    elif mutation == "signoff":
        first["human_signoff"]["entity_annotation_ids"].pop()
    elif mutation == "relation_direction":
        first["record"]["relations"][0]["relation_type"] = "TREATS"
    elif mutation == "evidence_text":
        first["record"]["evidence"][0]["evidence_text"] = "altered"
    elif mutation == "ai_prompt_hash":
        first["ai_assistance"]["prompt_template_sha256"] = "0" * 64
    elif mutation == "eligible_gold":
        first["record"]["eligibility"] = "ELIGIBLE_VALIDATION"
    elif mutation == "reviewer":
        first["record"]["entities"][0]["provenance"]["review_status"] = "approved"
        first["record"]["entities"][0]["provenance"]["reviewer_id"] = "reviewer-that-does-not-exist"
        first["record"]["entities"][0]["provenance"]["adjudication_decision"] = "accept"
    elif mutation == "unknown_field":
        payload["candidate_reference"] = {"unexpected": True}
    report = validate_single_annotator_submission_bytes(
        json.dumps(payload, ensure_ascii=False).encode("utf-8"), context
    )

    assert report.valid is False
    assert any(expected_fragment in error for error in report.errors)


def test_status_keeps_counts_zero_and_does_not_report_independence(single_context):
    _, v4_root, v5_root = single_context
    status = read_r605_single_annotator_status(
        v5_root,
        parent_artifact_root=v4_root,
        repository_root=REPOSITORY_ROOT,
    )

    assert status["human_reviewed"] == 0
    assert status["human_signoffs"] == 0
    assert status["adjudicated"] == 0
    assert status["eligible_gold"] == 0
    assert status["independence_status"] == "NOT_ESTABLISHED_SINGLE_ANNOTATOR"
    assert status["inter_annotator_agreement"] == "NOT_ESTIMABLE"
    assert status["expert_validation"] == "NOT_ESTABLISHED"
    assert status["r7_final_test"] == "SEALED_NOT_ACCESSED"
