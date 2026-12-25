from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from medtext2kg.datasets import r6_05_pilot
from medtext2kg.datasets import r6_05_single_annotator as v5
from medtext2kg.datasets import r6_05_single_annotator_v6 as v6
from medtext2kg.evaluation.gold_contract import (
    GOLD_CONTRACT_V2_ID,
    GOLD_CONTRACT_V2_VERSION,
    GoldEntityV2,
    GoldRelation,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = REPOSITORY_ROOT / "scripts" / "r6_05_single_annotator_intake_v2.py"
CLI_SPEC = importlib.util.spec_from_file_location("r605_single_annotator_v2_cli", CLI_PATH)
assert CLI_SPEC is not None and CLI_SPEC.loader is not None
CLI = importlib.util.module_from_spec(CLI_SPEC)
CLI_SPEC.loader.exec_module(CLI)


@pytest.fixture
def v6_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    v3_root = tmp_path / "artifact-v3"
    v4_root = tmp_path / "artifact-v4"
    v5_root = tmp_path / "artifact-v5"
    v6_root = tmp_path / "artifact-v6"
    monkeypatch.setattr(r6_05_pilot, "R605_V3_OUTPUT_ROOT", v3_root)
    monkeypatch.setattr(r6_05_pilot, "R605_V4_OUTPUT_ROOT", v4_root)
    monkeypatch.setattr(v5, "R605_V5_OUTPUT_ROOT", v5_root)
    monkeypatch.setattr(v6, "R605_V6_OUTPUT_ROOT", v6_root)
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
    v5_result = v5.prepare_r605_single_annotator_artifacts_v5(
        output_root=v5_root,
        parent_artifact_root=v4_root,
        repository_root=REPOSITORY_ROOT,
    )
    assert v5_result["valid"] is True
    historical_guideline_path = v5_root / "annotator_packet/annotation_guideline.md"
    historical_guideline = (
        historical_guideline_path.read_bytes()
        .replace(b"created.\n", b"created.  \n")
        .replace(b"protocol_v4`\n", b"protocol_v4`  \n")
        .replace(b"v3.0.0.\n", b"v3.0.0.  \n")
    )
    assert hashlib.sha256(historical_guideline).hexdigest() == (
        v5.R605_V5_HISTORICAL_GUIDELINE_SHA256
    )
    historical_guideline_path.write_bytes(historical_guideline)
    registry_path = v5_root / "source_registry.jsonl"
    registry_records = r6_05_pilot._read_jsonl(registry_path)  # noqa: SLF001
    for registry_record in registry_records:
        registry_record["guideline_sha256"] = v5.R605_V5_HISTORICAL_GUIDELINE_SHA256
    historical_registry = r6_05_pilot._jsonl_bytes(tuple(registry_records))  # noqa: SLF001
    registry_path.write_bytes(historical_registry)
    v5_manifest_path = v5_root / "artifact_manifest.json"
    v5_manifest = json.loads(v5_manifest_path.read_bytes())
    v5_manifest["guideline_sha256"] = hashlib.sha256(historical_guideline).hexdigest()
    for entry in v5_manifest["entries"]:
        if entry["relative_path"] == "annotator_packet/annotation_guideline.md":
            entry["size_bytes"] = len(historical_guideline)
            entry["sha256"] = hashlib.sha256(historical_guideline).hexdigest()
        elif entry["relative_path"] == "source_registry.jsonl":
            entry["size_bytes"] = len(historical_registry)
            entry["sha256"] = hashlib.sha256(historical_registry).hexdigest()
    v5_manifest_path.write_text(
        json.dumps(v5_manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    v5_manifest_before = (v5_root / "artifact_manifest.json").read_bytes()
    v5_sources = (v5_root / "source_documents.jsonl").read_bytes()
    v6_result = v6.prepare_r605_single_annotator_artifacts_v6(
        output_root=v6_root,
        parent_artifact_root=v5_root,
        v4_artifact_root=v4_root,
        repository_root=REPOSITORY_ROOT,
    )
    context = v6.load_r605_single_artifact_context_v6(
        v6_root,
        parent_artifact_root=v5_root,
        v4_artifact_root=v4_root,
        repository_root=REPOSITORY_ROOT,
    )
    yield context, v4_root, v5_root, v6_root, v6_result, v5_manifest_before, v5_sources
    assert (v5_root / "artifact_manifest.json").read_bytes() == v5_manifest_before
    assert (v5_root / "source_documents.jsonl").read_bytes() == v5_sources


def _provenance(annotator_id: str, annotation_id: str) -> dict[str, Any]:
    return {
        "annotation_id": f"prov-{annotation_id}",
        "source_type": "human",
        "independence": "unknown",
        "annotator_id": annotator_id,
        "annotator_role": "single_annotator_ai_assisted",
        "annotated_at": "2026-12-24T10:00:00+07:00",
        "guideline_version": v6.R605_SINGLE_GUIDELINE_VERSION_V6,
        "review_status": "unreviewed",
        "reviewer_id": None,
        "adjudication_decision": None,
        "adjudicated_at": None,
    }


def _entity_payload(
    source: v5.R605SourceIdentity,
    *,
    annotation_id: str,
    entity_type: str,
    mention: str,
    start: int,
) -> dict[str, Any]:
    payload = {
        "annotation_id": annotation_id,
        "source_document_id": source.document_id,
        "entity_type": entity_type,
        "mention": mention,
        "span": {"start": start, "end": start + len(mention)},
        "concept_mapping": {
            "status": "not_assessed",
            "concept_id": None,
            "ontology_id": None,
            "ontology_version": None,
            "provenance": None,
        },
        "annotation_status": "complete",
        "review_status": "unreviewed",
        "evidence_ids": [f"evidence-{annotation_id}"],
    }
    return GoldEntityV2.model_validate(payload).model_dump(mode="json", exclude={"provenance"})


def _annotated_record(source: v5.R605SourceIdentity, annotator_id: str) -> dict[str, Any]:
    text = source.source_text
    patient_start = text.index("fictional patient")
    disease_start = text.index("hypertension")
    patient_id = "entity-patient-001"
    disease_id = "entity-disease-001"
    relation_id = "relation-has-disease-001"
    patient_evidence = f"evidence-{patient_id}"
    disease_evidence = f"evidence-{disease_id}"
    relation_evidence = "evidence-relation-001"
    entities = [
        {
            **_entity_payload(
                source,
                annotation_id=patient_id,
                entity_type="Patient",
                mention="fictional patient",
                start=patient_start,
            ),
            "provenance": _provenance(annotator_id, patient_id),
        },
        {
            **_entity_payload(
                source,
                annotation_id=disease_id,
                entity_type="Disease",
                mention="hypertension",
                start=disease_start,
            ),
            "provenance": _provenance(annotator_id, disease_id),
        },
    ]
    relation = {
        "annotation_id": relation_id,
        "source_document_id": source.document_id,
        "source_entity_id": patient_id,
        "target_entity_id": disease_id,
        "relation_type": "HAS_DISEASE",
        "annotation_status": "complete",
        "review_status": "unreviewed",
        "evidence_ids": [relation_evidence],
        "provenance": _provenance(annotator_id, relation_id),
    }
    evidence = [
        {
            "evidence_id": patient_evidence,
            "source_document_id": source.document_id,
            "span": {"start": patient_start, "end": patient_start + len("fictional patient")},
            "evidence_text": "fictional patient",
            "entity_annotation_id": patient_id,
            "annotation_status": "complete",
            "review_status": "unreviewed",
            "provenance": _provenance(annotator_id, patient_evidence),
        },
        {
            "evidence_id": disease_evidence,
            "source_document_id": source.document_id,
            "span": {"start": disease_start, "end": disease_start + len("hypertension")},
            "evidence_text": "hypertension",
            "entity_annotation_id": disease_id,
            "annotation_status": "complete",
            "review_status": "unreviewed",
            "provenance": _provenance(annotator_id, disease_evidence),
        },
        {
            "evidence_id": relation_evidence,
            "source_document_id": source.document_id,
            "span": {"start": 0, "end": len(text)},
            "evidence_text": text,
            "relation_annotation_id": relation_id,
            "annotation_status": "complete",
            "review_status": "unreviewed",
            "provenance": _provenance(annotator_id, relation_evidence),
        },
    ]
    return {
        "sample_id": f"sample-{source.document_id}",
        "source_document_id": source.document_id,
        "source_document": {
            "document_id": source.document_id,
            "source_text": text,
            "text_encoding": "unicode_code_points",
            "source_sha256": source.source_sha256,
            "sentences": [],
        },
        "annotation_status": "complete",
        "gold_provenance": _provenance(annotator_id, f"record-{source.document_id}"),
        "entities": entities,
        "relations": [relation],
        "evidence": evidence,
    }


def _empty_record(source: v5.R605SourceIdentity, annotator_id: str) -> dict[str, Any]:
    return {
        "sample_id": f"sample-{source.document_id}",
        "source_document_id": source.document_id,
        "source_document": {
            "document_id": source.document_id,
            "source_text": source.source_text,
            "text_encoding": "unicode_code_points",
            "source_sha256": source.source_sha256,
            "sentences": [],
        },
        "annotation_status": "complete",
        "gold_provenance": _provenance(annotator_id, f"record-{source.document_id}"),
        "entities": [],
        "relations": [],
        "evidence": [],
    }


def _submission_payload(context: v6.R605SingleArtifactContextV6) -> dict[str, Any]:
    annotator_id = "synthetic-test-annotator"
    source = context.source_documents[0]
    record = _annotated_record(source, annotator_id)
    patient_payload = _entity_payload(
        source,
        annotation_id="entity-patient-001",
        entity_type="Patient",
        mention="fictional patient",
        start=source.source_text.index("fictional patient"),
    )
    disease_payload = _entity_payload(
        source,
        annotation_id="entity-disease-001",
        entity_type="Disease",
        mention="high blood pressure",
        start=source.source_text.index("hypertension"),
    )
    relation_payload = GoldRelation.model_validate(record["relations"][0]).model_dump(
        mode="json", exclude={"provenance"}
    )
    raw_proposals = [
        {
            "proposal_id": "proposal-patient",
            "annotation_kind": "entity",
            "proposal_payload": patient_payload,
        },
        {
            "proposal_id": "proposal-disease",
            "annotation_kind": "entity",
            "proposal_payload": disease_payload,
        },
        {
            "proposal_id": "proposal-relation",
            "annotation_kind": "relation",
            "proposal_payload": relation_payload,
        },
    ]
    raw_request = v6.render_r605_ai_request_bytes_v2(context, source.document_id)
    raw_response = (
        json.dumps({"proposals": raw_proposals}, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")
    ai_assistance = v6.build_ai_assistance_provenance_v2(
        request_bytes=raw_request,
        response_bytes=raw_response,
        decisions=[
            {
                "proposal_id": "proposal-patient",
                "decision": "accept",
                "final_annotation_id": "entity-patient-001",
            },
            {
                "proposal_id": "proposal-disease",
                "decision": "edit",
                "final_annotation_id": "entity-disease-001",
            },
            {
                "proposal_id": "proposal-relation",
                "decision": "reject",
                "final_annotation_id": None,
            },
        ],
        tool="unknown",
        model="unknown",
        version="unknown",
        generated_at="2026-12-24T09:59:00+07:00",
        prompt_template_sha256=context.ai_prompt_template_sha256,
    )
    records = []
    for index, item in enumerate(context.source_documents):
        document_record = record if index == 0 else _empty_record(item, annotator_id)
        entity_ids = [entity["annotation_id"] for entity in document_record["entities"]]
        relation_ids = [relation["annotation_id"] for relation in document_record["relations"]]
        evidence_ids = [evidence["evidence_id"] for evidence in document_record["evidence"]]
        records.append(
            {
                "record": document_record,
                "human_attestation": {
                    "self_attested": True,
                    "attested_at": "2026-12-24T10:01:00+07:00",
                    "attestation_type": "self_declared",
                    "annotator_id": annotator_id,
                    "source_sha256": item.source_sha256,
                    "entity_annotation_ids": entity_ids,
                    "relation_annotation_ids": relation_ids,
                    "evidence_ids": evidence_ids,
                },
                "ai_assistance": ai_assistance if index == 0 else {"used": False, "proposals": []},
            }
        )
    return {
        "format_id": v6.R605_SINGLE_SUBMISSION_FORMAT_ID_V2,
        "format_version": v6.R605_SINGLE_SUBMISSION_FORMAT_VERSION_V2,
        "submission_id": "synthetic-test-submission",
        "annotator_id": annotator_id,
        "artifact_version": "v6",
        "dataset_id": context.dataset_id,
        "artifact_manifest_sha256": context.artifact_manifest_sha256,
        "protocol_id": context.protocol_id,
        "protocol_sha256": context.protocol_sha256,
        "guideline_id": context.guideline_id,
        "guideline_version": context.guideline_version,
        "guideline_sha256": context.guideline_sha256,
        "ai_prompt_template_id": context.ai_prompt_template_id,
        "ai_prompt_template_version": context.ai_prompt_template_version,
        "ai_prompt_template_sha256": context.ai_prompt_template_sha256,
        "gold_contract_id": GOLD_CONTRACT_V2_ID,
        "gold_contract_version": GOLD_CONTRACT_V2_VERSION,
        "ontology_id": context.ontology_id,
        "ontology_version": context.ontology_version,
        "ontology_sha256": context.ontology_sha256,
        "records": records,
    }


def _submission_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def test_v6_artifact_is_new_immutable_version_with_v5_source_bytes(v6_context):
    context, _, v5_root, v6_root, result, v5_manifest_before, v5_sources = v6_context
    manifest_bytes = (v6_root / "artifact_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    verification = v6.verify_r605_single_annotator_artifacts_v6(
        v6_root,
        parent_artifact_root=v5_root,
        v4_artifact_root=v5_root.parent / "artifact-v4",
        repository_root=REPOSITORY_ROOT,
    )
    assert result["valid"] is True
    assert verification["artifact_version"] == "v6"
    assert (v6_root / "source_documents.jsonl").read_bytes() == v5_sources
    assert manifest["source_documents_sha256"] == hashlib.sha256(v5_sources).hexdigest()
    assert manifest["protocol_sha256"] == context.protocol_sha256
    assert manifest["guideline_sha256"] == context.guideline_sha256
    assert manifest["ai_prompt_template_sha256"] == context.ai_prompt_template_sha256
    assert manifest["parent_manifest_sha256"] == hashlib.sha256(v5_manifest_before).hexdigest()
    assert all(
        verification[key] == 0
        for key in (
            "human_reviewed",
            "human_self_attestations",
            "ai_assisted_documents",
            "recorded_ai_proposals",
            "adjudicated",
            "eligible_gold",
        )
    )
    packet = (v6_root / "annotator_packet/documents.jsonl").read_text(encoding="utf-8")
    assert "scenario_family_id" not in packet
    assert "authoring_template_id" not in packet
    assert "condition_label" not in packet
    assert v5_manifest_before == (v5_root / "artifact_manifest.json").read_bytes()


def test_prompt_renderer_is_bound_to_allowed_inputs_and_exact_bytes(v6_context):
    context, *_ = v6_context
    source = context.source_documents[0]
    request_bytes = v6.render_r605_ai_request_bytes_v2(context, source.document_id)
    request_text = request_bytes.decode("utf-8")
    assert source.source_text in request_text
    assert "Teacher or Student predictions" in request_text
    assert "candidate references" in request_text
    assert "retrieved context" in request_text
    assert "condition labels" in request_text
    assert all(label not in request_text for label in ("B0", "B1", "C0", "C1"))
    provenance = v6.build_ai_assistance_provenance_v2(
        request_bytes=request_bytes,
        response_bytes=b'{"proposals":[]}',
        decisions=[],
        tool="unknown",
        model="unknown",
        version="unknown",
        generated_at="2026-12-24T09:59:00+07:00",
        prompt_template_sha256=context.ai_prompt_template_sha256,
    )
    assert base64.b64decode(provenance["request_bytes_b64"]) == request_bytes
    assert provenance["request_sha256"] == hashlib.sha256(request_bytes).hexdigest()
    assert provenance["response_sha256"] == hashlib.sha256(b'{"proposals":[]}').hexdigest()
    assert provenance["tool"] == provenance["model"] == provenance["version"] == "unknown"


def test_submission_validates_accept_edit_reject_against_raw_payloads(v6_context):
    context, v4_root, v5_root, _, *_ = v6_context
    payload = _submission_payload(context)
    report = v6.validate_single_annotator_submission_v2_bytes(_submission_bytes(payload), context)
    assert report.valid is True, report.errors
    assert report.self_attested_document_count == 104
    assert report.ai_assisted_document_count == 1
    assert report.proposal_count == 3
    assert report.request_sha256_by_document[context.source_documents[0].document_id]
    assert report.response_sha256_by_document[context.source_documents[0].document_id]
    assert (
        v5.verify_r605_single_annotator_artifacts(
            v5_root, parent_artifact_root=v4_root, repository_root=REPOSITORY_ROOT
        )["artifact_version"]
        == "v5"
    )


@pytest.mark.parametrize(
    "tamper",
    [
        "request_checksum",
        "request_bytes",
        "response_checksum",
        "response_bytes",
        "proposal_checksum",
        "proposal_payload",
        "response_proposal_payload",
    ],
)
def test_submission_rejects_ai_provenance_mismatch(v6_context, tamper: str):
    context, *_ = v6_context
    payload = _submission_payload(context)
    ai = payload["records"][0]["ai_assistance"]
    if tamper == "request_checksum":
        ai["request_sha256"] = "0" * 64
    elif tamper == "request_bytes":
        raw = base64.b64decode(ai["request_bytes_b64"])
        ai["request_bytes_b64"] = base64.b64encode(raw + b" ").decode("ascii")
    elif tamper == "response_checksum":
        ai["response_sha256"] = "0" * 64
    elif tamper == "response_bytes":
        raw = base64.b64decode(ai["response_bytes_b64"])
        ai["response_bytes_b64"] = base64.b64encode(raw + b" ").decode("ascii")
    elif tamper == "proposal_checksum":
        ai["proposals"][0]["proposal_payload_sha256"] = "0" * 64
    elif tamper == "proposal_payload":
        ai["proposals"][0]["proposal_payload"]["mention"] = "changed payload"
    else:
        raw_response = base64.b64decode(ai["response_bytes_b64"]).decode("utf-8")
        raw_payload = json.loads(raw_response)
        raw_payload["proposals"][0]["proposal_payload"]["mention"] = "different raw payload"
        raw_bytes = json.dumps(raw_payload, ensure_ascii=False, indent=2).encode("utf-8")
        ai["response_bytes_b64"] = base64.b64encode(raw_bytes).decode("ascii")
        ai["response_sha256"] = hashlib.sha256(raw_bytes).hexdigest()

    report = v6.validate_single_annotator_submission_v2_bytes(_submission_bytes(payload), context)
    assert report.valid is False
    assert report.errors


@pytest.mark.parametrize(
    ("proposal_index", "decision", "final_annotation_id"),
    [
        (0, "edit", "entity-patient-001"),
        (1, "accept", "entity-disease-001"),
        (2, "reject", "relation-has-disease-001"),
        (0, "accept", "missing-id"),
    ],
)
def test_submission_rejects_invalid_human_decision_binding(
    v6_context,
    proposal_index: int,
    decision: str,
    final_annotation_id: str,
):
    context, *_ = v6_context
    payload = _submission_payload(context)
    ai = payload["records"][0]["ai_assistance"]
    proposal = ai["proposals"][proposal_index]
    proposal["decision"] = decision
    proposal["final_annotation_id"] = final_annotation_id
    report = v6.validate_single_annotator_submission_v2_bytes(_submission_bytes(payload), context)
    assert report.valid is False
    assert report.errors


def test_self_attestation_is_explicit_and_rejects_unassigned_placeholder(v6_context):
    context, *_ = v6_context
    payload = _submission_payload(context)
    payload["annotator_id"] = "unassigned"
    report = v6.validate_single_annotator_submission_v2_bytes(_submission_bytes(payload), context)
    assert report.valid is False
    with pytest.raises(ValueError, match="placeholder"):
        v6.R605HumanSelfAttestationV2.model_validate(
            {
                "self_attested": True,
                "attested_at": "2026-12-24T10:00:00+07:00",
                "attestation_type": "self_declared",
                "annotator_id": "unknown",
                "source_sha256": "0" * 64,
            }
        )


def test_v6_verifier_detects_artifact_payload_tampering(v6_context):
    context, v4_root, v5_root, v6_root, *_ = v6_context
    target = v6_root / "annotator_packet/blank_annotation_form.json"
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(v6.R605SingleAnnotatorV6Error, match="payload checksum mismatch"):
        v6.verify_r605_single_annotator_artifacts_v6(
            v6_root,
            parent_artifact_root=v5_root,
            v4_artifact_root=v4_root,
            repository_root=REPOSITORY_ROOT,
        )
    assert context.artifact_version == "v6"


def test_v6_prepare_refuses_to_overwrite_existing_artifact(v6_context):
    _, v4_root, v5_root, v6_root, *_ = v6_context
    before = (v6_root / "artifact_manifest.json").read_bytes()
    with pytest.raises(ValueError):
        v6.prepare_r605_single_annotator_artifacts_v6(
            output_root=v6_root,
            parent_artifact_root=v5_root,
            v4_artifact_root=v4_root,
            repository_root=REPOSITORY_ROOT,
        )
    assert (v6_root / "artifact_manifest.json").read_bytes() == before


def _cli_build_ai_args(
    *, artifact_root: Path, request: Path, response: Path, decisions: Path, output: Path
) -> list[str]:
    return [
        "build-ai-provenance",
        "--artifact-root",
        str(artifact_root),
        "--request",
        str(request),
        "--response",
        str(response),
        "--decisions",
        str(decisions),
        "--output",
        str(output),
        "--tool",
        "unknown",
        "--model",
        "unknown",
        "--version",
        "unknown",
        "--generated-at",
        "2026-12-24T09:59:00+07:00",
        "--prompt-template-sha256",
        "0" * 64,
    ]


def test_cli_build_ai_provenance_accepts_custom_root_external_paths_and_refuses_overwrite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    artifact_root = tmp_path / "custom-artifact-root"
    artifact_root.mkdir()
    external_root = tmp_path / "external-payloads"
    external_root.mkdir()
    request_path = external_root / "request.txt"
    response_path = external_root / "response.json"
    decisions_path = external_root / "decisions.json"
    output_path = external_root / "provenance.json"
    request_bytes = b"exact prompt bytes\n"
    response_bytes = b'{"proposals":[]}\n'
    request_path.write_bytes(request_bytes)
    response_path.write_bytes(response_bytes)
    decisions_path.write_text('{"decisions":[]}', encoding="utf-8")
    args = _cli_build_ai_args(
        artifact_root=artifact_root,
        request=request_path,
        response=response_path,
        decisions=decisions_path,
        output=output_path,
    )

    assert CLI.main(args) == 0
    result = json.loads(output_path.read_bytes())
    assert base64.b64decode(result["request_bytes_b64"]) == request_bytes
    assert base64.b64decode(result["response_bytes_b64"]) == response_bytes
    assert result["request_sha256"] == hashlib.sha256(request_bytes).hexdigest()
    assert result["response_sha256"] == hashlib.sha256(response_bytes).hexdigest()
    assert "request_sha256" in capsys.readouterr().out

    before = output_path.read_bytes()
    assert CLI.main(args) == 1
    assert output_path.read_bytes() == before


@pytest.mark.parametrize("blocked_option", ["--request", "--response", "--decisions", "--output"])
def test_cli_build_ai_provenance_rejects_every_path_inside_custom_artifact_root(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    blocked_option: str,
):
    artifact_root = tmp_path / "custom-artifact-root"
    artifact_root.mkdir()
    external_root = tmp_path / "external-payloads"
    external_root.mkdir()
    valid_request = external_root / "request.txt"
    valid_response = external_root / "response.json"
    valid_decisions = external_root / "decisions.json"
    valid_output = external_root / "provenance.json"
    valid_request.write_bytes(b"prompt")
    valid_response.write_bytes(b'{"proposals":[]}')
    valid_decisions.write_text('{"decisions":[]}', encoding="utf-8")
    blocked_path = artifact_root / f"blocked-{blocked_option[2:]}.json"
    if blocked_option != "--output":
        blocked_path.write_bytes(
            b"prompt"
            if blocked_option == "--request"
            else b'{"proposals":[]}'
            if blocked_option == "--response"
            else b'{"decisions":[]}'
        )
    paths = {
        "--request": valid_request,
        "--response": valid_response,
        "--decisions": valid_decisions,
        "--output": valid_output,
    }
    paths[blocked_option] = blocked_path

    assert (
        CLI.main(
            _cli_build_ai_args(
                artifact_root=artifact_root,
                request=paths["--request"],
                response=paths["--response"],
                decisions=paths["--decisions"],
                output=paths["--output"],
            )
        )
        == 1
    )
    assert "immutable artifacts" in capsys.readouterr().err
    assert not valid_output.exists()


def test_cli_build_ai_provenance_still_rejects_default_artifact_root_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    external_root = tmp_path / "external-payloads"
    external_root.mkdir()
    valid_response = external_root / "response.json"
    valid_decisions = external_root / "decisions.json"
    valid_output = external_root / "provenance.json"
    valid_response.write_bytes(b'{"proposals":[]}')
    valid_decisions.write_text('{"decisions":[]}', encoding="utf-8")
    default_root = v6.R605_V6_OUTPUT_ROOT
    blocked_request = default_root / "not-a-real-request.json"
    args = _cli_build_ai_args(
        artifact_root=default_root,
        request=blocked_request,
        response=valid_response,
        decisions=valid_decisions,
        output=valid_output,
    )
    args.remove("--artifact-root")
    args.remove(str(default_root))

    assert CLI.main(args) == 1
    assert "immutable artifacts" in capsys.readouterr().err
    assert not valid_output.exists()


@pytest.mark.parametrize("bad_path_kind", ["relative", "repository", "symlink"])
def test_cli_build_ai_provenance_keeps_external_path_safety_checks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad_path_kind: str,
):
    artifact_root = tmp_path / "custom-artifact-root"
    artifact_root.mkdir()
    external_root = tmp_path / "external-payloads"
    external_root.mkdir()
    valid_request = external_root / "request.txt"
    valid_response = external_root / "response.json"
    valid_decisions = external_root / "decisions.json"
    valid_output = external_root / "provenance.json"
    valid_request.write_bytes(b"prompt")
    valid_response.write_bytes(b'{"proposals":[]}')
    valid_decisions.write_text('{"decisions":[]}', encoding="utf-8")

    if bad_path_kind == "relative":
        blocked_request = Path("README.md")
    elif bad_path_kind == "repository":
        blocked_request = REPOSITORY_ROOT / "README.md"
    else:
        blocked_request = external_root / "request-symlink.txt"
        blocked_request.symlink_to(valid_request)

    assert (
        CLI.main(
            _cli_build_ai_args(
                artifact_root=artifact_root,
                request=blocked_request,
                response=valid_response,
                decisions=valid_decisions,
                output=valid_output,
            )
        )
        == 1
    )
    error = capsys.readouterr().err
    if bad_path_kind == "relative":
        assert "absolute" in error
    elif bad_path_kind == "repository":
        assert "outside Git" in error
    else:
        assert "symlink" in error
    assert not valid_output.exists()
