from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from medtext2kg.datasets import r6_05_pilot
from medtext2kg.datasets import r6_05_single_annotator as v5
from medtext2kg.datasets import r6_05_single_annotator_v6 as v6
from medtext2kg.datasets import r6_05_single_annotator_v7 as v7

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = REPOSITORY_ROOT / "scripts" / "r6_05_single_annotator_intake_v2.py"
CLI_SPEC = importlib.util.spec_from_file_location("r605_single_annotator_v2_cli_v7_tests", CLI_PATH)
assert CLI_SPEC is not None and CLI_SPEC.loader is not None
CLI = importlib.util.module_from_spec(CLI_SPEC)
CLI_SPEC.loader.exec_module(CLI)
V6_TESTS_SPEC = importlib.util.spec_from_file_location(
    "r605_v6_submission_fixture_helpers",
    REPOSITORY_ROOT / "tests" / "test_r6_05_single_annotator_v6.py",
)
assert V6_TESTS_SPEC is not None and V6_TESTS_SPEC.loader is not None
V6_TESTS = importlib.util.module_from_spec(V6_TESTS_SPEC)
V6_TESTS_SPEC.loader.exec_module(V6_TESTS)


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
    v5.prepare_r605_single_annotator_artifacts_v5(
        output_root=v5_root,
        parent_artifact_root=v4_root,
        repository_root=REPOSITORY_ROOT,
    )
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
    for record in registry_records:
        record["guideline_sha256"] = v5.R605_V5_HISTORICAL_GUIDELINE_SHA256
    historical_registry = r6_05_pilot._jsonl_bytes(tuple(registry_records))  # noqa: SLF001
    registry_path.write_bytes(historical_registry)
    v5_manifest_path = v5_root / "artifact_manifest.json"
    manifest = json.loads(v5_manifest_path.read_bytes())
    manifest["guideline_sha256"] = v5.R605_V5_HISTORICAL_GUIDELINE_SHA256
    for entry in manifest["entries"]:
        if entry["relative_path"] == "annotator_packet/annotation_guideline.md":
            entry["size_bytes"] = len(historical_guideline)
            entry["sha256"] = hashlib.sha256(historical_guideline).hexdigest()
        elif entry["relative_path"] == "source_registry.jsonl":
            entry["size_bytes"] = len(historical_registry)
            entry["sha256"] = hashlib.sha256(historical_registry).hexdigest()
    v5_manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    manifest_before = v5_manifest_path.read_bytes()
    sources_before = (v5_root / "source_documents.jsonl").read_bytes()
    v6.prepare_r605_single_annotator_artifacts_v6(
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
    yield context, v4_root, v5_root, v6_root
    assert (v5_root / "artifact_manifest.json").read_bytes() == manifest_before
    assert (v5_root / "source_documents.jsonl").read_bytes() == sources_before


@pytest.fixture
def v7_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, v6_context):
    _, v4_root, v5_root, v6_root, *_ = v6_context
    v7_root = tmp_path / "artifact-v7"
    monkeypatch.setattr(v7, "R605_V7_OUTPUT_ROOT", v7_root)
    result = v7.prepare_r605_single_annotator_artifacts_v7(
        output_root=v7_root,
        v6_artifact_root=v6_root,
        v5_artifact_root=v5_root,
        v4_artifact_root=v4_root,
        repository_root=REPOSITORY_ROOT,
    )
    context = v7.load_r605_single_artifact_context_v7(
        v7_root,
        v6_artifact_root=v6_root,
        v5_artifact_root=v5_root,
        v4_artifact_root=v4_root,
        repository_root=REPOSITORY_ROOT,
    )
    return context, v4_root, v5_root, v6_root, v7_root, result


def _verify(root: Path, v4_root: Path, v5_root: Path, v6_root: Path) -> dict:
    return v7.verify_r605_single_annotator_artifacts_v7(
        root,
        v6_artifact_root=v6_root,
        v5_artifact_root=v5_root,
        v4_artifact_root=v4_root,
        repository_root=REPOSITORY_ROOT,
    )


def _v7_submission_bytes(v6_context, v7_context) -> bytes:
    payload = V6_TESTS._submission_payload(v6_context)
    payload.update(
        {
            "artifact_version": "v7",
            "annotator_id": v7.R605_V7_ANNOTATOR_ID,
            "dataset_id": v7_context.dataset_id,
            "artifact_manifest_sha256": v7_context.artifact_manifest_sha256,
            "protocol_id": v7_context.protocol_id,
            "protocol_sha256": v7_context.protocol_sha256,
            "guideline_id": v7_context.guideline_id,
            "guideline_version": v7_context.guideline_version,
            "guideline_sha256": v7_context.guideline_sha256,
            "ai_prompt_template_id": v7_context.ai_prompt_template_id,
            "ai_prompt_template_version": v7_context.ai_prompt_template_version,
            "ai_prompt_template_sha256": v7_context.ai_prompt_template_sha256,
            "gold_contract_id": v7_context.gold_contract_id,
            "gold_contract_version": v7_context.gold_contract_version,
            "ontology_id": v7_context.ontology_id,
            "ontology_version": v7_context.ontology_version,
            "ontology_sha256": v7_context.ontology_sha256,
        }
    )

    def rebind_human_provenance(value):
        if isinstance(value, dict):
            if value.get("source_type") == "human":
                value["annotator_id"] = v7.R605_V7_ANNOTATOR_ID
                value["guideline_version"] = v7.R605_V7_GUIDELINE_VERSION
            for child in value.values():
                rebind_human_provenance(child)
        elif isinstance(value, list):
            for child in value:
                rebind_human_provenance(child)

    for record_submission in payload["records"]:
        record_submission["human_attestation"]["annotator_id"] = v7.R605_V7_ANNOTATOR_ID
        rebind_human_provenance(record_submission["record"])
        ai = record_submission["ai_assistance"]
        if ai["used"]:
            response_bytes = v6._decode_b64(  # noqa: SLF001
                ai["response_bytes_b64"], field_name="response_bytes_b64"
            )
            decisions = [
                {
                    "proposal_id": proposal["proposal_id"],
                    "decision": proposal["decision"],
                    "final_annotation_id": proposal["final_annotation_id"],
                }
                for proposal in ai["proposals"]
            ]
            source_document_id = record_submission["record"]["source_document_id"]
            request_bytes = v7.render_r605_ai_request_bytes_v3(
                v7_context, source_document_id
            )
            record_submission["ai_assistance"] = v6.build_ai_assistance_provenance_v2(
                request_bytes=request_bytes,
                response_bytes=response_bytes,
                decisions=decisions,
                tool=ai["tool"],
                model=ai["model"],
                version=ai["version"],
                generated_at=ai["generated_at"],
                prompt_template_sha256=v7_context.ai_prompt_template_sha256,
            )
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def test_v7_binds_v6_parent_source_and_keeps_all_preparation_counters_zero(v7_artifact):
    context, v4_root, v5_root, v6_root, v7_root, prepared = v7_artifact
    manifest_bytes = (v7_root / "artifact_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    parent_manifest = (v6_root / "artifact_manifest.json").read_bytes()
    source_bytes = (v7_root / "source_documents.jsonl").read_bytes()
    verification = _verify(v7_root, v4_root, v5_root, v6_root)

    assert prepared["valid"] is True
    assert verification["artifact_version"] == "v7"
    assert verification["parent_manifest_sha256"] == hashlib.sha256(parent_manifest).hexdigest()
    assert manifest["parent_manifest_sha256"] == hashlib.sha256(parent_manifest).hexdigest()
    assert source_bytes == (v6_root / "source_documents.jsonl").read_bytes()
    assert manifest["source_documents_sha256"] == hashlib.sha256(source_bytes).hexdigest()
    assert manifest["protocol_sha256"] == hashlib.sha256(
        (v7_root / manifest["protocol_file"]).read_bytes()
    ).hexdigest()
    assert manifest["guideline_sha256"] == hashlib.sha256(
        (v7_root / manifest["guideline_file"]).read_bytes()
    ).hexdigest()
    assert manifest["gold_contract_sha256"] == hashlib.sha256(
        (v7_root / manifest["gold_contract_file"]).read_bytes()
    ).hexdigest()
    assert manifest["ontology_sha256"] == hashlib.sha256(
        (v7_root / manifest["ontology_file"]).read_bytes()
    ).hexdigest()
    assert manifest["annotator_id"] == "HuaNgocThinh"
    assert manifest["annotator_id_status"] == (
        "owner_declared_self_declared_not_cryptographically_authenticated"
    )
    assert manifest["pilot_permission"] == "OPEN_SYNTHETIC_ONLY"
    assert verification["manifest_entry_count"] == 13
    assert verification["source_document_count"] == 104
    assert verification["scenario_family_count"] == 52
    assert verification["authoring_template_count"] == 52
    for key in (
        "human_reviewed",
        "human_self_attestations",
        "annotation_submissions",
        "ai_assisted_documents",
        "recorded_ai_proposals",
        "accepted_ai_proposals",
        "edited_ai_proposals",
        "rejected_ai_proposals",
        "adjudicated",
        "eligible_gold",
    ):
        assert verification[key] == 0


def test_v7_keeps_lineage_internal_and_blank_packet(v7_artifact):
    _, _, _, _, v7_root, _ = v7_artifact
    registry = (v7_root / "source_registry.jsonl").read_text(encoding="utf-8")
    packet = (v7_root / "annotator_packet/documents.jsonl").read_text(encoding="utf-8")
    blank_form = json.loads((v7_root / "annotator_packet/blank_annotation_form.json").read_bytes())

    assert "scenario_family_id" in registry
    assert "authoring_template_id" in registry
    assert "scenario_family_id" not in packet
    assert "authoring_template_id" not in packet
    assert '"annotator_id":"HuaNgocThinh"' in packet
    assert blank_form["human_attestation"]["annotator_id"] == "HuaNgocThinh"
    assert blank_form["human_attestation"]["self_attested"] is False
    assert blank_form["ai_assistance"]["used"] is False
    assert blank_form["ai_assistance"]["proposals"] == []


def test_v7_preserves_ontology_gold_contract_prompt_and_submission_schema(v7_artifact):
    _, _, _, v6_root, v7_root, _ = v7_artifact
    manifest = json.loads((v7_root / "artifact_manifest.json").read_bytes())
    parent_manifest = json.loads((v6_root / "artifact_manifest.json").read_bytes())
    for key in ("ontology_file", "gold_contract_file", "ai_prompt_template_file"):
        assert (v7_root / manifest[key]).read_bytes() == (
            v6_root / parent_manifest[key]
        ).read_bytes()
    assert (v7_root / "submission_schema.json").read_bytes() == (
        v6_root / "submission_schema.json"
    ).read_bytes()


@pytest.mark.parametrize(
    "payload_path",
    [
        "source_documents.jsonl",
        "source_registry.jsonl",
        "annotator_packet/documents.jsonl",
        "annotator_packet/annotation_guideline.md",
        "review_state.json",
    ],
)
def test_v7_rejects_payload_checksum_tampering(v7_artifact, payload_path: str):
    _, v4_root, v5_root, v6_root, v7_root, _ = v7_artifact
    path = v7_root / payload_path
    path.write_bytes(path.read_bytes() + b" ")

    with pytest.raises(v7.R605SingleAnnotatorV7Error, match="checksum mismatch"):
        _verify(v7_root, v4_root, v5_root, v6_root)


def test_v7_rejects_unsafe_manifest_path_and_symlink(v7_artifact):
    _, v4_root, v5_root, v6_root, v7_root, _ = v7_artifact
    manifest_path = v7_root / "artifact_manifest.json"
    manifest_before = manifest_path.read_bytes()
    manifest = json.loads(manifest_before)
    manifest["entries"][0]["relative_path"] = "../escape"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(v7.R605SingleAnnotatorV7Error, match="unsafe relative path"):
        _verify(v7_root, v4_root, v5_root, v6_root)

    manifest_path.write_bytes(manifest_before)
    source = v6_root / "source_documents.jsonl"
    (v7_root / "linked-source.jsonl").symlink_to(source)
    with pytest.raises(v7.R605SingleAnnotatorV7Error, match="symlink"):
        _verify(v7_root, v4_root, v5_root, v6_root)


def test_v7_preparation_refuses_existing_output_root(v7_artifact):
    _, v4_root, v5_root, v6_root, v7_root, _ = v7_artifact
    manifest_before = (v7_root / "artifact_manifest.json").read_bytes()

    with pytest.raises(r6_05_pilot.R605PreparationError, match="already exists"):
        v7.prepare_r605_single_annotator_artifacts_v7(
            output_root=v7_root,
            v6_artifact_root=v6_root,
            v5_artifact_root=v5_root,
            v4_artifact_root=v4_root,
            repository_root=REPOSITORY_ROOT,
        )
    assert (v7_root / "artifact_manifest.json").read_bytes() == manifest_before


def test_v7_preparation_refuses_repository_and_symlink_output_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    v6_context,
):
    _, v4_root, v5_root, v6_root = v6_context
    repository_output = REPOSITORY_ROOT / ".r6-05-v7-test-output-must-not-exist"
    monkeypatch.setattr(v7, "R605_V7_OUTPUT_ROOT", repository_output)
    with pytest.raises(r6_05_pilot.R605PreparationError, match="inside the repository"):
        v7.prepare_r605_single_annotator_artifacts_v7(
            output_root=repository_output,
            v6_artifact_root=v6_root,
            v5_artifact_root=v5_root,
            v4_artifact_root=v4_root,
            repository_root=REPOSITORY_ROOT,
        )
    assert not repository_output.exists()

    external_target = tmp_path / "artifact-target"
    external_target.mkdir()
    symlink_output = tmp_path / "artifact-link"
    symlink_output.symlink_to(external_target, target_is_directory=True)
    monkeypatch.setattr(v7, "R605_V7_OUTPUT_ROOT", symlink_output)
    with pytest.raises(r6_05_pilot.R605PreparationError, match="symlink"):
        v7.prepare_r605_single_annotator_artifacts_v7(
            output_root=symlink_output,
            v6_artifact_root=v6_root,
            v5_artifact_root=v5_root,
            v4_artifact_root=v4_root,
            repository_root=REPOSITORY_ROOT,
        )


def test_v7_staging_is_cleaned_when_prepublication_verification_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, v6_context
):
    _, v4_root, v5_root, v6_root, *_ = v6_context
    output_root = tmp_path / "artifact-v7-failed"
    monkeypatch.setattr(v7, "R605_V7_OUTPUT_ROOT", output_root)

    def fail_verification(*args, **kwargs):
        raise v7.R605SingleAnnotatorV7Error("injected staging verification failure")

    monkeypatch.setattr(v7, "verify_r605_single_annotator_artifacts_v7", fail_verification)
    with pytest.raises(v7.R605SingleAnnotatorV7Error, match="injected"):
        v7.prepare_r605_single_annotator_artifacts_v7(
            output_root=output_root,
            v6_artifact_root=v6_root,
            v5_artifact_root=v5_root,
            v4_artifact_root=v4_root,
            repository_root=REPOSITORY_ROOT,
        )
    assert not output_root.exists()
    assert not list(tmp_path.glob(".artifact-v7-failed.staging-*"))


def test_v7_protocol_opens_only_synthetic_annotation_and_ai_proposals():
    protocol = yaml.safe_load(v7.R605_PROTOCOL_V6_PATH.read_bytes())
    assert v7._validate_protocol_v6(v7.R605_PROTOCOL_V6_PATH.read_bytes()) == protocol
    assert protocol["annotation_workflow"]["annotator"]["stable_id"] == "HuaNgocThinh"
    assert protocol["annotation_workflow"]["annotator"]["id_status"] == "self_declared"
    assert protocol["annotation_workflow"]["ai_role"] == "proposal_only"
    assert protocol["annotation_workflow"]["ai_output_auto_acceptance"] == "prohibited"
    assert protocol["annotation_workflow"]["human_may_accept_edit_or_reject_each_proposal"] is True
    assert protocol["conditions"] == ["B0", "B1", "C0", "C1"]
    assert protocol["sample_size_planning"]["approved_sensitivity_scenario"] == "d_0_30"
    assert protocol["sample_size_planning"]["target_source_units_to_collect"] == 104


@pytest.mark.parametrize(
    "blocked_operation",
    [
        "project_model_inference",
        "clinical_text_inference",
        "training",
        "gpu",
        "calibration",
        "ablation",
        "evaluator_replay",
        "r7_access",
    ],
)
def test_v7_protocol_rejects_opening_blocked_model_or_r7_operation(blocked_operation: str):
    protocol = yaml.safe_load(v7.R605_PROTOCOL_V6_PATH.read_bytes())
    protocol["execution"][blocked_operation] = "authorized"
    with pytest.raises(v7.R605SingleAnnotatorV7Error, match="approved pilot policy"):
        v7._validate_protocol_v6(yaml.safe_dump(protocol).encode("utf-8"))


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("sample_size_planning", "alpha_two_sided", 0.10),
        ("sample_size_planning", "power", 0.90),
        ("sample_size_planning", "planning_cluster_size", 3),
        ("sample_size_planning", "target_source_units_to_collect", 105),
    ],
)
def test_v7_protocol_rejects_changes_to_approved_planning(
    section: str, field: str, value
):
    protocol = yaml.safe_load(v7.R605_PROTOCOL_V6_PATH.read_bytes())
    protocol[section][field] = value
    with pytest.raises(v7.R605SingleAnnotatorV7Error, match="approved pilot policy"):
        v7._validate_protocol_v6(yaml.safe_dump(protocol).encode("utf-8"))


def test_v7_renderer_has_only_approved_synthetic_inputs(v7_artifact):
    context, *_ = v7_artifact
    request = v7.render_r605_ai_request_bytes_v3(context, context.source_documents[0].document_id)
    text = request.decode("utf-8")
    assert context.source_documents[0].source_text in text
    assert "Teacher or Student predictions" in text
    assert "candidate references" in text
    assert "retrieved context" in text
    assert "condition labels" in text
    assert all(label not in text for label in ("B0", "B1", "C0", "C1"))


def test_v7_cli_prepare_and_verify_use_explicit_versioned_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, v6_context, capsys
):
    _, v4_root, v5_root, v6_root, *_ = v6_context
    output_root = tmp_path / "cli-artifact-v7"
    monkeypatch.setattr(v7, "R605_V7_OUTPUT_ROOT", output_root)
    monkeypatch.setattr(CLI, "REPOSITORY_ROOT", REPOSITORY_ROOT)
    arguments = [
        "--v6-artifact-root",
        str(v6_root),
        "--v5-artifact-root",
        str(v5_root),
        "--v4-artifact-root",
        str(v4_root),
    ]

    assert CLI.main(["prepare-v7", "--output-root", str(output_root), *arguments]) == 0
    prepared = json.loads(capsys.readouterr().out)
    assert prepared["artifact_version"] == "v7"
    assert CLI.main(["verify-v7", "--artifact-root", str(output_root), *arguments]) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["artifact_version"] == "v7"


def test_v7_addition_does_not_change_existing_versioned_command_routes():
    assert CLI.parse_args(["prepare-artifact"]).command == "prepare-artifact"
    assert CLI.parse_args(["verify-artifact"]).command == "verify-artifact"
    parsed = CLI.parse_args(["validate", "--submission", "/tmp/submission.json"])
    assert parsed.command == "validate"


def test_v7_submission_v2_validates_all_104_documents_and_ai_decisions(v6_context, v7_artifact):
    v6_context_model = v6_context[0]
    v7_context_model = v7_artifact[0]
    raw_bytes = _v7_submission_bytes(v6_context_model, v7_context_model)

    report = v7.validate_single_annotator_submission_v2_bytes_v7(
        raw_bytes, v7_context_model
    )

    assert report.valid is True, report.errors
    assert report.artifact_version == "v7"
    assert report.annotator_id == "HuaNgocThinh"
    assert report.record_count == 104
    assert report.self_attested_document_count == 104
    assert report.ai_assisted_document_count == 1
    assert report.proposal_count == 3
    assert not report.missing_document_ids
    assert not report.duplicate_document_ids


@pytest.mark.parametrize("mutation", ["missing", "duplicate"])
def test_v7_submission_rejects_missing_or_duplicate_documents(v6_context, v7_artifact, mutation):
    payload = json.loads(_v7_submission_bytes(v6_context[0], v7_artifact[0]))
    if mutation == "missing":
        payload["records"].pop()
    else:
        payload["records"].append(payload["records"][0])

    report = v7.validate_single_annotator_submission_v2_bytes_v7(
        json.dumps(payload, ensure_ascii=False).encode("utf-8"), v7_artifact[0]
    )

    assert report.valid is False
    if mutation == "missing":
        assert report.missing_document_ids
    else:
        assert report.duplicate_document_ids


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("artifact_manifest_sha256", "0" * 64),
        ("protocol_sha256", "0" * 64),
        ("guideline_sha256", "0" * 64),
        ("ai_prompt_template_sha256", "0" * 64),
        ("ontology_sha256", "0" * 64),
    ],
)
def test_v7_submission_rejects_manifest_and_policy_binding_mismatch(
    v6_context, v7_artifact, field: str, value: str
):
    payload = json.loads(_v7_submission_bytes(v6_context[0], v7_artifact[0]))
    payload[field] = value

    report = v7.validate_single_annotator_submission_v2_bytes_v7(
        json.dumps(payload, ensure_ascii=False).encode("utf-8"), v7_artifact[0]
    )

    assert report.valid is False
    assert any(field in error for error in report.errors)


def test_v7_submission_rejects_request_bytes_outside_exact_renderer(v6_context, v7_artifact):
    payload = json.loads(_v7_submission_bytes(v6_context[0], v7_artifact[0]))
    ai = payload["records"][0]["ai_assistance"]
    request_bytes = v6._decode_b64(  # noqa: SLF001
        ai["request_bytes_b64"], field_name="request_bytes_b64"
    ) + b" extra input"
    ai["request_bytes_b64"] = v6.base64.b64encode(request_bytes).decode("ascii")
    ai["request_sha256"] = v6.sha256_bytes(request_bytes)

    report = v7.validate_single_annotator_submission_v2_bytes_v7(
        json.dumps(payload, ensure_ascii=False).encode("utf-8"), v7_artifact[0]
    )

    assert report.valid is False
    assert any("approved v7 renderer" in error for error in report.errors)


@pytest.mark.parametrize("tamper", ["raw_response", "proposal_payload"])
def test_v7_submission_rejects_response_or_proposal_tampering(
    v6_context, v7_artifact, tamper: str
):
    payload = json.loads(_v7_submission_bytes(v6_context[0], v7_artifact[0]))
    ai = payload["records"][0]["ai_assistance"]
    if tamper == "raw_response":
        response_bytes = v6._decode_b64(  # noqa: SLF001
            ai["response_bytes_b64"], field_name="response_bytes_b64"
        )
        raw_response = json.loads(response_bytes)
        raw_response["proposals"][0]["proposal_payload"]["mention"] = "tampered mention"
        response_bytes = (json.dumps(raw_response, ensure_ascii=False, indent=2) + "\n").encode(
            "utf-8"
        )
        ai["response_bytes_b64"] = v6.base64.b64encode(response_bytes).decode("ascii")
        ai["response_sha256"] = v6.sha256_bytes(response_bytes)
    else:
        proposal = ai["proposals"][0]
        proposal["proposal_payload"]["mention"] = "tampered mention"
        proposal["proposal_payload_sha256"] = v6.sha256_bytes(
            v6.canonical_proposal_payload_bytes(proposal["proposal_payload"])
        )

    report = v7.validate_single_annotator_submission_v2_bytes_v7(
        json.dumps(payload, ensure_ascii=False).encode("utf-8"), v7_artifact[0]
    )

    assert report.valid is False
    assert report.errors


def test_v7_submission_rejects_invalid_decision_binding(v6_context, v7_artifact):
    payload = json.loads(_v7_submission_bytes(v6_context[0], v7_artifact[0]))
    payload["records"][0]["ai_assistance"]["proposals"][0]["decision"] = "edit"

    report = v7.validate_single_annotator_submission_v2_bytes_v7(
        json.dumps(payload, ensure_ascii=False).encode("utf-8"), v7_artifact[0]
    )

    assert report.valid is False
    assert any("edit must differ" in error for error in report.errors)


@pytest.mark.parametrize(
    "tamper", ["annotator", "source_checksum", "adjudication", "gold", "mapping"]
)
def test_v7_submission_rejects_wrong_attestation_source_or_gold_state(
    v6_context, v7_artifact, tamper: str
):
    payload = json.loads(_v7_submission_bytes(v6_context[0], v7_artifact[0]))
    first = payload["records"][0]
    if tamper == "annotator":
        first["human_attestation"]["annotator_id"] = "another-person"
    elif tamper == "source_checksum":
        first["human_attestation"]["source_sha256"] = "0" * 64
    elif tamper == "adjudication":
        first["record"]["annotation_status"] = "adjudicated"
    elif tamper == "gold":
        first["record"]["eligibility"] = "ELIGIBLE_VALIDATION"
    else:
        first["record"]["entities"][0]["concept_mapping"]["status"] = "no_mapping"

    report = v7.validate_single_annotator_submission_v2_bytes_v7(
        json.dumps(payload, ensure_ascii=False).encode("utf-8"), v7_artifact[0]
    )

    assert report.valid is False
    assert report.errors


def test_v7_cli_validates_submission_and_keeps_payload_outside_all_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, v6_context, v7_artifact, capsys
):
    _, v4_root, v5_root, v6_root = v6_context
    v7_context_model, _, _, _, v7_root, _ = v7_artifact
    submission_path = tmp_path / "submission-v7.json"
    submission_path.write_bytes(_v7_submission_bytes(v6_context[0], v7_context_model))
    monkeypatch.setattr(CLI, "REPOSITORY_ROOT", REPOSITORY_ROOT)
    arguments = [
        "validate-v7",
        "--submission",
        str(submission_path),
        "--artifact-root",
        str(v7_root),
        "--v6-artifact-root",
        str(v6_root),
        "--v5-artifact-root",
        str(v5_root),
        "--v4-artifact-root",
        str(v4_root),
    ]
    manifest_before = (v7_root / "artifact_manifest.json").read_bytes()

    assert CLI.main(arguments) == 0
    report = json.loads(capsys.readouterr().out)

    assert report["valid"] is True
    assert report["artifact_version"] == "v7"
    assert (v7_root / "artifact_manifest.json").read_bytes() == manifest_before


def test_v7_cli_refuses_submission_inside_artifact_or_through_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    artifact_root = tmp_path / "v7"
    artifact_root.mkdir()
    nested_submission = artifact_root / "submission.json"
    nested_submission.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(CLI, "REPOSITORY_ROOT", REPOSITORY_ROOT)

    assert CLI.main(
        [
            "validate-v7",
            "--submission",
            str(nested_submission),
            "--artifact-root",
            str(artifact_root),
        ]
    ) == 1
    assert "outside immutable artifacts" in capsys.readouterr().err

    external_submission = tmp_path / "external-submission.json"
    external_submission.write_text("{}", encoding="utf-8")
    linked_submission = tmp_path / "linked-submission.json"
    linked_submission.symlink_to(external_submission)
    assert CLI.main(
        [
            "validate-v7",
            "--submission",
            str(linked_submission),
            "--artifact-root",
            str(artifact_root),
        ]
    ) == 1
    assert "refusing symlink" in capsys.readouterr().err


def test_legacy_validate_still_loads_and_calls_only_v6_validator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    submission_path = tmp_path / "v6-submission.json"
    submission_path.write_text("{}", encoding="utf-8")
    marker_context = object()
    calls = []
    fake_report = SimpleNamespace(
        valid=True,
        model_dump_json=lambda indent: '{"artifact_version":"v6","valid":true}',
    )

    def fake_load(artifact_root, **kwargs):
        calls.append(("load-v6", artifact_root))
        return marker_context

    def fake_validate(raw_bytes, context):
        calls.append(("validate-v6", raw_bytes, context))
        return fake_report

    monkeypatch.setattr(CLI, "REPOSITORY_ROOT", REPOSITORY_ROOT)
    monkeypatch.setattr(CLI.v6, "load_r605_single_artifact_context_v6", fake_load)
    monkeypatch.setattr(CLI.v6, "validate_single_annotator_submission_v2_bytes", fake_validate)
    monkeypatch.setattr(
        CLI.v7,
        "validate_single_annotator_submission_v2_bytes_v7",
        lambda *_args, **_kwargs: pytest.fail("legacy validate reached the v7 validator"),
    )

    assert CLI.main(["validate", "--submission", str(submission_path)]) == 0
    capsys.readouterr()
    assert calls[0][0] == "load-v6"
    assert calls[1] == ("validate-v6", b"{}", marker_context)


@pytest.mark.parametrize("blocked_root", ["v7", "v6", "v5", "v4"])
def test_render_request_v7_rejects_output_inside_every_related_artifact_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
    blocked_root: str,
):
    roots = {name: tmp_path / f"artifact-{name}" for name in ("v7", "v6", "v5", "v4")}
    for root in roots.values():
        root.mkdir()
    output = roots[blocked_root] / "rendered-request.txt"
    monkeypatch.setattr(CLI, "REPOSITORY_ROOT", REPOSITORY_ROOT)
    arguments = [
        "render-request-v7",
        "--document-id",
        "fixture-document",
        "--output",
        str(output),
        "--artifact-root",
        str(roots["v7"]),
        "--v6-artifact-root",
        str(roots["v6"]),
        "--v5-artifact-root",
        str(roots["v5"]),
        "--v4-artifact-root",
        str(roots["v4"]),
    ]

    assert CLI.main(arguments) == 1
    assert "immutable artifacts" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("blocked_root", ["v7", "v6", "v5", "v4"])
@pytest.mark.parametrize("blocked_option", ["--request", "--response", "--decisions", "--output"])
def test_build_ai_provenance_rejects_every_path_inside_related_artifact_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
    blocked_root: str,
    blocked_option: str,
):
    roots = {name: tmp_path / f"artifact-{name}" for name in ("v7", "v6", "v5", "v4")}
    for root in roots.values():
        root.mkdir()
    external_root = tmp_path / "external-fixtures"
    external_root.mkdir()
    request = external_root / "request.txt"
    response = external_root / "response.json"
    decisions = external_root / "decisions.json"
    output = external_root / "provenance.json"
    request.write_bytes(b"synthetic request fixture")
    response.write_bytes(b'{"proposals":[]}')
    decisions.write_text('{"decisions":[]}', encoding="utf-8")
    paths = {
        "--request": request,
        "--response": response,
        "--decisions": decisions,
        "--output": output,
    }
    blocked_path = roots[blocked_root] / f"blocked-{blocked_option[2:]}.json"
    if blocked_option != "--output":
        blocked_path.write_bytes(
            b"synthetic request fixture"
            if blocked_option == "--request"
            else b'{"proposals":[]}'
            if blocked_option == "--response"
            else b'{"decisions":[]}'
        )
    paths[blocked_option] = blocked_path
    arguments = [
        "build-ai-provenance",
        "--artifact-root",
        str(roots["v6"]),
        "--v7-artifact-root",
        str(roots["v7"]),
        "--v5-artifact-root",
        str(roots["v5"]),
        "--v4-artifact-root",
        str(roots["v4"]),
        "--request",
        str(paths["--request"]),
        "--response",
        str(paths["--response"]),
        "--decisions",
        str(paths["--decisions"]),
        "--output",
        str(paths["--output"]),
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
    monkeypatch.setattr(CLI, "REPOSITORY_ROOT", REPOSITORY_ROOT)

    assert CLI.main(arguments) == 1
    assert "immutable artifacts" in capsys.readouterr().err
    assert not output.exists()
    assert not blocked_path.exists() if blocked_option == "--output" else blocked_path.is_file()
