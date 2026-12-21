"""Hermetic Track A integration and scientific-acceptance gate tests."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from medtext2kg.evaluation import (
    AcceptanceMode,
    AcceptancePlan,
    AcceptanceStatus,
    ComparisonInput,
    GoldDataset,
    ScientificEvaluationScope,
    ScientificMethodology,
    capture_source_content_snapshot,
    compute_acceptance_plan_identity,
    configured_protocol_input_paths,
    execute_acceptance,
    holm_bonferroni,
    load_acceptance_plan,
    register_authorized_dataset,
    register_authorized_prediction,
    unregister_authorized_dataset,
    unregister_authorized_prediction,
    validate_acceptance_plan,
    validate_protocol_document,
    verify_runtime_ontology_parity,
)
from medtext2kg.evaluation.provenance import (
    load_evaluation_manifest_json,
    verify_manifest_artifacts,
)
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from medtext2kg.student.models import StudentPrediction, StudentPredictionStatus
from medtext2kg.validation.ontology_validator import OntologyValidator

pytestmark = pytest.mark.hermetic

FIXTURE = Path(__file__).parent / "fixtures" / "r5_05_03_valid_gold.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_synthetic_inputs(tmp_path: Path) -> tuple[Path, Path, GoldDataset]:
    gold_path = tmp_path / "synthetic_gold.json"
    prediction_path = tmp_path / "synthetic_predictions.jsonl"
    gold_path.write_bytes(FIXTURE.read_bytes())
    dataset = GoldDataset.model_validate_json(gold_path.read_text(encoding="utf-8"))
    validator = OntologyValidator()
    prediction_lines: list[str] = []
    for record in dataset.records:
        entity_ids: dict[str, str] = {}
        entities: list[MedicalEntity] = []
        for gold_entity in record.entities:
            prediction_id = f"prediction-{gold_entity.annotation_id}"
            entity_ids[gold_entity.annotation_id] = prediction_id
            entities.append(
                MedicalEntity(
                    id=prediction_id,
                    type=gold_entity.entity_type,
                    surface_form=gold_entity.mention,
                    canonical_name=gold_entity.canonical_name,
                    concept_id=(
                        gold_entity.concept_mapping.concept_id
                        if gold_entity.concept_mapping
                        and gold_entity.concept_mapping.status == "mapped"
                        else None
                    ),
                    provenance={
                        "document_id": record.source_document_id,
                        "sentence_id": gold_entity.sentence_id,
                        "text_span": (gold_entity.span.start, gold_entity.span.end),
                    },
                )
            )
        relations: list[MedicalRelation] = []
        for gold_relation in record.relations:
            context = gold_relation.context
            relations.append(
                MedicalRelation(
                    id=f"prediction-{gold_relation.annotation_id}",
                    source=entity_ids[gold_relation.source_entity_id],
                    relation=gold_relation.relation_type,
                    target=entity_ids[gold_relation.target_entity_id],
                    negated=bool(context and context.negation != "affirmed"),
                    temporal=context.temporality if context else None,
                    provenance={"document_id": record.source_document_id},
                )
            )
        graph = GraphIR(
            document_id=record.source_document_id,
            entities=entities,
            relations=relations,
        )
        validation = validator.validate(graph)
        assert validation.is_valid
        prediction_lines.append(
            StudentPrediction(
                sample_id=record.sample_id,
                status=StudentPredictionStatus.VALID,
                graph=graph,
                validation=validation,
                latency_ms=1.0,
            ).model_dump_json()
        )
    prediction_path.write_text("\n".join(prediction_lines) + "\n", encoding="utf-8")
    return gold_path, prediction_path, dataset


def _hermetic_plan(dataset: GoldDataset, gold: Path, predictions: Path) -> AcceptancePlan:
    return AcceptancePlan(
        plan_id="synthetic_track_a",
        mode=AcceptanceMode.HERMETIC,
        synthetic_fixture=True,
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.dataset_version,
        split="validation",
        eligibility="ELIGIBLE_VALIDATION",
        model_name="synthetic-offline-model",
        dataset_sha256=_sha256(gold),
        prediction_sha256=_sha256(predictions),
    )


def _test_methodology() -> ScientificMethodology:
    scope = ScientificEvaluationScope(
        scope_id="synthetic-acceptance-scope",
        applicable_entity_types=("Symptom",),
        exhaustive_entity_types=("Symptom",),
        provenance_reference="synthetic-test-only",
    )
    return ScientificMethodology(
        methodology_id="synthetic_scientific_methodology",
        methodology_version="1.0.0",
        evaluation_scope=scope,
        scope_provenance="synthetic-test-only",
        parent_cluster_mapping_identity="synthetic-parent-map",
        comparison_family_identity="synthetic-family",
    )


def _scientific_test_plan(tmp_path: Path) -> AcceptancePlan:
    document = tmp_path / "protocol.md"
    source, matrix = configured_protocol_input_paths()
    document.write_text(
        source.read_text(encoding="utf-8").replace("DRAFT — PENDING OWNER APPROVAL", "APPROVED"),
        encoding="utf-8",
    )
    (tmp_path / matrix.name).write_text(matrix.read_text(encoding="utf-8"), encoding="utf-8")
    digest = _sha256(document)
    plan = AcceptancePlan(
        plan_id="scientific_test_plan",
        mode=AcceptanceMode.SCIENTIFIC,
        synthetic_fixture=False,
        protocol_document=str(document),
        protocol_document_sha256=digest,
        protocol_status="APPROVED",
        dataset_id="approved_validation_dataset",
        dataset_version="1.0.0",
        split="validation",
        eligibility="ELIGIBLE_VALIDATION",
        dataset_sha256="1" * 64,
        prediction_sha256="2" * 64,
        model_name="approved-model",
        ontology_identity="ontology-v1",
        index_identity="index-v1",
        permitted_artifact_paths=(str(tmp_path / "gold.json"), str(tmp_path / "pred.jsonl")),
        approval_record_sha256="3" * 64,
        scientific_methodology=_test_methodology(),
    )
    return plan.model_copy(update={"plan_identity_sha256": compute_acceptance_plan_identity(plan)})


def _trusted_approval_for_plan(plan: AcceptancePlan, tmp_path: Path) -> tuple[AcceptancePlan, Path]:
    record_path = tmp_path / "trusted-approval.json"
    payload = {
        "approval_record_id": "synthetic-owner-record",
        "approval_scope": "scientific_acceptance",
        "approval_status": "APPROVED",
        "approved_plan_identity_sha256": plan.plan_identity_sha256,
        "protocol_id": plan.protocol_id,
        "protocol_version": plan.protocol_version,
        "protocol_document_sha256": plan.protocol_document_sha256,
        "dataset_id": plan.dataset_id,
        "dataset_version": plan.dataset_version,
        "eligibility": plan.eligibility,
        "dataset_sha256": plan.dataset_sha256,
        "prediction_sha256": plan.prediction_sha256,
        "model_name": plan.model_name,
        "model_revision": plan.model_revision,
        "prompt_version": plan.prompt_version,
        "adapter_id": plan.adapter_id,
        "adapter_sha256": plan.adapter_sha256,
        "tokenizer_revision": plan.tokenizer_revision,
        "ontology_identity": plan.ontology_identity,
        "index_identity": plan.index_identity,
        "permitted_artifact_paths": list(plan.permitted_artifact_paths),
    }
    record_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return plan.model_copy(update={"approval_record_sha256": _sha256(record_path)}), record_path


def test_protocol_structural_validation_is_draft_and_machine_checkable():
    validation = validate_protocol_document()
    assert validation.structural_valid is True
    assert validation.protocol_id == "r5_05_scientific_evaluation_protocol_v1"
    assert validation.protocol_version == "1.0.1"
    assert validation.document_status == "DRAFT_PENDING_OWNER_APPROVAL"
    assert validation.owner_approved is False


def test_external_protocol_inputs_are_checksum_pinned_and_fail_closed(monkeypatch, tmp_path):
    source, source_matrix = configured_protocol_input_paths()
    protocol = tmp_path / "protocol.md"
    matrix = tmp_path / "metric-matrix.md"
    protocol.write_bytes(source.read_bytes())
    matrix.write_bytes(source_matrix.read_bytes())
    protocol_sha = _sha256(protocol)
    matrix_sha = _sha256(matrix)
    monkeypatch.setenv("R5_ACCEPTANCE_PROTOCOL_DOCUMENT", str(protocol))
    monkeypatch.setenv("R5_ACCEPTANCE_PROTOCOL_DOCUMENT_SHA256", protocol_sha)
    monkeypatch.setenv("R5_ACCEPTANCE_METRIC_MATRIX_DOCUMENT", str(matrix))
    monkeypatch.setenv("R5_ACCEPTANCE_METRIC_MATRIX_DOCUMENT_SHA256", matrix_sha)

    configured_protocol, configured_matrix = configured_protocol_input_paths()
    assert configured_protocol == protocol
    assert configured_matrix == matrix
    validation = validate_protocol_document()
    assert validation.structural_valid is True
    assert validation.document_sha256 == protocol_sha
    plan = AcceptancePlan(
        plan_id="external_protocol_default",
        mode=AcceptanceMode.HERMETIC,
        synthetic_fixture=True,
        dataset_id="synthetic-dataset",
        dataset_version="1.0.0",
        split="validation",
        eligibility="ELIGIBLE_VALIDATION",
        model_name="synthetic-model",
    )
    assert plan.protocol_document == str(protocol)
    assert plan.protocol_document_sha256 == protocol_sha
    assert validate_acceptance_plan(plan).document_sha256 == protocol_sha

    matrix.write_bytes(matrix.read_bytes() + b"\nchanged\n")
    with pytest.raises(RuntimeError, match="METRIC_MATRIX_CHECKSUM_MISMATCH"):
        validate_protocol_document(
            protocol,
            expected_sha256=protocol_sha,
            metric_matrix_path=matrix,
            metric_matrix_expected_sha256=matrix_sha,
        )


def test_external_protocol_configuration_rejects_incomplete_environment(monkeypatch):
    monkeypatch.setenv("R5_ACCEPTANCE_PROTOCOL_DOCUMENT", "/tmp/protocol.md")
    monkeypatch.delenv("R5_ACCEPTANCE_PROTOCOL_DOCUMENT_SHA256", raising=False)
    monkeypatch.delenv("R5_ACCEPTANCE_METRIC_MATRIX_DOCUMENT", raising=False)
    monkeypatch.delenv("R5_ACCEPTANCE_METRIC_MATRIX_DOCUMENT_SHA256", raising=False)

    with pytest.raises(RuntimeError, match="PROTOCOL_EXTERNAL_INPUT_CONFIGURATION_INCOMPLETE"):
        configured_protocol_input_paths()


def test_protocol_checksum_and_plan_metric_contract_fail_closed(tmp_path: Path):
    with pytest.raises(RuntimeError, match="PROTOCOL_DOCUMENT_CHECKSUM_MISMATCH"):
        validate_protocol_document(expected_sha256="0" * 64)
    payload = {
        "plan_id": "synthetic_bad_metrics",
        "mode": "hermetic",
        "synthetic_fixture": True,
        "dataset_id": "synthetic_dataset",
        "dataset_version": "1.0.0",
        "split": "validation",
        "eligibility": "ELIGIBLE_VALIDATION",
        "model_name": "synthetic",
        "required_metrics": ["invented_metric"],
    }
    plan_path = tmp_path / "bad-plan.yaml"
    plan_path.write_text("required_metrics:\n  - invented_metric\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="ACCEPTANCE_PLAN_INVALID"):
        load_acceptance_plan(plan_path)
    with pytest.raises(ValidationError, match="required_metrics"):
        AcceptancePlan.model_validate(payload)


def test_arbitrary_owner_approval_field_is_rejected(tmp_path: Path):
    plan_path = tmp_path / "self-authorized.yaml"
    plan_path.write_text(
        """
plan_id: synthetic_self_authorized
mode: hermetic
synthetic_fixture: true
dataset_id: synthetic_dataset
dataset_version: 1.0.0
split: validation
eligibility: ELIGIBLE_VALIDATION
model_name: synthetic
owner_approved: true
""",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="ACCEPTANCE_PLAN_INVALID"):
        load_acceptance_plan(plan_path)


def test_scientific_mode_requires_external_owner_anchor_before_payload_access(tmp_path: Path):
    document_sha = validate_protocol_document().document_sha256
    plan = AcceptancePlan(
        plan_id="scientific_owner_gate",
        mode=AcceptanceMode.SCIENTIFIC,
        dataset_id="approved_validation_dataset",
        dataset_version="1.0.0",
        split="validation",
        eligibility="ELIGIBLE_VALIDATION",
        model_name="approved-model",
        protocol_status="APPROVED",
        protocol_document_sha256=document_sha,
        dataset_sha256="1" * 64,
        prediction_sha256="2" * 64,
        approval_record_sha256="3" * 64,
        scientific_methodology=_test_methodology(),
    )
    result = execute_acceptance(
        plan,
        gold_path=tmp_path / "sealed" / "gold.json",
        prediction_path=tmp_path / "sealed" / "predictions.jsonl",
        output_dir=tmp_path / "out",
        trusted_approval_anchor="3" * 64,
    )
    assert result.status is AcceptanceStatus.BLOCKED
    assert result.failure_code == "PROTOCOL_OWNER_APPROVAL_REQUIRED"
    assert not (tmp_path / "sealed" / "gold.json").exists()


def test_scientific_plan_identity_binds_changed_inputs_and_paths(tmp_path: Path):
    plan, approval_path = _trusted_approval_for_plan(_scientific_test_plan(tmp_path), tmp_path)
    from medtext2kg.evaluation.acceptance import validate_acceptance_plan

    validation = validate_acceptance_plan(
        plan,
        trusted_approval_anchor=plan.approval_record_sha256,
        trusted_plan_identity=plan.plan_identity_sha256,
        trusted_approval_record_path=approval_path,
    )
    assert validation.owner_approved is True
    changed = plan.model_copy(update={"dataset_version": "2.0.0"})
    with pytest.raises(RuntimeError, match="ACCEPTANCE_PLAN_IDENTITY_MISMATCH"):
        validate_acceptance_plan(
            changed,
            trusted_approval_anchor=plan.approval_record_sha256,
            trusted_plan_identity=plan.plan_identity_sha256,
            trusted_approval_record_path=approval_path,
        )
    with pytest.raises(RuntimeError, match="APPROVAL_PLAN_IDENTITY_MISMATCH"):
        validate_acceptance_plan(
            changed.model_copy(
                update={"plan_identity_sha256": compute_acceptance_plan_identity(changed)}
            ),
            trusted_approval_anchor=plan.approval_record_sha256,
            trusted_approval_record_path=approval_path,
        )


def test_protocol_document_mutation_cannot_reuse_trusted_plan_identity(tmp_path: Path):
    plan, approval_path = _trusted_approval_for_plan(_scientific_test_plan(tmp_path), tmp_path)
    changed_document = tmp_path / "changed_protocol.md"
    changed_document.write_text(
        Path(plan.protocol_document).read_text(encoding="utf-8") + "\nChanged semantics.\n",
        encoding="utf-8",
    )
    changed = plan.model_copy(
        update={
            "protocol_document": str(changed_document),
            "protocol_document_sha256": _sha256(changed_document),
        }
    )
    from medtext2kg.evaluation.acceptance import validate_acceptance_plan

    with pytest.raises(RuntimeError, match="ACCEPTANCE_PLAN_IDENTITY_MISMATCH"):
        validate_acceptance_plan(
            changed,
            trusted_approval_anchor=plan.approval_record_sha256,
            trusted_plan_identity=plan.plan_identity_sha256,
            trusted_approval_record_path=approval_path,
        )


def test_recomputed_modified_protocol_and_plan_cannot_reuse_original_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    plan, approval_path = _trusted_approval_for_plan(_scientific_test_plan(tmp_path), tmp_path)
    from medtext2kg.evaluation.acceptance import validate_acceptance_plan

    original_validation = validate_acceptance_plan(
        plan,
        trusted_approval_anchor=plan.approval_record_sha256,
        trusted_plan_identity=plan.plan_identity_sha256,
        trusted_approval_record_path=approval_path,
    )
    assert original_validation.owner_approved is True
    original_approval_bytes = approval_path.read_bytes()
    original_approval_checksum = plan.approval_record_sha256
    original_protocol_checksum = plan.protocol_document_sha256
    original_plan_identity = plan.plan_identity_sha256

    changed_document = tmp_path / "recomputed_changed_protocol.md"
    changed_document.write_bytes(
        Path(plan.protocol_document).read_bytes() + b"\nChanged protocol semantics.\n"
    )
    changed_protocol_checksum = _sha256(changed_document)
    modified = plan.model_copy(
        update={
            "protocol_document": str(changed_document),
            "protocol_document_sha256": changed_protocol_checksum,
        }
    )
    modified = modified.model_copy(
        update={"plan_identity_sha256": compute_acceptance_plan_identity(modified)}
    )

    assert changed_protocol_checksum != original_protocol_checksum
    assert modified.plan_identity_sha256 != original_plan_identity
    assert modified.approval_record_sha256 == original_approval_checksum
    assert approval_path.read_bytes() == original_approval_bytes

    protected_payloads = {
        Path(path).expanduser().resolve() for path in plan.permitted_artifact_paths
    }
    protected_reads: list[Path] = []
    original_read_bytes = Path.read_bytes

    def track_protected_reads(path: Path) -> bytes:
        if path.resolve() in protected_payloads:
            protected_reads.append(path.resolve())
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", track_protected_reads)
    with pytest.raises(RuntimeError, match="TRUSTED_PLAN_IDENTITY_MISMATCH"):
        validate_acceptance_plan(
            modified,
            trusted_approval_anchor=original_approval_checksum,
            trusted_plan_identity=modified.plan_identity_sha256,
            trusted_approval_record_path=approval_path,
        )
    assert protected_reads == []


def test_recomputed_modified_methodology_cannot_reuse_original_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    plan, approval_path = _trusted_approval_for_plan(_scientific_test_plan(tmp_path), tmp_path)
    changed_methodology = plan.scientific_methodology.model_copy(
        update={"comparison_family_identity": "changed-after-approval"}
    )
    modified = plan.model_copy(update={"scientific_methodology": changed_methodology})
    modified = modified.model_copy(
        update={"plan_identity_sha256": compute_acceptance_plan_identity(modified)}
    )
    protected_payloads = {
        Path(path).expanduser().resolve() for path in plan.permitted_artifact_paths
    }
    protected_reads: list[Path] = []
    original_read_bytes = Path.read_bytes

    def track_protected_reads(path: Path) -> bytes:
        if path.resolve() in protected_payloads:
            protected_reads.append(path.resolve())
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", track_protected_reads)
    from medtext2kg.evaluation.acceptance import validate_acceptance_plan

    with pytest.raises(RuntimeError, match="TRUSTED_PLAN_IDENTITY_MISMATCH"):
        validate_acceptance_plan(
            modified,
            trusted_approval_anchor=plan.approval_record_sha256,
            trusted_plan_identity=modified.plan_identity_sha256,
            trusted_approval_record_path=approval_path,
        )
    assert protected_reads == []


def test_recomputed_modified_plan_cannot_reuse_original_approval(tmp_path: Path):
    plan, approval_path = _trusted_approval_for_plan(_scientific_test_plan(tmp_path), tmp_path)
    modified = plan.model_copy(update={"dataset_version": "9.9.9"})
    modified = modified.model_copy(
        update={"plan_identity_sha256": compute_acceptance_plan_identity(modified)}
    )
    from medtext2kg.evaluation.acceptance import validate_acceptance_plan

    with pytest.raises(RuntimeError, match="TRUSTED_PLAN_IDENTITY_MISMATCH"):
        validate_acceptance_plan(
            modified,
            trusted_approval_anchor=plan.approval_record_sha256,
            trusted_plan_identity=modified.plan_identity_sha256,
            trusted_approval_record_path=approval_path,
        )


@pytest.mark.parametrize(
    "field",
    ["prediction_sha256", "permitted_artifact_paths", "inference_config"],
)
def test_approval_scope_binds_prediction_paths_and_configuration(tmp_path: Path, field: str):
    plan, approval_path = _trusted_approval_for_plan(_scientific_test_plan(tmp_path), tmp_path)
    updates = {
        "prediction_sha256": "4" * 64,
        "permitted_artifact_paths": (
            str(tmp_path / "changed-gold"),
            str(tmp_path / "changed-pred"),
        ),
        "inference_config": {"temperature": 0.9},
    }
    modified = plan.model_copy(update={field: updates[field]})
    modified = modified.model_copy(
        update={"plan_identity_sha256": compute_acceptance_plan_identity(modified)}
    )
    from medtext2kg.evaluation.acceptance import validate_acceptance_plan

    with pytest.raises(RuntimeError, match="TRUSTED_PLAN_IDENTITY_MISMATCH"):
        validate_acceptance_plan(
            modified,
            trusted_approval_anchor=plan.approval_record_sha256,
            trusted_plan_identity=modified.plan_identity_sha256,
            trusted_approval_record_path=approval_path,
        )


def test_approval_record_checksum_and_self_reference_fail_closed(tmp_path: Path):
    plan, approval_path = _trusted_approval_for_plan(_scientific_test_plan(tmp_path), tmp_path)
    approval_path.write_text(approval_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    from medtext2kg.evaluation.acceptance import validate_acceptance_plan

    with pytest.raises(RuntimeError, match="APPROVAL_RECORD_CHECKSUM_MISMATCH"):
        validate_acceptance_plan(
            plan,
            trusted_plan_identity=plan.plan_identity_sha256,
            trusted_approval_record_path=approval_path,
        )
    self_ref = tmp_path / "self-ref.json"
    payload = json.loads(approval_path.read_text(encoding="utf-8"))
    payload["content_sha256"] = "a" * 64
    self_ref.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="TRUSTED_APPROVAL_RECORD_SELF_REFERENCE"):
        validate_acceptance_plan(
            plan,
            trusted_approval_anchor=plan.approval_record_sha256,
            trusted_plan_identity=plan.plan_identity_sha256,
            trusted_approval_record_path=self_ref,
        )


def test_missing_trusted_approval_record_and_scientific_execution_block(tmp_path: Path):
    plan, approval_path = _trusted_approval_for_plan(_scientific_test_plan(tmp_path), tmp_path)
    from medtext2kg.evaluation.acceptance import validate_acceptance_plan

    with pytest.raises(RuntimeError, match="TRUSTED_APPROVAL_RECORD_REQUIRED"):
        validate_acceptance_plan(
            plan,
            trusted_approval_anchor=plan.approval_record_sha256,
            trusted_plan_identity=plan.plan_identity_sha256,
        )
    result = execute_acceptance(
        plan,
        gold_path=tmp_path / "gold.json",
        prediction_path=tmp_path / "pred.jsonl",
        output_dir=tmp_path / "output",
        trusted_approval_anchor=plan.approval_record_sha256,
        trusted_plan_identity=plan.plan_identity_sha256,
        trusted_approval_record_path=approval_path,
    )
    assert result.failure_code == "SCIENTIFIC_ACCEPTANCE_REQUIRES_OWNER_DATA_EXECUTION"


def test_scientific_comparison_requires_separately_authorized_snapshots(tmp_path: Path):
    plan, approval_path = _trusted_approval_for_plan(_scientific_test_plan(tmp_path), tmp_path)
    result = execute_acceptance(
        plan,
        gold_path=tmp_path / "gold.json",
        prediction_path=tmp_path / "pred.jsonl",
        output_dir=tmp_path / "output",
        trusted_approval_anchor=plan.approval_record_sha256,
        trusted_plan_identity=plan.plan_identity_sha256,
        trusted_approval_record_path=approval_path,
        comparisons=(ComparisonInput(comparison_id="unbound"),),
    )
    assert result.failure_code == "SCIENTIFIC_COMPARISON_AUTHORIZATION_REQUIRED"


def test_source_content_identity_is_deterministic_and_order_independent(tmp_path: Path):
    (tmp_path / "a.py").write_text("alpha", encoding="utf-8")
    (tmp_path / "b.py").write_text("beta", encoding="utf-8")
    first = capture_source_content_snapshot(
        tmp_path, source_scope=("a.py", "b.py"), protected_identities={}
    )
    reordered = capture_source_content_snapshot(
        tmp_path, source_scope=("b.py", "a.py"), protected_identities={}
    )
    assert first.aggregate_sha256 == reordered.aggregate_sha256
    assert first.verification_status == "verified"
    (tmp_path / "a.py").write_text("changed", encoding="utf-8")
    changed = capture_source_content_snapshot(
        tmp_path, source_scope=("a.py", "b.py"), protected_identities={}
    )
    assert changed.aggregate_sha256 != first.aggregate_sha256


def test_source_content_identity_detects_missing_and_unsafe_scope(tmp_path: Path):
    (tmp_path / "present.py").write_text("present", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SOURCE_SNAPSHOT_UNAVAILABLE"):
        capture_source_content_snapshot(
            tmp_path, source_scope=("present.py", "missing.py"), protected_identities={}
        )
    with pytest.raises(RuntimeError, match="SOURCE_SNAPSHOT_PATH_UNSAFE"):
        capture_source_content_snapshot(
            tmp_path, source_scope=("../outside.py",), protected_identities={}
        )


def test_acceptance_output_records_verified_source_content_scope(tmp_path: Path):
    gold, predictions, dataset = _write_synthetic_inputs(tmp_path)
    register_authorized_dataset(
        gold, dataset_id=dataset.dataset_id, dataset_version=dataset.dataset_version
    )
    register_authorized_prediction(predictions, dataset_id=dataset.dataset_id)
    try:
        result = execute_acceptance(
            _hermetic_plan(dataset, gold, predictions),
            gold_path=gold,
            prediction_path=predictions,
            output_dir=tmp_path / "output",
        )
    finally:
        unregister_authorized_dataset(gold)
        unregister_authorized_prediction(predictions)
    assert result.source_snapshot["content_verification"] == "verified"
    assert result.source_snapshot["content_identity"] == result.source_snapshot["identity"]
    assert set(result.source_snapshot["scope"]) == {
        "scripts/run_r5_05_acceptance.py",
        "src/medtext2kg/evaluation/__init__.py",
        "src/medtext2kg/evaluation/acceptance.py",
        "tests/test_r5_05_07_integration.py",
        "scripts/score_r5_evaluation.py",
        "src/medtext2kg/evaluation/_config_identity.py",
        "src/medtext2kg/evaluation/error_analysis.py",
        "src/medtext2kg/evaluation/provenance.py",
        "tests/test_r5_05_06_provenance.py",
    }


def test_official_acceptance_boundary_runs_scientific_scoring_artifact_path(tmp_path: Path):
    gold, predictions, dataset = _write_synthetic_inputs(tmp_path)
    register_authorized_dataset(
        gold, dataset_id=dataset.dataset_id, dataset_version=dataset.dataset_version
    )
    register_authorized_prediction(predictions, dataset_id=dataset.dataset_id)
    output_dir = tmp_path / "scientific-scoring-output"
    try:
        plan = _hermetic_plan(dataset, gold, predictions).model_copy(
            update={"scientific_methodology": _test_methodology()}
        )
        result = execute_acceptance(
            plan,
            gold_path=gold,
            prediction_path=predictions,
            output_dir=output_dir,
        )
        assert result.status is AcceptanceStatus.COMPLETED
        assert result.scientific_verdict == "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"
        scientific = result.scientific_scoring
        assert scientific["scoring_version"] == "r5_05_07_scientific_scoring_v1"
        assert (
            scientific["end_to_end_metrics"]["scientific_entity_end_to_end_micro_f1_v1"]["counts"][
                "tp"
            ]
            > 0
        )
        report_path = output_dir / "scientific_scoring_report.json"
        assert report_path.is_file()
        assert json.loads(report_path.read_text(encoding="utf-8"))["scope_identity"]
        manifest = load_evaluation_manifest_json(output_dir / "evaluation_manifest.json")
        roles = {artifact.artifact_role for artifact in manifest.artifacts}
        assert "scientific_scoring_json" in roles
        verification = verify_manifest_artifacts(manifest, base_dir=output_dir)
        assert verification.passed
        report_path.write_text(report_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        tampered = verify_manifest_artifacts(manifest, base_dir=output_dir)
        assert tampered.passed is False
    finally:
        unregister_authorized_dataset(gold)
        unregister_authorized_prediction(predictions)


def test_source_change_between_capture_and_finalization_is_rejected(monkeypatch, tmp_path: Path):
    gold, predictions, dataset = _write_synthetic_inputs(tmp_path)
    register_authorized_dataset(
        gold, dataset_id=dataset.dataset_id, dataset_version=dataset.dataset_version
    )
    register_authorized_prediction(predictions, dataset_id=dataset.dataset_id)
    import medtext2kg.evaluation.acceptance as acceptance_module

    original_capture = acceptance_module.capture_source_content_snapshot
    calls = 0

    def changing_capture(*args, **kwargs):
        nonlocal calls
        calls += 1
        snapshot = original_capture(*args, **kwargs)
        if calls == 2:
            return snapshot.model_copy(update={"aggregate_sha256": "0" * 64})
        return snapshot

    monkeypatch.setattr(acceptance_module, "capture_source_content_snapshot", changing_capture)
    try:
        result = execute_acceptance(
            _hermetic_plan(dataset, gold, predictions),
            gold_path=gold,
            prediction_path=predictions,
            output_dir=tmp_path / "output",
        )
    finally:
        unregister_authorized_dataset(gold)
        unregister_authorized_prediction(predictions)
    assert result.failure_code == "SOURCE_CONTENT_CHANGED_DURING_EXECUTION"


def test_holm_is_deterministic_for_ties_and_not_applicable_values():
    result = holm_bonferroni(
        [
            ComparisonInput(comparison_id="b", p_value=0.01),
            ComparisonInput(comparison_id="a", p_value=0.01),
            ComparisonInput(comparison_id="single", applicable=False),
        ]
    )
    assert [item.comparison_id for item in result] == ["b", "a", "single"]
    assert result[0].adjusted_p_value == pytest.approx(0.02)
    assert result[1].adjusted_p_value == pytest.approx(0.02)
    assert result[2].status == "NOT_APPLICABLE"
    assert result[2].adjusted_p_value is None


def test_complete_synthetic_end_to_end_generates_metrics_bundle_and_manifest(tmp_path: Path):
    gold, predictions, dataset = _write_synthetic_inputs(tmp_path)
    output = tmp_path / "acceptance-output"
    register_authorized_dataset(
        gold,
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.dataset_version,
    )
    register_authorized_prediction(predictions, dataset_id=dataset.dataset_id)
    try:
        result = execute_acceptance(
            _hermetic_plan(dataset, gold, predictions),
            gold_path=gold,
            prediction_path=predictions,
            output_dir=output,
            comparisons=(
                ComparisonInput(comparison_id="single_model"),
                ComparisonInput(
                    comparison_id="synthetic_pair",
                    left_model="A",
                    right_model="B",
                    left_rows=tuple(
                        SimpleNamespace(sample_id=record.sample_id, semantic_exact_match=True)
                        for record in dataset.records
                    ),
                    right_rows=tuple(
                        SimpleNamespace(sample_id=record.sample_id, semantic_exact_match=False)
                        for record in dataset.records
                    ),
                    parent_ids={record.sample_id: record.sample_id for record in dataset.records},
                ),
                ComparisonInput(
                    comparison_id="synthetic_cluster_pair",
                    left_model="A",
                    right_model="B",
                    left_rows=tuple(
                        SimpleNamespace(sample_id=sample_id, semantic_exact_match=value)
                        for sample_id, value in zip(
                            ("cluster-a", "cluster-b", "cluster-c", "cluster-d"),
                            (True, False, True, False),
                        )
                    ),
                    right_rows=tuple(
                        SimpleNamespace(sample_id=sample_id, semantic_exact_match=value)
                        for sample_id, value in zip(
                            ("cluster-a", "cluster-b", "cluster-c", "cluster-d"),
                            (False, True, True, False),
                        )
                    ),
                    parent_ids={
                        "cluster-a": "parent-1",
                        "cluster-b": "parent-1",
                        "cluster-c": "parent-2",
                        "cluster-d": "parent-2",
                    },
                    resamples=20,
                ),
            ),
        )
    finally:
        unregister_authorized_dataset(gold)
        unregister_authorized_prediction(predictions)
    assert result.status is AcceptanceStatus.COMPLETED
    assert result.software_verdict == (
        "R5_05_07_SOFTWARE_INTEGRATION_COMPLETE_PENDING_INDEPENDENT_REVIEW"
    )
    assert result.scientific_verdict == "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"
    assert result.metrics["entity_full_f1_v1"]["f1"] == 1.0
    assert result.metrics["relation_full_f1_v1"]["f1"] == 1.0
    assert result.metrics["concept_id_exact_accuracy_v1"]["status"] == "APPLICABLE"
    assert result.metrics["negation_exact_accuracy_v1"]["status"] == "APPLICABLE"
    assert result.metrics["temporality_exact_accuracy_v1"]["status"] == "APPLICABLE"
    assert result.statistics["f1_intervals"] == "NOT_APPLICABLE"
    assert result.statistics["parent_cluster_policy"] == "NOT_APPLICABLE_SINGLE_RUN"
    paired = next(
        item
        for item in result.statistics["paired_comparisons"]
        if item.get("comparison_id") == "synthetic_pair"
    )
    assert paired["method"] == "exact_mcnemar"
    assert paired["observations"] == len(dataset.records)
    clustered = next(
        item
        for item in result.statistics["paired_comparisons"]
        if item.get("comparison_id") == "synthetic_cluster_pair"
    )
    assert clustered["method"] == "cluster_bootstrap"
    assert clustered["cluster_count"] == 2
    assert result.manifest_verification["passed"] is True
    assert len(result.artifacts) == 9
    assert (output / "acceptance_result.json").is_file()
    assert (output / "acceptance_report.md").is_file()
    for name in (
        "detailed_errors.json",
        "detailed_errors.csv",
        "aggregated_errors.json",
        "aggregated_errors.csv",
        "unavailable_dimensions.json",
        "unavailable_dimensions.csv",
    ):
        assert (output / name).is_file()


def test_snapshot_binding_rejects_changed_prediction_bytes(tmp_path: Path):
    gold, predictions, dataset = _write_synthetic_inputs(tmp_path)
    plan = _hermetic_plan(dataset, gold, predictions)
    predictions.write_text(predictions.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    register_authorized_dataset(gold, dataset_id=dataset.dataset_id, dataset_version="1.0.0")
    register_authorized_prediction(predictions, dataset_id=dataset.dataset_id)
    try:
        result = execute_acceptance(
            plan,
            gold_path=gold,
            prediction_path=predictions,
            output_dir=tmp_path / "output",
        )
    finally:
        unregister_authorized_dataset(gold)
        unregister_authorized_prediction(predictions)
    assert result.status is AcceptanceStatus.BLOCKED
    assert result.failure_code == "PREDICTION_SNAPSHOT_CHECKSUM_MISMATCH"


def test_unauthorized_input_is_rejected_without_payload_read(tmp_path: Path, monkeypatch):
    gold = tmp_path / "unregistered-gold.json"
    predictions = tmp_path / "unregistered-predictions.jsonl"
    gold.write_text("SECRET_GOLD_PAYLOAD", encoding="utf-8")
    predictions.write_text("SECRET_PREDICTION_PAYLOAD", encoding="utf-8")
    plan = AcceptancePlan(
        plan_id="synthetic_unauthorized",
        mode=AcceptanceMode.HERMETIC,
        synthetic_fixture=True,
        dataset_id="synthetic_dataset",
        dataset_version="1.0.0",
        split="validation",
        eligibility="ELIGIBLE_VALIDATION",
        model_name="synthetic",
    )
    reads: list[Path] = []
    original_read_bytes = Path.read_bytes

    def spy_read_bytes(path: Path) -> bytes:
        reads.append(path)
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", spy_read_bytes)
    result = execute_acceptance(
        plan,
        gold_path=gold,
        prediction_path=predictions,
        output_dir=tmp_path / "output",
    )
    assert result.failure_code == "UNAUTHORIZED_INPUT"
    assert gold not in reads
    assert predictions not in reads


def test_runtime_ontology_parity_rejects_contradictory_stored_validation():
    graph = GraphIR(document_id="synthetic", entities=[])
    valid = OntologyValidator().validate(graph)
    prediction = StudentPrediction(
        sample_id="synthetic",
        status=StudentPredictionStatus.VALID,
        graph=graph,
        validation=valid,
        latency_ms=1.0,
    )

    class ContradictoryValidator:
        def validate(self, _graph):
            return valid.model_copy(update={"is_valid": False})

    provider = SimpleNamespace(_predictions={"synthetic": prediction})
    with pytest.raises(RuntimeError, match="ONTOLOGY_VALIDATION_IDENTITY_MISMATCH"):
        verify_runtime_ontology_parity(provider, ContradictoryValidator())


def test_output_collision_does_not_overwrite_existing_evidence(tmp_path: Path):
    gold, predictions, dataset = _write_synthetic_inputs(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    sentinel = output / "acceptance_result.json"
    sentinel.write_text("existing-evidence", encoding="utf-8")
    result = execute_acceptance(
        _hermetic_plan(dataset, gold, predictions),
        gold_path=gold,
        prediction_path=predictions,
        output_dir=output,
    )
    assert result.failure_code == "OUTPUT_EXISTS"
    assert sentinel.read_text(encoding="utf-8") == "existing-evidence"


def test_manifest_tampering_fails_artifact_verification(tmp_path: Path):
    gold, predictions, dataset = _write_synthetic_inputs(tmp_path)
    output = tmp_path / "output"
    register_authorized_dataset(gold, dataset_id=dataset.dataset_id, dataset_version="1.0.0")
    register_authorized_prediction(predictions, dataset_id=dataset.dataset_id)
    try:
        result = execute_acceptance(
            _hermetic_plan(dataset, gold, predictions),
            gold_path=gold,
            prediction_path=predictions,
            output_dir=output,
        )
    finally:
        unregister_authorized_dataset(gold)
        unregister_authorized_prediction(predictions)
    assert result.status is AcceptanceStatus.COMPLETED
    manifest = load_evaluation_manifest_json(output / "evaluation_manifest.json")
    (output / "detailed_errors.json").write_text("tampered", encoding="utf-8")
    verification = verify_manifest_artifacts(manifest, base_dir=output)
    assert verification.passed is False
    assert any(item.status == "checksum_mismatch" for item in verification.results)


def test_synthetic_cli_subprocess_generates_verified_acceptance_output(tmp_path: Path):
    gold, predictions, dataset = _write_synthetic_inputs(tmp_path)
    plan = _hermetic_plan(dataset, gold, predictions)
    plan_path = tmp_path / "synthetic-plan.json"
    plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    output = tmp_path / "cli-output"
    evidence = tmp_path / "evidence.json"
    evidence.write_text(
        json.dumps(
            {
                "status": "CURRENT_EXECUTION",
                "commands": ["pytest /Users/secret/project/tests"],
                "results": [{"exit_code": 0}],
                "exclusions": ["sandbox socket.bind"],
            }
        ),
        encoding="utf-8",
    )
    command = [
        sys.executable,
        "scripts/run_r5_05_acceptance.py",
        "--plan",
        str(plan_path),
        "--gold",
        str(gold),
        "--predictions",
        str(predictions),
        "--output-dir",
        str(output),
        "--authorize-synthetic-fixtures",
        "--regression-evidence",
        str(evidence),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["status"] == "completed"
    assert payload["scientific_verdict"] == "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"
    assert payload["manifest_verification"]["passed"] is True
    assert payload["regression_evidence"]["authenticity"] == "not_authenticated_external_evidence"
    assert "/Users/secret" not in json.dumps(payload)
    assert (output / "evaluation_manifest.json").is_file()
    unauthorized_output = tmp_path / "unauthorized-output"
    unauthorized_command = [
        item for item in command if item not in {"--authorize-synthetic-fixtures"}
    ]
    output_index = unauthorized_command.index("--output-dir") + 1
    unauthorized_command[output_index] = str(unauthorized_output)
    unauthorized = subprocess.run(
        unauthorized_command,
        capture_output=True,
        text=True,
        check=False,
    )
    assert unauthorized.returncode == 2
    assert json.loads(unauthorized.stdout)["failure_code"] == "UNAUTHORIZED_INPUT"
    overwrite = subprocess.run(command, capture_output=True, text=True, check=False)
    assert overwrite.returncode == 2
    assert json.loads(overwrite.stdout)["failure_code"] == "OUTPUT_EXISTS"


@pytest.mark.parametrize(
    "prediction_status",
    [StudentPredictionStatus.GENERATION_ERROR, StudentPredictionStatus.PARSE_ERROR],
)
def test_prediction_operational_failures_remain_scored_and_exported(
    tmp_path: Path, prediction_status: StudentPredictionStatus
):
    gold, predictions, dataset = _write_synthetic_inputs(tmp_path)
    predictions.write_text(
        "\n".join(
            StudentPrediction(
                sample_id=record.sample_id,
                status=prediction_status,
                error=prediction_status.value,
                latency_ms=0.0,
            ).model_dump_json()
            for record in dataset.records
        )
        + "\n",
        encoding="utf-8",
    )
    register_authorized_dataset(
        gold, dataset_id=dataset.dataset_id, dataset_version=dataset.dataset_version
    )
    register_authorized_prediction(predictions, dataset_id=dataset.dataset_id)
    try:
        result = execute_acceptance(
            _hermetic_plan(dataset, gold, predictions),
            gold_path=gold,
            prediction_path=predictions,
            output_dir=tmp_path / "output",
        )
    finally:
        unregister_authorized_dataset(gold)
        unregister_authorized_prediction(predictions)
    assert result.status is AcceptanceStatus.COMPLETED
    assert result.failure_code is None
    assert (tmp_path / "output" / "evaluation_manifest.json").is_file()
    assert result.metrics["entity_full_f1_v1"]["f1"] == 0.0
    assert result.statistics["binary_rates"]["generation_success_rate"]["total"] == len(
        dataset.records
    )


def test_missing_prediction_is_incomplete_but_manifest_verified(tmp_path: Path):
    gold, predictions, dataset = _write_synthetic_inputs(tmp_path)
    predictions.write_text(predictions.read_text(encoding="utf-8").splitlines()[0] + "\n")
    register_authorized_dataset(
        gold, dataset_id=dataset.dataset_id, dataset_version=dataset.dataset_version
    )
    register_authorized_prediction(predictions, dataset_id=dataset.dataset_id)
    try:
        result = execute_acceptance(
            _hermetic_plan(dataset, gold, predictions),
            gold_path=gold,
            prediction_path=predictions,
            output_dir=tmp_path / "output",
        )
    finally:
        unregister_authorized_dataset(gold)
        unregister_authorized_prediction(predictions)
    assert result.status is AcceptanceStatus.BLOCKED
    assert result.failure_code == "EVALUATION_INCOMPLETE"
    assert result.manifest_verification["passed"] is True


def test_artifact_export_failure_is_structured(monkeypatch, tmp_path: Path):
    gold, predictions, dataset = _write_synthetic_inputs(tmp_path)
    register_authorized_dataset(
        gold, dataset_id=dataset.dataset_id, dataset_version=dataset.dataset_version
    )
    register_authorized_prediction(predictions, dataset_id=dataset.dataset_id)
    try:
        monkeypatch.setattr(
            "medtext2kg.evaluation.acceptance.export_error_analysis_bundle",
            lambda *args, **kwargs: (_ for _ in ()).throw(OSError("synthetic export failure")),
        )
        result = execute_acceptance(
            _hermetic_plan(dataset, gold, predictions),
            gold_path=gold,
            prediction_path=predictions,
            output_dir=tmp_path / "output",
        )
    finally:
        unregister_authorized_dataset(gold)
        unregister_authorized_prediction(predictions)
    assert result.status is AcceptanceStatus.BLOCKED
    assert result.failure_code == "ARTIFACT_EXPORT_FAILED"


def test_manifest_finalization_failure_is_structured(monkeypatch, tmp_path: Path):
    gold, predictions, dataset = _write_synthetic_inputs(tmp_path)
    register_authorized_dataset(
        gold, dataset_id=dataset.dataset_id, dataset_version=dataset.dataset_version
    )
    register_authorized_prediction(predictions, dataset_id=dataset.dataset_id)
    try:
        monkeypatch.setattr(
            "medtext2kg.evaluation.acceptance.finalize_evaluation_manifest",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                RuntimeError("synthetic finalization failure")
            ),
        )
        result = execute_acceptance(
            _hermetic_plan(dataset, gold, predictions),
            gold_path=gold,
            prediction_path=predictions,
            output_dir=tmp_path / "output",
        )
    finally:
        unregister_authorized_dataset(gold)
        unregister_authorized_prediction(predictions)
    assert result.status is AcceptanceStatus.BLOCKED
    assert result.failure_code == "MANIFEST_FINALIZATION_FAILED"
