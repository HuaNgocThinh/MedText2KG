"""Synthetic Track B readiness, lineage, and candidate-freeze coverage."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from medtext2kg.evaluation import (
    AcceptanceMode,
    AcceptancePlan,
    GoldConversionReport,
    ReadinessState,
    assess_scientific_readiness,
    audit_gold_lineage,
    authorize_scientific_execution,
    build_gold_freeze_candidate,
    build_scientific_provenance_envelope,
    canonicalize_prediction_snapshot,
    capture_track_b_source_snapshot,
    compute_acceptance_plan_identity,
    convert_canonical_annotation_records,
    execute_acceptance,
    register_authorized_dataset,
    register_authorized_prediction,
    unregister_authorized_dataset,
    unregister_authorized_prediction,
    verify_approved_protocol_envelope,
    verify_gold_freeze_candidate,
    verify_prediction_snapshot_bytes,
    verify_scientific_execution_authorization,
    verify_scientific_provenance_envelope,
    verify_track_b_source_snapshot,
    write_prediction_snapshot,
)
from medtext2kg.evaluation.gold_contract import GoldDataset
from medtext2kg.evaluation.scientific_scoring import (
    ScientificEvaluationScope,
    ScientificMethodology,
)
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.student.models import StudentPrediction, StudentPredictionStatus
from medtext2kg.validation.models import ValidationResult

FIXTURE = Path(__file__).parent / "fixtures" / "r5_05_03_valid_gold.json"


def _dataset() -> GoldDataset:
    return GoldDataset.model_validate_json(FIXTURE.read_text(encoding="utf-8"))


def test_candidate_freeze_is_valid_and_order_invariant():
    dataset = _dataset()
    first = build_gold_freeze_candidate(dataset)
    reordered = dataset.model_copy(update={"records": list(reversed(dataset.records))}, deep=True)
    second = build_gold_freeze_candidate(reordered)

    assert first.validation_valid is True
    assert first.lineage_audit_valid is True
    assert first.freeze_status == "DRAFT_CANDIDATE"
    assert first.selected_sample_set_sha256 == second.selected_sample_set_sha256
    assert first.dataset_content_sha256 == second.dataset_content_sha256
    assert first.lineage_sha256 == second.lineage_sha256
    assert first.annotation_provenance_sha256 == second.annotation_provenance_sha256


def test_lineage_audit_detects_training_text_overlap_without_echoing_text():
    dataset = _dataset()
    source_text = dataset.records[0].source_document.source_text
    assert source_text is not None
    training_digest = hashlib.sha256(" ".join(source_text.casefold().split()).encode()).hexdigest()

    report = audit_gold_lineage(dataset, known_training_text_digests=[training_digest])

    assert report.valid is False
    issue = next(item for item in report.issues if item.code == "KNOWN_TRAINING_TEXT_OVERLAP")
    assert dataset.records[0].sample_id in issue.sample_ids
    assert source_text not in issue.detail
    assert "Patient" not in json.dumps(report.model_dump(mode="json"))


def test_lineage_audit_detects_undeclared_shared_document():
    dataset = _dataset()
    records = list(dataset.records)
    duplicate = records[1].model_copy(
        update={
            "sample_id": "synthetic-shared",
            "source_document_id": records[0].source_document_id,
        },
        deep=True,
    )
    altered = dataset.model_copy(update={"records": [records[0], duplicate]}, deep=True)

    report = audit_gold_lineage(altered)

    assert report.valid is False
    assert any(item.code == "UNDECLARED_SHARED_SOURCE_DOCUMENT" for item in report.issues)


def test_readiness_report_is_fail_closed_and_never_authorizes_execution():
    report = assess_scientific_readiness(
        {
            "protocol_owner_approval": ReadinessState.BLOCKED,
            "independent_gold": ReadinessState.MISSING,
            "authorized_predictions": ReadinessState.MISSING,
            "trusted_approval_binding": ReadinessState.UNKNOWN,
        }
    )

    assert report.state == "BLOCKED"
    assert report.scientific_acceptance_allowed is False
    assert report.blockers == (
        "authorized_predictions",
        "independent_gold",
        "protocol_owner_approval",
        "trusted_approval_binding",
    )


def test_readiness_report_all_verified_remains_owner_review_only():
    report = assess_scientific_readiness(
        {
            "dataset_freeze": ReadinessState.VERIFIED,
            "independent_gold": ReadinessState.VERIFIED,
            "protocol_owner_approval": ReadinessState.VERIFIED,
            "trusted_approval_binding": ReadinessState.VERIFIED,
        }
    )

    assert report.state == "READY_FOR_OWNER_REVIEW"
    assert report.blockers == ()
    assert report.scientific_acceptance_allowed is False


def _prediction(sample_id: str) -> StudentPrediction:
    return StudentPrediction(
        sample_id=sample_id,
        status=StudentPredictionStatus.VALID,
        graph=GraphIR(entities=[], relations=[]),
        validation=ValidationResult(is_valid=True),
        latency_ms=0.0,
    )


def test_prediction_snapshot_is_order_deterministic_and_detects_byte_mutation(tmp_path: Path):
    predictions = [_prediction("a"), _prediction("b")]
    first_bytes, first = canonicalize_prediction_snapshot(
        list(reversed(predictions)),
        expected_sample_ids=["a", "b"],
        dataset_id="synthetic_gold",
        dataset_version="1.0.0",
        model_name="synthetic-model",
        run_id="run-1",
        inference_config={"temperature": 0.0},
    )
    second_bytes, second = canonicalize_prediction_snapshot(
        predictions,
        expected_sample_ids=["a", "b"],
        dataset_id="synthetic_gold",
        dataset_version="1.0.0",
        model_name="synthetic-model",
        run_id="run-1",
        inference_config={"temperature": 0.0},
    )
    assert first_bytes == second_bytes
    assert first.prediction_sha256 == second.prediction_sha256
    output = tmp_path / "predictions.jsonl"
    write_prediction_snapshot(output, first_bytes)
    assert verify_prediction_snapshot_bytes(output, first) is True
    output.write_bytes(first_bytes + b"\n")
    assert verify_prediction_snapshot_bytes(output, first) is False


def test_prediction_snapshot_rejects_duplicate_unknown_and_missing_ids():
    prediction = _prediction("a")
    kwargs = {
        "expected_sample_ids": ["a", "b"],
        "dataset_id": "synthetic_gold",
        "dataset_version": "1.0.0",
        "model_name": "synthetic-model",
        "run_id": "run-1",
        "inference_config": {},
    }
    import pytest

    with pytest.raises(ValueError, match="do not match"):
        canonicalize_prediction_snapshot([prediction], **kwargs)
    with pytest.raises(ValueError, match="duplicate"):
        canonicalize_prediction_snapshot([prediction, prediction], **kwargs)
    with pytest.raises(ValueError, match="unknown"):
        canonicalize_prediction_snapshot([_prediction("a"), _prediction("x")], **kwargs)


def test_canonical_conversion_preserves_mapping_and_reports_candidate_only():
    raw = [
        {
            "sample_id": "candidate-1",
            "source_document_id": "doc-1",
            "source_text": "Patient has fever.",
            "entities": [
                {
                    "annotation_id": "e1",
                    "source_document_id": "doc-1",
                    "entity_type": "symptom_raw",
                    "mention": "fever",
                    "span": {"start": 12, "end": 17},
                }
            ],
            "relations": [],
        }
    ]
    dataset, report = convert_canonical_annotation_records(
        raw,
        dataset_id="candidate_gold",
        dataset_version="0.1.0",
        entity_type_map={"symptom_raw": "Symptom"},
    )
    assert isinstance(report, GoldConversionReport)
    assert report.candidate_only is True
    assert report.validation_valid is False
    assert "MISSING_ANNOTATION_PROVENANCE" in report.errors
    assert dataset.records[0].entities[0].entity_type == "Symptom"


def test_canonical_conversion_reports_unsupported_types_and_rejects_missing_endpoints():
    raw = [
        {
            "sample_id": "candidate-2",
            "source_document_id": "doc-2",
            "source_text": "Patient has fever.",
            "entities": [
                {
                    "annotation_id": "e1",
                    "source_document_id": "doc-2",
                    "entity_type": "not-in-ontology",
                    "mention": "fever",
                    "span": {"start": 12, "end": 17},
                }
            ],
            "relations": [
                {
                    "annotation_id": "r1",
                    "source_document_id": "doc-2",
                    "source_entity_id": "e1",
                    "target_entity_id": "missing",
                    "relation_type": "HAS_SYMPTOM",
                }
            ],
        }
    ]
    _, report = convert_canonical_annotation_records(
        raw,
        dataset_id="candidate_gold",
        dataset_version="0.1.0",
    )
    assert report.validation_valid is False
    assert "INVALID_ENTITY_TYPE" in report.errors
    assert "INVALID_RELATION_ENDPOINT" in report.errors

    import pytest

    with pytest.raises(ValueError, match="no source document identity"):
        convert_canonical_annotation_records(
            [{"sample_id": "bad", "source_text": "missing document"}],
            dataset_id="candidate_gold",
            dataset_version="0.1.0",
        )


def test_track_b_source_snapshot_is_scope_bound_and_detects_mutation(tmp_path: Path):
    (tmp_path / "a.py").write_text("one\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("two\n", encoding="utf-8")
    snapshot = capture_track_b_source_snapshot(tmp_path, source_scope=("b.py", "a.py"))

    assert snapshot.verification_status == "verified"
    assert snapshot.scope == ("a.py", "b.py")
    assert verify_track_b_source_snapshot(snapshot, tmp_path) is True
    (tmp_path / "a.py").write_text("changed\n", encoding="utf-8")
    assert verify_track_b_source_snapshot(snapshot, tmp_path) is False


def test_lineage_near_duplicate_candidates_and_missing_text_are_explicit():
    dataset = _dataset()
    records = list(dataset.records)
    similar = records[1].model_copy(
        update={
            "sample_id": "near-duplicate",
            "source_document_id": "doc-near",
            "source_document": records[1].source_document.model_copy(
                update={
                    "document_id": "doc-near",
                    "source_text": "Patient has fever today.",
                },
                deep=True,
            ),
        },
        deep=True,
    )
    altered = dataset.model_copy(update={"records": [records[0], similar]}, deep=True)
    report = audit_gold_lineage(altered, near_duplicate_threshold=0.5)
    assert report.near_duplicate_candidates
    assert report.near_duplicate_candidates[0].status == "CANDIDATE_REVIEW"

    reference_only = records[0].source_document.model_copy(
        update={"source_text": None, "source_text_reference": "authorized://doc-1"},
        deep=True,
    )
    unavailable = dataset.model_copy(
        update={
            "records": [
                records[0].model_copy(update={"source_document": reference_only}, deep=True)
            ]
        },
        deep=True,
    )
    unavailable_report = audit_gold_lineage(unavailable)
    assert any(item.code == "SOURCE_TEXT_UNAVAILABLE" for item in unavailable_report.issues)


def test_freeze_verification_detects_content_and_artifact_changes(tmp_path: Path):
    dataset = _dataset()
    artifact = tmp_path / "gold.json"
    artifact.write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    manifest = build_gold_freeze_candidate(
        dataset,
        source_artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
    )
    verified = verify_gold_freeze_candidate(
        manifest,
        dataset,
        artifact_path=artifact,
        artifact_root=tmp_path,
    )
    assert verified.verified is True
    assert verified.freeze_record_identity_match is True
    tampered_freeze = manifest.model_copy(update={"freeze_record_sha256": "0" * 64})
    tampered_freeze_report = verify_gold_freeze_candidate(
        tampered_freeze,
        dataset,
        artifact_path=artifact,
        artifact_root=tmp_path,
    )
    assert tampered_freeze_report.verified is False
    assert "FREEZE_RECORD_IDENTITY_MISMATCH" in tampered_freeze_report.errors
    artifact.write_text(artifact.read_text(encoding="utf-8") + " ", encoding="utf-8")
    changed = verify_gold_freeze_candidate(
        manifest,
        dataset,
        artifact_path=artifact,
        artifact_root=tmp_path,
    )
    assert changed.verified is False
    assert "FREEZE_ARTIFACT_CHECKSUM_MISMATCH" in changed.errors
    changed_dataset = dataset.model_copy(
        update={
            "records": [
                dataset.records[0].model_copy(
                    update={
                        "source_document": dataset.records[0].source_document.model_copy(
                            update={"source_text": "Patient has another fever."}, deep=True
                        )
                    },
                    deep=True,
                ),
                dataset.records[1],
            ]
        },
        deep=True,
    )
    changed_content = verify_gold_freeze_candidate(manifest, changed_dataset)
    assert changed_content.verified is False
    assert "FREEZE_DATASET_CONTENT_MISMATCH" in changed_content.errors


def test_scientific_envelope_remains_draft_and_cannot_approve_protocol():
    dataset = _dataset()
    freeze = build_gold_freeze_candidate(dataset)
    _, prediction = canonicalize_prediction_snapshot(
        [_prediction(record.sample_id) for record in dataset.records],
        expected_sample_ids=[record.sample_id for record in dataset.records],
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.dataset_version,
        model_name="synthetic-model",
        run_id="run-envelope",
        inference_config={},
    )
    envelope = build_scientific_provenance_envelope(
        protocol_id="r5_05_scientific_evaluation_protocol_v1",
        protocol_version="1.0.1",
        protocol_document_sha256="a" * 64,
        protocol_specification_sha256="b" * 64,
        plan_identity_sha256="c" * 64,
        dataset=dataset,
        freeze_manifest=freeze,
        prediction=prediction,
        model_name="synthetic-model",
        inference_config={},
        ontology_identity="synthetic-ontology",
        index_identity="synthetic-index",
        statistical_policy="synthetic-policy",
        source_content_aggregate_sha256="d" * 64,
    )
    valid, errors = verify_approved_protocol_envelope(envelope)
    assert valid is False
    assert errors == ("PROTOCOL_APPROVAL_PENDING", "APPROVAL_RECORD_IDENTITY_MISSING")
    approved = envelope.model_copy(
        update={
            "approval_status": "APPROVED",
            "approval_record_sha256": "e" * 64,
        }
    )
    valid, errors = verify_approved_protocol_envelope(
        approved,
        trusted_approval_record_sha256="f" * 64,
    )
    assert valid is False
    assert errors == ("APPROVAL_RECORD_IDENTITY_MISMATCH",)


def test_scientific_authorization_rejects_caller_readiness_before_record_access(tmp_path: Path):
    dataset = _dataset()
    freeze = build_gold_freeze_candidate(dataset)
    _, prediction = canonicalize_prediction_snapshot(
        [_prediction(record.sample_id) for record in dataset.records],
        expected_sample_ids=[record.sample_id for record in dataset.records],
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.dataset_version,
        model_name="synthetic-model",
        run_id="run-auth",
        inference_config={},
    )
    source_root = tmp_path / "source"
    source_root.mkdir()
    (source_root / "a.py").write_text("a", encoding="utf-8")
    source_snapshot = capture_track_b_source_snapshot(source_root, source_scope=("a.py",))

    import pytest

    with pytest.raises(RuntimeError, match="SCIENTIFIC_PLAN_REQUIRED"):
        authorize_scientific_execution(
            plan=object(),
            trusted_approval_record_path=tmp_path / "sealed-approval.json",
            trusted_approval_anchor=None,
            trusted_plan_identity=None,
            freeze_manifest=freeze,
            prediction=prediction,
            source_snapshot=source_snapshot,
        )


def test_synthetic_scientific_orchestration_writes_envelope_but_stays_blocked(tmp_path: Path):
    """Exercise the guarded scientific path without creating scientific evidence."""

    dataset = _dataset()
    gold_path = tmp_path / "gold.json"
    gold_path.write_bytes(FIXTURE.read_bytes())
    predictions = [_prediction(record.sample_id) for record in dataset.records]
    prediction_bytes, prediction = canonicalize_prediction_snapshot(
        predictions,
        expected_sample_ids=[record.sample_id for record in dataset.records],
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.dataset_version,
        model_name="synthetic-owner-control",
        run_id="synthetic-generation-run",
        inference_config={},
    )
    prediction_path = tmp_path / "predictions.jsonl"
    write_prediction_snapshot(prediction_path, prediction_bytes)
    freeze = build_gold_freeze_candidate(
        dataset,
        source_artifact_sha256=hashlib.sha256(gold_path.read_bytes()).hexdigest(),
    ).model_copy(update={"freeze_status": "OWNER_APPROVED"})
    assert verify_gold_freeze_candidate(
        freeze, dataset, artifact_path=gold_path, artifact_root=tmp_path
    ).verified

    protocol_path = tmp_path / "protocol.md"
    protocol_source = Path("docs/r5/r5_05_02_scientific_evaluation_protocol_v1.md")
    protocol_path.write_text(
        protocol_source.read_text(encoding="utf-8").replace(
            "DRAFT — PENDING OWNER APPROVAL", "APPROVED"
        ),
        encoding="utf-8",
    )
    matrix_source = protocol_source.with_name("r5_05_02_metric_definition_matrix_v1.md")
    (tmp_path / matrix_source.name).write_text(matrix_source.read_text(encoding="utf-8"))

    def sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    plan = AcceptancePlan(
        plan_id="synthetic_scientific_control",
        mode=AcceptanceMode.SCIENTIFIC,
        synthetic_fixture=False,
        protocol_document=str(protocol_path),
        protocol_document_sha256=sha256(protocol_path),
        protocol_status="APPROVED",
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.dataset_version,
        split=dataset.split,
        eligibility="ELIGIBLE_VALIDATION",
        dataset_sha256=sha256(gold_path),
        prediction_sha256=prediction.prediction_sha256,
        model_name="synthetic-owner-control",
        ontology_identity="synthetic-ontology",
        index_identity="synthetic-index",
        permitted_artifact_paths=(str(gold_path), str(prediction_path)),
        inference_config={},
        approval_record_sha256="0" * 64,
        scientific_methodology=ScientificMethodology(
            methodology_id="synthetic_scientific_methodology",
            methodology_version="1.0.0",
            evaluation_scope=ScientificEvaluationScope(
                scope_id="synthetic-scientific-scope",
                applicable_entity_types=("Disease", "Drug", "Patient", "Symptom"),
                exhaustive_entity_types=("Disease", "Drug", "Patient", "Symptom"),
                applicable_relation_types=("HAS_SYMPTOM", "TREATS"),
                exhaustive_relation_types=("HAS_SYMPTOM", "TREATS"),
                provenance_reference="synthetic-test-only",
            ),
            scope_provenance="synthetic-test-only",
            parent_cluster_mapping_identity="synthetic-parent-map",
            comparison_family_identity="synthetic-family",
        ),
    )
    plan = plan.model_copy(update={"plan_identity_sha256": compute_acceptance_plan_identity(plan)})
    approval_path = tmp_path / "approval.json"
    approval_path.write_text(
        json.dumps(
            {
                "approval_record_id": "synthetic-test-only",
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
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    plan = plan.model_copy(update={"approval_record_sha256": sha256(approval_path)})
    source_snapshot = capture_track_b_source_snapshot(Path.cwd())
    grant = authorize_scientific_execution(
        plan=plan,
        trusted_approval_record_path=approval_path,
        trusted_approval_anchor=sha256(approval_path),
        trusted_plan_identity=plan.plan_identity_sha256,
        freeze_manifest=freeze,
        prediction=prediction,
        source_snapshot=source_snapshot,
        source_repo_root=Path.cwd(),
    )
    import pytest

    with pytest.raises(RuntimeError, match="SCIENTIFIC_PLAN_GRANT_MISMATCH"):
        verify_scientific_execution_authorization(
            grant,
            plan=plan.model_copy(update={"plan_identity_sha256": "0" * 64}),
            source_snapshot=source_snapshot,
        )
    with pytest.raises(RuntimeError, match="SCIENTIFIC_AUTHORIZATION_NOT_ISSUED"):
        verify_scientific_execution_authorization(
            grant.model_copy(update={"grant_token": "f" * 64}),
            plan=plan,
            source_snapshot=source_snapshot,
        )
    with pytest.raises(RuntimeError, match="SOURCE_SNAPSHOT_CHANGED"):
        verify_scientific_execution_authorization(
            grant,
            plan=plan,
            source_snapshot=source_snapshot.model_copy(update={"aggregate_sha256": "0" * 64}),
        )
    register_authorized_dataset(
        gold_path,
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.dataset_version,
    )
    register_authorized_prediction(prediction_path, dataset_id=dataset.dataset_id)
    try:
        result = execute_acceptance(
            plan,
            gold_path=gold_path,
            prediction_path=prediction_path,
            output_dir=tmp_path / "output",
            trusted_approval_anchor=sha256(approval_path),
            trusted_plan_identity=plan.plan_identity_sha256,
            trusted_approval_record_path=approval_path,
            repo_root=Path.cwd(),
            scientific_authorization=grant,
        )
    finally:
        unregister_authorized_dataset(gold_path)
        unregister_authorized_prediction(prediction_path)

    assert result.status.value == "completed"
    assert result.scientific_verdict == "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"
    assert result.scientific_provenance["execution_status"] == "COMPLETED"
    envelope_path = tmp_path / "output" / "scientific_provenance_envelope.json"
    assert envelope_path.is_file()
    envelope = json.loads(envelope_path.read_text(encoding="utf-8"))
    assert envelope["plan_identity_sha256"] == plan.plan_identity_sha256
    assert envelope["manifest_sha256"] == sha256(tmp_path / "output" / "evaluation_manifest.json")
    assert envelope["scientific_verdict"] == "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"
    from medtext2kg.evaluation.scientific_readiness import ScientificProvenanceEnvelope

    envelope_model = ScientificProvenanceEnvelope.model_validate(envelope)
    approval_valid, approval_errors = verify_approved_protocol_envelope(
        envelope_model,
        trusted_approval_record_sha256=grant.approval_record_sha256,
    )
    assert approval_valid is True
    assert approval_errors == ()
    valid, errors = verify_scientific_provenance_envelope(
        envelope_model,
        expected_plan_identity_sha256=plan.plan_identity_sha256,
        expected_run_id=envelope_model.run_id,
        expected_manifest_sha256=envelope_model.manifest_sha256,
        expected_artifact_bundle_sha256=envelope_model.artifact_bundle_sha256,
        expected_approval_record_sha256=grant.approval_record_sha256,
        expected_source_content_aggregate_sha256=grant.source_content_aggregate_sha256,
    )
    assert valid is True
    assert errors == ()
    tampered_valid, tampered_errors = verify_scientific_provenance_envelope(
        envelope_model.model_copy(update={"manifest_sha256": "0" * 64}),
        expected_manifest_sha256=envelope_model.manifest_sha256,
    )
    assert tampered_valid is False
    assert tampered_errors == ("MANIFEST_IDENTITY_MISMATCH",)
