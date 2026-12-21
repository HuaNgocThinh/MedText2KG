"""Adversarial tests for the R5-SCI-05C scientific hardening layer."""

from __future__ import annotations

from pathlib import Path

import pytest

from medtext2kg.evaluation.gold_contract import (
    GoldEntity,
    GoldRecord,
    SourceDocument,
    TextSpan,
)
from medtext2kg.evaluation.hardening import (
    HARDENED_CONTEXT_DIAGNOSTIC_POLICY,
    PatientIdentifierContract,
    align_patient_identity,
    audit_content_preservation,
    audit_graph_patient_identifiers,
    extract_patient_identifier,
    hardened_graph_correctness,
    normalize_patient_identifier,
    remap_relation_endpoints,
)
from medtext2kg.evaluation.hardening_acceptance import (
    AcceptanceState,
    CriterionResult,
    acceptance_engine_negative_controls,
    derive_requirement_verdict,
)
from medtext2kg.evaluation.hardening_statistics import (
    IndependentCountRow,
    exact_mcnemar,
    holm_adjust,
    independent_parent_bootstrap,
    one_class_auroc,
)
from medtext2kg.evaluation.portable_reproducibility import (
    build_artifact_manifest,
    safe_archive_member,
    verify_artifact_manifest,
)
from medtext2kg.evaluation.scoring import MetricStatus, score_graph_pair
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from medtext2kg.student.models import StudentPrediction, StudentPredictionStatus
from medtext2kg.validation.models import ValidationError, ValidationResult

pytestmark = pytest.mark.hermetic


def _gold_patient(mention: str = "Pfbbd") -> GoldEntity:
    return GoldEntity(
        annotation_id="gold-patient",
        source_document_id="doc-1",
        entity_type="Patient",
        mention=mention,
        span=TextSpan(start=0, end=len(mention)),
        canonical_name=mention,
        concept_mapping={"status": "no_mapping"},
    )


def _gold_record(patient: GoldEntity | None = None) -> GoldRecord:
    patient = patient or _gold_patient()
    return GoldRecord(
        sample_id="sample-042-fixture",
        source_document_id="doc-1",
        source_document=SourceDocument(
            document_id="doc-1",
            source_text=f"{patient.mention} has fever.",
        ),
        entities=[patient],
        relations=[],
    )


def _prediction_patient(value: str | None = "Pfbbd") -> GraphIR:
    properties = {"patient_id": value} if value is not None else {}
    return GraphIR(
        document_id="sample-042-fixture",
        entities=[
            MedicalEntity(
                id="pred-patient",
                type="Patient",
                surface_form="Patient",
                canonical_name="Patient",
                properties=properties,
            )
        ],
    )


def _invalid_prediction(sample_id: str = "s") -> StudentPrediction:
    return StudentPrediction(
        sample_id=sample_id,
        status=StudentPredictionStatus.ONTOLOGY_INVALID,
        graph=GraphIR(document_id=sample_id),
        validation=ValidationResult.from_errors(
            [ValidationError(code="CONTROL", message="controlled invalid fixture")]
        ),
        latency_ms=1.0,
        error="controlled invalid fixture",
    )


def _valid_nonempty_graph(sample_id: str = "s") -> GraphIR:
    return GraphIR(
        document_id=sample_id,
        entities=[
            MedicalEntity(
                id="p",
                type="Patient",
                surface_form="P1",
                canonical_name="P1",
                properties={"patient_id": "P1"},
            ),
            MedicalEntity(
                id="d",
                type="Disease",
                surface_form="fever",
                canonical_name="fever",
                properties={"name": "fever"},
            ),
        ],
        relations=[MedicalRelation(id="r", source="p", relation="HAS_DISEASE", target="d")],
    )


def _gold_nonempty_record() -> GoldRecord:
    patient = GoldEntity(
        annotation_id="p",
        source_document_id="doc-1",
        entity_type="Patient",
        mention="P1",
        span=TextSpan(start=0, end=2),
        canonical_name="P1",
        concept_mapping={"status": "no_mapping"},
    )
    disease = GoldEntity(
        annotation_id="d",
        source_document_id="doc-1",
        entity_type="Disease",
        mention="fever",
        span=TextSpan(start=7, end=12),
        canonical_name="fever",
        concept_mapping={"status": "no_mapping"},
    )
    return GoldRecord(
        sample_id="s",
        source_document_id="doc-1",
        source_document=SourceDocument(document_id="doc-1", source_text="P1 has fever."),
        entities=[patient, disease],
        relations=[],
    )


def test_alphabetic_identifier_is_supported_without_digit_requirement():
    normalized, operations, reason = normalize_patient_identifier(" Pfbbd ")
    assert normalized == "pfbbd"
    assert "casefold" in operations
    assert reason is None
    extraction = extract_patient_identifier(
        MedicalEntity(id="p", type="Patient", properties={"patient_id": "Pfbbd"}),
        side="prediction",
    )
    assert extraction.decision == "accepted"
    assert extraction.identifiers == ("pfbbd",)


@pytest.mark.parametrize("value", ["Patient", "the patient", "subject"])
def test_generic_patient_labels_are_not_identity_evidence(value: str):
    extraction = extract_patient_identifier(
        MedicalEntity(id="p", type="Patient", properties={"patient_id": value}),
        side="prediction",
    )
    assert extraction.decision == "rejected"
    assert extraction.identifiers == ()


def test_conflicting_and_duplicate_identifiers_are_rejected():
    conflicting = MedicalEntity(
        id="p",
        type="Patient",
        properties={"patient_id": "A"},
        surface_form="A",
    )
    contract = PatientIdentifierContract(
        prediction_fields=("properties.patient_id", "surface_form")
    )
    # The different declared values are captured as a conflict, not resolved by
    # selecting the value that produces a more favorable score.
    conflicting = conflicting.model_copy(update={"surface_form": "B"})
    extraction = extract_patient_identifier(conflicting, side="prediction", contract=contract)
    assert extraction.decision == "conflict"

    graph = GraphIR(
        entities=[
            MedicalEntity(id="p1", type="Patient", properties={"patient_id": "A"}),
            MedicalEntity(id="p2", type="Patient", properties={"patient_id": "a"}),
        ]
    )
    audit = audit_graph_patient_identifiers(graph, side="prediction")
    assert audit.conflict_entity_ids == ("p1", "p2")
    assert audit.accepted_entity_to_identifier == {}


def test_identity_alignment_is_one_to_one_and_preserves_prediction_content():
    gold = _gold_record()
    prediction = _prediction_patient()
    alignment = align_patient_identity(gold, prediction)
    assert alignment.decision == "accepted"
    assert alignment.mappings[0].gold_entity_id == "gold-patient"
    assert alignment.mappings[0].prediction_entity_id == "pred-patient"
    before = prediction.model_copy(deep=True)
    after = prediction.model_copy(deep=True)
    gold_before = gold.model_copy(deep=True)
    gold_after = gold.model_copy(deep=True)
    audit = audit_content_preservation(before, after, gold_before, gold_after)
    assert audit.prediction_content_unchanged
    assert audit.gold_content_unchanged
    assert not audit.gold_fields_copied_into_prediction
    assert remap_relation_endpoints(after, {"pred-patient": "gold-patient"}) == ()


def test_single_patient_without_explicit_evidence_is_structural_only():
    gold = _gold_record(_gold_patient("Patient"))
    prediction = _prediction_patient(None)
    alignment = align_patient_identity(gold, prediction)
    assert alignment.policy_id == HARDENED_CONTEXT_DIAGNOSTIC_POLICY
    assert alignment.decision == "structural_diagnostic_only"
    assert alignment.context_mode == "structural_diagnostic_only"


def test_hardened_graph_guard_rejects_invalid_empty_graph_against_empty_reference():
    score = score_graph_pair(GraphIR(document_id="s"), _invalid_prediction(), sample_id="s")
    assert score.graph_exact_match is True  # historical latent defect is reproduced
    decision = hardened_graph_correctness(score)
    assert not decision.scientific_graph_correct
    assert not decision.operational_graph_correct
    assert decision.reason == "graph exactness condition was not satisfied"


def test_hardened_graph_guard_accepts_valid_empty_graph_and_rejects_inapplicable_score():
    valid = score_graph_pair(GraphIR(document_id="s"), GraphIR(document_id="s"), sample_id="s")
    accepted = hardened_graph_correctness(valid)
    assert accepted.scientific_graph_correct
    assert accepted.operational_graph_correct

    metric = valid.graph_metrics["graph_exact_match_v1"].model_copy(
        update={"status": MetricStatus.NOT_EVALUABLE, "f1": None, "accuracy": None}
    )
    inapplicable = valid.model_copy(update={"graph_metrics": {"graph_exact_match_v1": metric}})
    rejected = hardened_graph_correctness(inapplicable)
    assert not rejected.scientific_graph_correct
    assert rejected.reason == "graph exactness condition was not satisfied"


def test_graph_context_not_evaluable_does_not_relabel_extraction_scorer():
    score = score_graph_pair(_gold_nonempty_record(), _valid_nonempty_graph(), sample_id="s")
    graph_metric = score.graph_metrics["graph_exact_match_v1"].model_copy(
        update={"status": MetricStatus.NOT_EVALUABLE, "f1": None, "accuracy": None}
    )
    guarded = hardened_graph_correctness(
        score.model_copy(
            update={
                "graph_metrics": {"graph_exact_match_v1": graph_metric},
                "graph_exact_match": False,
            }
        )
    )
    assert guarded.scorer_applicable
    assert not guarded.scientific_graph_correct


@pytest.mark.parametrize(
    "status",
    [StudentPredictionStatus.GENERATION_ERROR, StudentPredictionStatus.PARSE_ERROR],
)
def test_hardened_graph_guard_rejects_generation_and_parse_failures(status):
    failed = StudentPrediction(
        sample_id="s",
        status=status,
        latency_ms=1.0,
        error=f"controlled {status.value} fixture",
    )
    decision = hardened_graph_correctness(
        score_graph_pair(GraphIR(document_id="s"), failed, sample_id="s")
    )
    assert not decision.scientific_graph_correct
    assert not decision.operational_graph_correct


def test_hardened_graph_guard_covers_nonempty_empty_and_relation_controls():
    empty = GraphIR(document_id="s")
    relation_graph = _valid_nonempty_graph()
    nonempty = relation_graph.model_copy(update={"relations": []})

    valid = hardened_graph_correctness(
        score_graph_pair(_gold_nonempty_record(), nonempty, sample_id="s")
    )
    assert valid.scientific_graph_correct
    assert valid.operational_graph_correct

    assert not hardened_graph_correctness(
        score_graph_pair(empty, nonempty, sample_id="s")
    ).scientific_graph_correct
    assert not hardened_graph_correctness(
        score_graph_pair(nonempty, empty, sample_id="s")
    ).scientific_graph_correct

    missing_relation = nonempty.model_copy(update={"relations": []})
    assert not hardened_graph_correctness(
        score_graph_pair(relation_graph, missing_relation, sample_id="s")
    ).scientific_graph_correct

    unsupported_relation = relation_graph.model_copy(
        update={
            "relations": [
                MedicalRelation(id="r", source="p", relation="UNSUPPORTED", target="d")
            ]
        }
    )
    invalid = score_graph_pair(nonempty, unsupported_relation, sample_id="s")
    assert invalid.outcome is not None
    assert not hardened_graph_correctness(invalid).scientific_graph_correct


def test_independent_statistics_are_deterministic_and_fail_closed():
    assert exact_mcnemar(1, 3).exact_two_sided_p_value == pytest.approx(0.625)
    assert holm_adjust({"c1": 0.01, "c2": 0.04, "c3": None}) == {
        "c1": pytest.approx(0.02),
        "c2": pytest.approx(0.04),
        "c3": None,
    }
    left = [
        IndependentCountRow(sample_id="s1", parent_id="p1", tp=1, fp=0, fn=0),
        IndependentCountRow(sample_id="s2", parent_id="p2", tp=0, fp=1, fn=1),
        IndependentCountRow(sample_id="s3", parent_id="p3", tp=1, fp=0, fn=0),
    ]
    right = [row.model_copy(update={"tp": 1 if row.sample_id != "s2" else 0}) for row in left]
    first = independent_parent_bootstrap(left, right, resamples=100, minimum_usable_replicates=1)
    second = independent_parent_bootstrap(left, right, resamples=100, minimum_usable_replicates=1)
    assert first == second
    assert first.parent_draws_sha256 is not None
    assert one_class_auroc([1, 1], [0.2, 0.8])["status"] == "NOT_EVALUABLE"


def test_acceptance_engine_does_not_turn_missing_evidence_into_pass():
    controls = acceptance_engine_negative_controls()
    assert all(controls.values())
    criterion = CriterionResult(
        criterion_id="missing",
        description="missing artifact",
        status=AcceptanceState.PASS,
        evidence_paths=(),
    )
    assert derive_requirement_verdict((criterion,)) is AcceptanceState.BLOCKED


def test_portable_manifest_rejects_unsafe_paths_and_detects_mutation(tmp_path: Path):
    payload = tmp_path / "result.json"
    payload.write_text('{"value": 1}\n', encoding="utf-8")
    manifest = build_artifact_manifest(
        tmp_path,
        ["result.json"],
        contract_version="test-v1",
    )
    assert verify_artifact_manifest(tmp_path, manifest).status == "verified"
    payload.write_text('{"value": 2}\n', encoding="utf-8")
    assert verify_artifact_manifest(tmp_path, manifest).status == "hash_mismatch"
    with pytest.raises(ValueError):
        safe_archive_member("../escape.json")
