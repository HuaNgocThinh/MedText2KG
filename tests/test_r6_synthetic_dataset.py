"""CPU-only tests for R6 development fixture preparation and Gold safeguards."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from medtext2kg.datasets.r6_synthetic import (
    R6_GUIDELINE_VERSION,
    R6_SPEC_PATH,
    AnnotationEntitySubmission,
    AnnotationSubmission,
    GroupedDocument,
    R6PreparationError,
    ReviewEvidence,
    ReviewLifecycle,
    ScenarioSpec,
    _candidate_record,
    assign_grouped_split_roles,
    audit_grouped_leakage,
    evaluate_gold_eligibility,
    export_annotation_package,
    fixture_summary,
    import_annotation_submissions,
    load_r6_dataset_spec,
    prepare_development_artifacts,
    prepare_development_fixture,
    transition_review_lifecycle,
    verify_prepared_artifacts,
)
from medtext2kg.evaluation.gold_contract import TextSpan
from medtext2kg.evaluation.gold_validator import GoldDatasetValidator
from medtext2kg.ontology.r3_schema import load_r3_ontology
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.validation.ontology_validator import OntologyValidator


def _record(
    document_id: str,
    text: str,
    *,
    role: str = "development",
    patient: str | None = None,
    family: str | None = None,
    parent: str | None = None,
    transform: str | None = None,
) -> GroupedDocument:
    return GroupedDocument(
        document_id=document_id,
        source_text=text,
        role=role,  # type: ignore[arg-type]
        patient_id=patient,
        scenario_family_id=family,
        parent_lineage_id=parent,
        transformation_lineage_id=transform,
    )


def _review(reviewer: str, *, fixture: bool = False, guideline: str = R6_GUIDELINE_VERSION):
    return ReviewEvidence(
        reviewer_id=reviewer,
        guideline_version=guideline,
        reviewed_at=datetime(2026, 1, 1, tzinfo=UTC),
        independent=True,
        fixture_only=fixture,
    )


def _spec_payload() -> dict:
    return json.loads(R6_SPEC_PATH.read_text(encoding="utf-8"))


def test_fixture_covers_r3_v3_entities_relations_and_graph_contract():
    fixture = prepare_development_fixture()
    summary = fixture_summary(fixture)

    assert set(summary["entity_support"]) == {"Patient", "Disease", "Drug", "Symptom", "Test"}
    assert set(summary["relation_support"]) == {
        "HAS_DISEASE",
        "HAS_SYMPTOM",
        "TAKES",
        "TREATS",
        "UNDERWENT_TEST",
        "INDICATES",
    }
    assert load_r3_ontology().version == "3.0.0"
    validator = OntologyValidator(load_r3_ontology())
    assert all(validator.validate(graph).is_valid for graph in fixture.candidate_graphs)
    assert all(isinstance(graph, GraphIR) for graph in fixture.candidate_graphs)


def test_invalid_direction_and_missing_spec_field_fail_closed(tmp_path):
    payload = _spec_payload()
    scenario = payload["scenarios"][0]
    scenario["relations"][0]["source_entity_id"] = "disease"
    wrong_direction = tmp_path / "wrong-direction.json"
    wrong_direction.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(R6PreparationError, match="expects Patient→Disease"):
        load_r6_dataset_spec(wrong_direction)

    payload = _spec_payload()
    del payload["scenarios"][0]["scenario_family_id"]
    missing_field = tmp_path / "missing-field.json"
    missing_field.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(R6PreparationError, match="invalid R6 scenario specification"):
        load_r6_dataset_spec(missing_field)


def test_candidate_gold_is_structurally_validated_but_never_promoted():
    fixture = prepare_development_fixture()
    validator = GoldDatasetValidator(load_r3_ontology())
    results = [
        validator.validate(fixture.candidate_gold.model_copy(update={"records": [record]}))
        for record in fixture.candidate_gold.records
    ]

    assert all(
        [error.code for error in result.errors] == ["MACHINE_GENERATED_NOT_GOLD"]
        for result in results
    )
    assert all(
        record.eligibility == "INSUFFICIENT_EVIDENCE" for record in fixture.candidate_gold.records
    )
    assert summary_is_pending(fixture)


def summary_is_pending(fixture):
    return all(record.annotation_status == "pending" for record in fixture.candidate_gold.records)


def test_unicode_evidence_uses_exact_code_point_offsets():
    scenario = ScenarioSpec.model_validate(
        {
            "document_id": "unicode-doc",
            "patient_id": None,
            "scenario_family_id": "unicode-family",
            "categories": ["F_boundary"],
            "source_text": "Résumé 🧪: asthma is mentioned.",
            "entities": [
                {"annotation_id": "disease", "entity_type": "Disease", "mention": "asthma"}
            ],
            "relations": [],
        }
    )
    record = _candidate_record(scenario)
    span = record.entities[0].span

    assert record.source_document.source_text[span.start : span.end] == "asthma"
    assert span.start == len("Résumé 🧪: ")
    assert len("Résumé 🧪: ".encode("utf-8")) > span.start


def test_annotation_import_checks_source_hash_guideline_and_exact_spans(tmp_path):
    fixture = prepare_development_fixture()
    source = fixture.registry[0]
    start = source.source_text.index(source.source_text.split()[0])
    mention = source.source_text[start : start + len(source.source_text.split()[0])]
    valid = AnnotationSubmission(
        document_id=source.document_id,
        source_sha256=source.source_sha256,
        reviewer_id="reviewer-test",
        guideline_version=R6_GUIDELINE_VERSION,
        guideline_sha256=source.guideline_sha256,
        submitted_at=datetime(2026, 1, 1, tzinfo=UTC),
        fixture_only=True,
        entities=(
            AnnotationEntitySubmission(
                annotation_id="entity-test",
                entity_type="Patient",
                mention=mention,
                span={"start": start, "end": start + len(mention)},
            ),
        ),
    )
    submission_file = tmp_path / "annotations.jsonl"
    submission_file.write_text(valid.model_dump_json() + "\n", encoding="utf-8")
    imported = import_annotation_submissions(submission_file, fixture.registry)
    assert imported == (valid,)

    bad_hash = valid.model_copy(update={"source_sha256": "0" * 64})
    submission_file.write_text(bad_hash.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(R6PreparationError, match="source checksum mismatch"):
        import_annotation_submissions(submission_file, fixture.registry)

    bad_span = valid.model_copy(
        update={
            "entities": (valid.entities[0].model_copy(update={"span": TextSpan(start=0, end=1)}),)
        }
    )
    submission_file.write_text(bad_span.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(R6PreparationError, match="entity evidence mismatch"):
        import_annotation_submissions(submission_file, fixture.registry)

    bad_guideline = valid.model_copy(update={"guideline_sha256": "0" * 64})
    submission_file.write_text(bad_guideline.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(R6PreparationError, match="guideline checksum mismatch"):
        import_annotation_submissions(submission_file, fixture.registry)


@pytest.mark.parametrize("span", [(-1, 2), (2, 2), (3, 2)])
def test_annotation_import_rejects_invalid_entity_offsets(tmp_path, span):
    fixture = prepare_development_fixture()
    source = fixture.registry[0]
    mention = source.source_text[:1]
    submission = AnnotationSubmission(
        document_id=source.document_id,
        source_sha256=source.source_sha256,
        reviewer_id="reviewer-test",
        guideline_version=R6_GUIDELINE_VERSION,
        guideline_sha256=source.guideline_sha256,
        submitted_at=datetime(2026, 1, 1, tzinfo=UTC),
        fixture_only=True,
        entities=(
            AnnotationEntitySubmission(
                annotation_id="entity-test",
                entity_type="Patient",
                mention=mention,
                span=TextSpan(start=span[0], end=span[1]),
            ),
        ),
    )
    path = tmp_path / "invalid-offset.jsonl"
    path.write_text(submission.model_dump_json() + "\n", encoding="utf-8")

    with pytest.raises(R6PreparationError, match="entity evidence mismatch"):
        import_annotation_submissions(path, fixture.registry)


def test_annotation_import_rejects_registry_duplicates_and_registry_hash_drift(tmp_path):
    fixture = prepare_development_fixture()
    source = fixture.registry[0]
    token = source.source_text.split()[0]
    start = source.source_text.index(token)
    submission = AnnotationSubmission(
        document_id=source.document_id,
        source_sha256=source.source_sha256,
        reviewer_id="reviewer-test",
        guideline_version=R6_GUIDELINE_VERSION,
        guideline_sha256=source.guideline_sha256,
        submitted_at=datetime(2026, 1, 1, tzinfo=UTC),
        fixture_only=True,
        entities=(
            AnnotationEntitySubmission(
                annotation_id="entity-test",
                entity_type="Patient",
                mention=token,
                span=TextSpan(start=start, end=start + len(token)),
            ),
        ),
    )
    path = tmp_path / "annotations.jsonl"
    path.write_text(submission.model_dump_json() + "\n", encoding="utf-8")

    with pytest.raises(R6PreparationError, match="registry document IDs must be unique"):
        import_annotation_submissions(path, (source, source))

    corrupted = source.model_copy(update={"source_sha256": "0" * 64})
    path.write_text(
        submission.model_copy(update={"source_sha256": corrupted.source_sha256}).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(R6PreparationError, match="source registry checksum mismatch"):
        import_annotation_submissions(path, (corrupted,))


def test_annotation_submission_rejects_invalid_types_direction_and_duplicate_ids():
    with pytest.raises(ValidationError, match="unsupported entity type"):
        AnnotationSubmission(
            document_id="doc",
            source_sha256="0" * 64,
            reviewer_id="r1",
            guideline_version=R6_GUIDELINE_VERSION,
            guideline_sha256="0" * 64,
            submitted_at=datetime(2026, 1, 1, tzinfo=UTC),
            entities=(
                AnnotationEntitySubmission(
                    annotation_id="x",
                    entity_type="Unknown",
                    mention="x",
                    span=TextSpan(start=0, end=1),
                ),
            ),
        )

    with pytest.raises(ValidationError, match="expects Patient→Disease"):
        AnnotationSubmission(
            document_id="doc",
            source_sha256="0" * 64,
            reviewer_id="r1",
            guideline_version=R6_GUIDELINE_VERSION,
            guideline_sha256="0" * 64,
            submitted_at=datetime(2026, 1, 1, tzinfo=UTC),
            entities=(
                AnnotationEntitySubmission(
                    annotation_id="disease",
                    entity_type="Disease",
                    mention="disease",
                    span=TextSpan(start=0, end=7),
                ),
                AnnotationEntitySubmission(
                    annotation_id="patient",
                    entity_type="Patient",
                    mention="patient",
                    span=TextSpan(start=8, end=15),
                ),
            ),
            relations=(
                {
                    "annotation_id": "r1",
                    "source_entity_id": "disease",
                    "target_entity_id": "patient",
                    "relation_type": "HAS_DISEASE",
                    "evidence_text": "patient disease",
                    "evidence_span": {"start": 0, "end": 15},
                },
            ),
        )

    with pytest.raises(ValidationError, match="entity annotation IDs must be unique"):
        AnnotationSubmission(
            document_id="doc",
            source_sha256="0" * 64,
            reviewer_id="r1",
            guideline_version=R6_GUIDELINE_VERSION,
            guideline_sha256="0" * 64,
            submitted_at=datetime(2026, 1, 1, tzinfo=UTC),
            entities=(
                AnnotationEntitySubmission(
                    annotation_id="same",
                    entity_type="Patient",
                    mention="patient",
                    span=TextSpan(start=0, end=7),
                ),
                AnnotationEntitySubmission(
                    annotation_id="same",
                    entity_type="Disease",
                    mention="disease",
                    span=TextSpan(start=8, end=15),
                ),
            ),
        )


def test_submission_schema_requires_spans_and_rejects_missing_fields():
    with pytest.raises(ValidationError):
        AnnotationEntitySubmission.model_validate(
            {"annotation_id": "e1", "entity_type": "Disease", "mention": "asthma"}
        )


def test_annotation_package_is_blind_and_excludes_candidate_outputs(tmp_path):
    fixture = prepare_development_fixture()
    destination = tmp_path / "blind-package"
    checksums = export_annotation_package(destination, fixture.registry)
    source_payload = [
        json.loads(line)
        for line in (destination / "source_documents.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    tasks_payload = [
        json.loads(line)
        for line in (destination / "blank_annotation_tasks.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    manifest = json.loads((destination / "package_manifest.json").read_text(encoding="utf-8"))

    assert len(source_payload) == len(fixture.registry)
    assert all(task["entities"] == [] and task["relations"] == [] for task in tasks_payload)
    assert manifest["contains_candidate_references"] is False
    assert manifest["contains_model_predictions"] is False
    assert "candidate_reference_gold_contract.json" not in checksums
    assert "development_candidate_graphs.jsonl" not in checksums
    assert set(manifest["files"]) == {
        "source_documents.jsonl",
        "blank_annotation_tasks.jsonl",
        "annotation_guideline_v1_draft.md",
        "README.md",
    }


def test_gold_eligibility_fails_closed_for_pending_disputed_fixture_and_bad_guideline():
    fixture = prepare_development_fixture()
    reviewers = (_review("r1"), _review("r2"))
    adjudicator = _review("r3").model_copy(update={"adjudication_decision": "accept"})
    for state, _fixture_flag, extra_blocker in (
        (ReviewLifecycle.PENDING_HUMAN_REVIEW, False, "ANNOTATION_NOT_ADJUDICATED"),
        (ReviewLifecycle.DISPUTED, False, "ANNOTATION_NOT_ADJUDICATED"),
        (ReviewLifecycle.ADJUDICATED, True, "DEVELOPMENT_FIXTURE_INELIGIBLE"),
    ):
        result = evaluate_gold_eligibility(
            state=state,
            guideline_bytes=fixture.guideline_bytes,
            initial_reviews=reviewers,
            adjudication=adjudicator,
            source_record=fixture.registry[0],
            gold_dataset=fixture.candidate_gold,
        )
        assert result.eligible is False
        assert extra_blocker in result.blockers

    wrong_guideline = evaluate_gold_eligibility(
        state=ReviewLifecycle.ADJUDICATED,
        guideline_bytes=fixture.guideline_bytes,
        initial_reviews=(_review("r1", guideline="old"), _review("r2", guideline="old")),
        adjudication=adjudicator,
        source_record=fixture.registry[0],
        gold_dataset=fixture.candidate_gold,
    )
    assert "INITIAL_REVIEW_GUIDELINE_VERSION_MISMATCH" in wrong_guideline.blockers
    assert "ANNOTATION_GUIDELINE_NOT_APPROVED" in wrong_guideline.blockers
    bad_adjudicator = adjudicator.model_copy(update={"guideline_version": "old"})
    bad_adjudication = evaluate_gold_eligibility(
        state=ReviewLifecycle.ADJUDICATED,
        guideline_bytes=fixture.guideline_bytes,
        initial_reviews=reviewers,
        adjudication=bad_adjudicator,
        source_record=fixture.registry[0],
        gold_dataset=fixture.candidate_gold,
    )
    assert "ADJUDICATION_PROVENANCE_INVALID" in bad_adjudication.blockers


def test_gold_status_flags_cannot_bypass_source_gold_or_fixture_checks():
    fixture = prepare_development_fixture()
    source = fixture.registry[0]
    reviews = (_review("r1"), _review("r2"))
    adjudicator = _review("r3").model_copy(update={"adjudication_decision": "accept"})

    decision = evaluate_gold_eligibility(
        state=ReviewLifecycle.ADJUDICATED,
        guideline_bytes=fixture.guideline_bytes,
        initial_reviews=reviews,
        adjudication=adjudicator,
        source_record=source,
        gold_dataset=fixture.candidate_gold,
    )

    assert decision.eligible is False
    assert "DEVELOPMENT_FIXTURE_INELIGIBLE" in decision.blockers
    assert "R3_GOLD_VALIDATION_FAILED" in decision.blockers
    assert "ANNOTATION_GUIDELINE_NOT_APPROVED" in decision.blockers

    forged_source = source.model_copy(update={"split_role": "pilot"})
    forged = evaluate_gold_eligibility(
        state=ReviewLifecycle.ADJUDICATED,
        guideline_bytes=fixture.guideline_bytes,
        initial_reviews=reviews,
        adjudication=adjudicator,
        source_record=forged_source,
        gold_dataset=fixture.candidate_gold,
    )
    assert forged.eligible is False
    assert forged.blockers == ("SOURCE_REGISTRY_INVALID",)

    duplicate_reviewers = evaluate_gold_eligibility(
        state=ReviewLifecycle.ADJUDICATED,
        guideline_bytes=fixture.guideline_bytes,
        initial_reviews=(_review("same"), _review("same")),
        adjudication=_review("same").model_copy(update={"adjudication_decision": "accept"}),
        source_record=source,
        gold_dataset=fixture.candidate_gold,
    )
    assert "TWO_INDEPENDENT_INITIAL_ANNOTATORS_REQUIRED" in duplicate_reviewers.blockers
    assert "ADJUDICATION_PROVENANCE_INVALID" in duplicate_reviewers.blockers

    with pytest.raises(R6PreparationError, match="requires source, guideline bytes"):
        transition_review_lifecycle(
            ReviewLifecycle.ADJUDICATED,
            ReviewLifecycle.ELIGIBLE_GOLD,
            initial_reviews=reviews,
            adjudication=adjudicator,
        )

    with pytest.raises(R6PreparationError, match="two independent reviews"):
        transition_review_lifecycle(
            ReviewLifecycle.PENDING_HUMAN_REVIEW,
            ReviewLifecycle.HUMAN_REVIEWED,
            initial_reviews=(_review("r1"), _review("r2")),
            source_record=source,
            guideline_bytes=fixture.guideline_bytes,
        )


def test_lifecycle_requires_real_review_disagreement_and_adjudicator_evidence():
    fixture = prepare_development_fixture()
    approved_test_guideline = (
        "# Synthetic test guideline\n"
        "**Status:** Owner-approved.\n"
        f"**Guideline version:** `{R6_GUIDELINE_VERSION}`.\n"
    ).encode("utf-8")
    source_record = fixture.registry[0].model_copy(
        update={"guideline_sha256": hashlib.sha256(approved_test_guideline).hexdigest()}
    )
    assert (
        transition_review_lifecycle(ReviewLifecycle.CANDIDATE, ReviewLifecycle.PENDING_HUMAN_REVIEW)
        == ReviewLifecycle.PENDING_HUMAN_REVIEW
    )
    with pytest.raises(R6PreparationError, match="two independent reviews"):
        transition_review_lifecycle(
            ReviewLifecycle.PENDING_HUMAN_REVIEW,
            ReviewLifecycle.HUMAN_REVIEWED,
            initial_reviews=(_review("r1"),),
            source_record=source_record,
            guideline_bytes=approved_test_guideline,
        )

    reviews = (_review("r1"), _review("r2"))
    with pytest.raises(R6PreparationError, match="explicit annotation disagreement"):
        transition_review_lifecycle(
            ReviewLifecycle.PENDING_HUMAN_REVIEW,
            ReviewLifecycle.DISPUTED,
            initial_reviews=reviews,
            source_record=source_record,
            guideline_bytes=approved_test_guideline,
        )
    disputed = transition_review_lifecycle(
        ReviewLifecycle.PENDING_HUMAN_REVIEW,
        ReviewLifecycle.DISPUTED,
        initial_reviews=reviews,
        source_record=source_record,
        guideline_bytes=approved_test_guideline,
        disagreement_confirmed=True,
    )
    assert disputed == ReviewLifecycle.DISPUTED

    with pytest.raises(R6PreparationError, match="adjudicator evidence"):
        transition_review_lifecycle(
            disputed,
            ReviewLifecycle.ADJUDICATED,
            initial_reviews=reviews,
            source_record=source_record,
            guideline_bytes=approved_test_guideline,
        )
    adjudicator = _review("r3").model_copy(update={"adjudication_decision": "accept"})
    assert (
        transition_review_lifecycle(
            disputed,
            ReviewLifecycle.ADJUDICATED,
            initial_reviews=reviews,
            adjudication=adjudicator,
            source_record=source_record,
            guideline_bytes=approved_test_guideline,
        )
        == ReviewLifecycle.ADJUDICATED
    )


def test_lineage_grouping_is_transitive_across_three_documents():
    first = _record("a", "source a", patient="p1")
    bridge = _record("b", "source b", patient="p1", parent="parent-b")
    third = _record("c", "source c", parent="parent-b")

    assignments = assign_grouped_split_roles(
        (first, bridge, third),
        {"development": 0.5, "pilot": 0.5},
        seed=21,
    )
    assert assignments == {"a": assignments["a"], "b": assignments["a"], "c": assignments["a"]}

    cross_split = (
        first.model_copy(update={"role": "development"}),
        bridge.model_copy(update={"role": "development"}),
        third.model_copy(update={"role": "pilot"}),
    )
    audit = audit_grouped_leakage(cross_split)
    assert audit["valid"] is False
    assert audit["transitive_group_cross_split_count"] == 1


@pytest.mark.parametrize("group_field", ["patient", "family", "parent", "transform"])
def test_grouping_and_cross_split_audit_include_all_lineage_keys(group_field):
    values = {"patient": "p1", "family": "f1", "parent": "par1", "transform": "t1"}
    left = _record(
        "left", "left source text", role="development", **{group_field: values[group_field]}
    )
    right = _record(
        "right", "right source text", role="pilot", **{group_field: values[group_field]}
    )
    audit = audit_grouped_leakage((left, right))

    assert audit["valid"] is False
    assert audit["transitive_group_cross_split_count"] == 1
    assignments = assign_grouped_split_roles(
        (
            left.model_copy(update={"role": "development"}),
            right.model_copy(update={"role": "development"}),
        ),
        {"development": 0.5, "pilot": 0.5},
        seed=17,
    )
    assert assignments["left"] == assignments["right"]


def test_split_is_deterministic_and_future_test_is_disabled_by_default():
    records = tuple(_record(f"d{i}", f"unique source {i}", family=f"f{i}") for i in range(8))
    first = assign_grouped_split_roles(records, {"development": 0.75, "pilot": 0.25}, seed=17)
    second = assign_grouped_split_roles(records, {"development": 0.75, "pilot": 0.25}, seed=17)
    assert first == second
    with pytest.raises(R6PreparationError, match="unauthorized"):
        assign_grouped_split_roles(
            records,
            {"development": 0.5, "future_sealed_test": 0.5},
            seed=17,
        )


def test_exact_normalized_duplicates_and_near_duplicate_candidates_are_reported():
    records = (
        _record("dup-1", "A fictional subject has wheezing today.", family="a"),
        _record("dup-2", " a Fictional   subject has wheezing today. ", family="b"),
        _record("near-1", "A unique patient reports fatigue and wheezing now.", family="c"),
        _record(
            "near-2", "Another note: unique patient reports fatigue and wheezing now.", family="d"
        ),
    )
    audit = audit_grouped_leakage(records)

    assert audit["valid"] is False
    assert audit["exact_text_duplicate_groups"] == 0
    assert audit["normalized_text_duplicate_groups"] == 1
    assert (
        audit["near_duplicate_review_candidates"][0]["classification"]
        == "REVIEW_REQUIRED_NOT_AUTO_DUPLICATE"
    )


def test_duplicate_ids_are_rejected_by_split_and_reported_by_audit():
    records = (_record("same", "one"), _record("same", "two"))
    assert audit_grouped_leakage(records)["duplicate_document_id_count"] == 1
    with pytest.raises(R6PreparationError, match="unique"):
        assign_grouped_split_roles(records, {"development": 1.0}, seed=1)


def _file_map(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_artifacts_are_reproducible_and_manifest_checksums_verify(tmp_path):
    ontology_path = R6_SPEC_PATH.parents[1] / "ontology" / "r3_ontology_v1.yaml"
    input_hashes = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (R6_SPEC_PATH, ontology_path)
    }
    first_dir = prepare_development_artifacts(tmp_path / "one")
    second_dir = prepare_development_artifacts(tmp_path / "two")
    first_files = _file_map(first_dir)
    second_files = _file_map(second_dir)

    assert first_files == second_files
    verification = verify_prepared_artifacts(first_dir)
    assert verification["valid"] is True
    assert verification["file_count"] == len(first_files) - 1
    for relative, payload in first_files.items():
        if relative == "dataset_manifest.json":
            continue
        expected = json.loads(first_files["dataset_manifest.json"])["files"][relative]
        assert hashlib.sha256(payload).hexdigest() == expected
    assert input_hashes == {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (R6_SPEC_PATH, ontology_path)
    }


def test_artifact_verifier_detects_modified_and_unexpected_files(tmp_path):
    dataset_dir = prepare_development_artifacts(tmp_path)
    (dataset_dir / "source_registry.jsonl").write_text("tampered\n", encoding="utf-8")
    (dataset_dir / "unexpected.txt").write_text("unexpected", encoding="utf-8")

    result = verify_prepared_artifacts(dataset_dir)
    assert result["valid"] is False
    assert "source_registry.jsonl" in result["checksum_mismatches"]
    assert "unexpected.txt" in result["unexpected_files"]


def test_artifact_output_rejects_repository_paths_and_overwrite(tmp_path):
    from medtext2kg.datasets.r6_synthetic import _ensure_external_root

    with pytest.raises(R6PreparationError, match="outside the repository"):
        _ensure_external_root(Path(__file__).resolve().parents[1] / "test-artifacts")
    destination = prepare_development_artifacts(tmp_path)
    with pytest.raises(R6PreparationError, match="refusing to overwrite"):
        prepare_development_artifacts(tmp_path)
    assert destination.exists()


def test_artifact_export_uses_the_exact_prepared_input_snapshot(tmp_path):
    spec_path = tmp_path / "spec.json"
    guideline_path = tmp_path / "guideline.md"
    spec_path.write_bytes(R6_SPEC_PATH.read_bytes())
    guideline_path.write_bytes(
        (R6_SPEC_PATH.parent / "r6_synthetic_annotation_guideline_v1_draft.md").read_bytes()
    )
    fixture = prepare_development_fixture(spec_path=spec_path, guideline_path=guideline_path)

    spec_path.write_text("changed after fixture preparation", encoding="utf-8")
    guideline_path.write_text("changed guideline", encoding="utf-8")
    dataset_dir = prepare_development_artifacts(
        tmp_path / "artifact-root",
        spec_path=spec_path,
        guideline_path=guideline_path,
        prepared_fixture=fixture,
    )

    manifest = json.loads((dataset_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert (dataset_dir / "scenario_specification.json").read_bytes() == fixture.specification_bytes
    assert (
        dataset_dir / "annotation_package" / "annotation_guideline_v1_draft.md"
    ).read_bytes() == fixture.guideline_bytes
    assert manifest["specification_sha256"] == fixture.specification_sha256
    assert manifest["guideline"]["sha256"] == fixture.guideline_sha256


def test_external_root_rejects_symlink_into_repository(tmp_path):
    from medtext2kg.datasets.r6_synthetic import _ensure_external_root

    link = tmp_path / "repository-link"
    link.symlink_to(Path(__file__).resolve().parents[1], target_is_directory=True)
    with pytest.raises(R6PreparationError, match="outside the repository"):
        _ensure_external_root(link / "generated-artifacts")


def test_summary_has_no_human_gold_and_candidate_scenarios_are_unreviewed():
    fixture = prepare_development_fixture()
    summary = fixture_summary(fixture)
    registry_statuses = {item.lifecycle_status for item in fixture.registry}

    assert summary["fixture_count"] == 20
    assert summary["scenario_family_count"] == 20
    assert summary["candidate_reference_count"] == 20
    assert summary["human_reviewed_count"] == 0
    assert summary["adjudicated_count"] == 0
    assert summary["eligible_gold_count"] == 0
    assert registry_statuses == {ReviewLifecycle.CANDIDATE}


def test_fresh_fixture_text_avoids_exact_r2_r3_template_markers():
    fixture = prepare_development_fixture()
    existing_template_markers = tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"\bthe patient reports\b",
            r"\bthe patient has been diagnosed with\b",
            r"\bthe patient has\b",
            r"\b(?:i|pt) (?:have|has)\b",
            r"\bthe patient takes\b",
            r"\bpt takes\b",
            r"\bthe patient underwent\b",
            r"\b(?:i|pt) underwent\b",
            r"\bthe patient does not have\b",
            r"\bthe patient denies\b",
            r"\bthe patient is not taking\b",
            r"\bthe patient did not undergo\b",
            r"\bthe patient's chart documents\b",
            r"\bthe patient presents with\b",
            r"\bthe current medication list includes\b",
            r"\bthe stated purpose of\b",
            r"\bthe record documents completion of\b",
            r"\baccording to the report,.*provides evidence of\b",
            r"\b[a-z][a-z -]+ (?:does not )?treats? [a-z]",
            r"\b[a-z][a-z -]+ (?:does not )?indicates? [a-z]",
            r"\b(?:diagnosis|symptom|medication|test|med):",
            r"\b[a-z][a-z -]+: (?:absent|present|done|not done)\b",
        )
    )

    assert all(
        not any(pattern.search(item.source_text) for pattern in existing_template_markers)
        for item in fixture.registry
    )
