"""F03-F05 scientific scoring and paired micro-F1 regression tests."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from medtext2kg.evaluation import (
    METRIC_ENTITY,
    METRIC_RELATION,
    AcceptanceMode,
    AcceptancePlan,
    AcceptanceStatus,
    ScientificComparisonPlan,
    ScientificComparisonSpec,
    ScientificMethodology,
    TrustedComparisonApprovalRecord,
    authorize_scientific_comparison,
    compute_acceptance_plan_identity,
    configured_protocol_input_paths,
    execute_acceptance,
    execute_scientific_comparison,
    load_verified_condition_run,
    register_authorized_dataset,
    register_authorized_prediction,
    unregister_authorized_dataset,
    unregister_authorized_prediction,
    verify_scientific_comparison_artifacts,
)
from medtext2kg.evaluation.gold_contract import (
    GOLD_CONTRACT_V2_ID,
    GOLD_CONTRACT_V2_VERSION,
    AnnotationProvenance,
    GoldDataset,
    GoldDatasetV2,
    GoldEntity,
    GoldRecord,
    GoldRelation,
    SourceDocument,
    TextSpan,
)
from medtext2kg.evaluation.harness import EvaluationHarness, MockPredictionProvider
from medtext2kg.evaluation.paired_statistics import (
    PairedMicroF1Count,
    PairedStatisticsError,
    paired_micro_f1_cluster_bootstrap,
)
from medtext2kg.evaluation.scientific_readiness import (
    TRACK_B_SOURCE_SCOPE_V2,
    TRACK_B_SOURCE_SCOPE_V3,
    authorize_scientific_execution,
    build_gold_freeze_candidate,
    canonicalize_prediction_snapshot,
    capture_track_b_source_snapshot,
    verify_gold_freeze_candidate,
    write_prediction_snapshot,
)
from medtext2kg.evaluation.scientific_scoring import (
    ScientificEvaluationScope,
    ScientificScopeError,
    score_scientific_dataset,
)
from medtext2kg.evaluation.scoring import ScoringError
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.student.models import StudentPrediction, StudentPredictionStatus
from medtext2kg.validation.ontology_validator import OntologyValidator


def _comparison_record(sample_id: str, parent_id: str | None, *, empty: bool = False) -> GoldRecord:
    base = _record(sample_id, parent_id=parent_id, with_entity=False)
    if parent_id is not None:
        base = base.model_copy(update={"lineage_parent_dataset_id": "synthetic-parent-dataset"})
    if empty:
        return base.model_copy(
            update={
                "source_document": SourceDocument(
                    document_id=f"doc-{sample_id}", source_text=f"Patient no finding {sample_id}."
                )
            }
        )
    source = SourceDocument(
        document_id=f"doc-{sample_id}", source_text=f"Patient has fever {sample_id}."
    )
    patient = _entity(
        f"patient-{sample_id}", "Patient", 0, entity_type="Patient", document_id=source.document_id
    )
    symptom = _entity(
        f"symptom-{sample_id}", "fever", 12, entity_type="Symptom", document_id=source.document_id
    )
    relation = GoldRelation(
        annotation_id=f"relation-{sample_id}",
        source_document_id=source.document_id,
        source_entity_id=patient.annotation_id,
        target_entity_id=symptom.annotation_id,
        relation_type="HAS_SYMPTOM",
        annotation_status="complete",
        review_status="approved",
        provenance=_prov(f"relation-{sample_id}"),
    )
    return base.model_copy(
        update={
            "source_document": source,
            "entities": [patient, symptom],
            "relations": [relation],
        }
    )


def _comparison_graph(
    sample_id: str,
    *,
    relation: str = "HAS_SYMPTOM",
    reverse: bool = False,
    missing_endpoint: bool = False,
    empty: bool = False,
) -> GraphIR:
    if empty:
        return GraphIR.model_validate({"document_id": sample_id, "entities": [], "relations": []})
    entities = [
        {
            "id": "patient",
            "type": "Patient",
            "surface_form": "Patient",
            "provenance": {
                "document_id": f"doc-{sample_id}",
                "text_span": (0, 7),
            },
        },
        {
            "id": "symptom",
            "type": "Symptom",
            "surface_form": "fever",
            "provenance": {
                "document_id": f"doc-{sample_id}",
                "text_span": (12, 17),
            },
        },
    ]
    source, target = ("symptom", "patient") if reverse else ("patient", "symptom")
    if missing_endpoint:
        target = "missing"
    return GraphIR.model_validate(
        {
            "document_id": sample_id,
            "entities": entities,
            "relations": [{"source": source, "target": target, "relation": relation}],
        }
    )


def _comparison_prediction(
    sample_id: str, graph: GraphIR | None, *, status=None
) -> StudentPrediction:
    validator = OntologyValidator()
    actual_status = status
    validation = None
    if graph is not None:
        validation = validator.validate(graph)
        if actual_status is None:
            actual_status = (
                StudentPredictionStatus.VALID
                if validation.is_valid
                else StudentPredictionStatus.ONTOLOGY_INVALID
            )
    if actual_status is None:
        actual_status = StudentPredictionStatus.PARSE_ERROR
    return StudentPrediction(
        sample_id=sample_id,
        status=actual_status,
        graph=graph,
        validation=validation,
        error=(None if actual_status is StudentPredictionStatus.VALID else "synthetic failure"),
        latency_ms=1.0,
    )


def _prov(identifier: str) -> AnnotationProvenance:
    return AnnotationProvenance(
        annotation_id=f"prov-{identifier}",
        source_type="independently_adjudicated",
        independence="independent",
        review_status="approved",
        reviewer_id="synthetic-reviewer",
        adjudication_decision="accept",
    )


def _entity(
    identifier: str,
    text: str,
    start: int,
    entity_type: str = "Symptom",
    *,
    document_id: str | None = None,
) -> GoldEntity:
    document_id = document_id or f"doc-{identifier}"
    return GoldEntity(
        annotation_id=identifier,
        source_document_id=document_id,
        entity_type=entity_type,
        mention=text,
        span=TextSpan(start=start, end=start + len(text)),
        annotation_status="complete",
        review_status="approved",
        concept_mapping={"status": "no_mapping", "provenance": _prov(identifier)},
        provenance=_prov(identifier),
    )


def _record(
    sample_id: str, *, parent_id: str | None = None, with_entity: bool = True
) -> GoldRecord:
    text = "Patient has fever."
    entity = (
        _entity(f"e-{sample_id}", "fever", 12, document_id=f"doc-{sample_id}")
        if with_entity
        else None
    )
    return GoldRecord(
        sample_id=sample_id,
        source_document_id=f"doc-{sample_id}",
        source_document=SourceDocument(document_id=f"doc-{sample_id}", source_text=text),
        lineage_parent_id=parent_id,
        annotation_status="complete",
        gold_provenance=_prov(sample_id),
        entities=[entity] if entity else [],
        relations=[],
    )


def _dataset(records: list[GoldRecord]) -> GoldDataset:
    return GoldDataset(
        contract_id="r5_05_gold_validation_contract_v1",
        contract_version="1.0.0",
        dataset_id="synthetic-scientific-scoring",
        dataset_version="v1",
        split="validation",
        eligibility="ELIGIBLE_VALIDATION",
        gold_provenance=_prov("dataset"),
        records=records,
    )


def test_r5_scientific_scorer_rejects_gold_contract_v2_without_reinterpreting_mapping():
    payload = _dataset([_record("v2-not-scored")]).model_dump(mode="json")
    payload["contract_id"] = GOLD_CONTRACT_V2_ID
    payload["contract_version"] = GOLD_CONTRACT_V2_VERSION
    payload["records"][0]["entities"][0]["concept_mapping"] = {
        "status": "not_assessed",
        "concept_id": None,
        "ontology_id": None,
        "ontology_version": None,
        "provenance": None,
    }
    gold = GoldDatasetV2.model_validate(payload)

    with pytest.raises(ScoringError, match="contract v2 concept mapping is deferred"):
        score_scientific_dataset(gold, {}, scope=_scope())


def _scope(*, exhaustive_entities=("Symptom",), partial_entities=(), exhaustive_relations=()):
    return ScientificEvaluationScope(
        scope_id="synthetic-scope",
        applicable_entity_types=tuple(sorted(set(exhaustive_entities) | set(partial_entities))),
        exhaustive_entity_types=tuple(exhaustive_entities),
        partial_entity_types=tuple(partial_entities),
        applicable_relation_types=tuple(exhaustive_relations),
        exhaustive_relation_types=tuple(exhaustive_relations),
        provenance_reference="synthetic-fixture",
    )


def _graph(sample_id: str, *, include_entity: bool = True, invalid: bool = False) -> GraphIR:
    entities = []
    if include_entity:
        entities = [
            {
                "id": "p1",
                "type": "Symptom",
                "surface_form": "fever",
                "provenance": {"document_id": f"doc-{sample_id}", "text_span": (12, 17)},
            }
        ]
    relations = []
    if invalid:
        relations = [{"source": "p1", "target": "missing", "relation": "HAS_NAME"}]
    return GraphIR.model_validate(
        {"document_id": sample_id, "entities": entities, "relations": relations}
    )


def test_f03_end_to_end_failures_are_false_negatives_but_conditional_excludes_them():
    gold = _dataset([_record(f"s{i}") for i in range(1, 6)] + [_record("s6", with_entity=False)])
    predictions = {
        "s1": _graph("s1"),
        "s2": StudentPrediction(
            sample_id="s2",
            status=StudentPredictionStatus.GENERATION_ERROR,
            error="synthetic",
            latency_ms=0,
        ),
        "s3": StudentPrediction(
            sample_id="s3",
            status=StudentPredictionStatus.PARSE_ERROR,
            error="synthetic",
            latency_ms=0,
        ),
        "s4": None,
        "s5": _graph("s5", invalid=True),
        "s6": _graph("s6", include_entity=False),
    }
    report = score_scientific_dataset(gold, predictions, scope=_scope())
    end = report.end_to_end_metrics["scientific_entity_end_to_end_micro_f1_v1"]
    conditional = report.conditional_metrics["scientific_entity_conditional_micro_f1_v1"]
    assert end.counts.model_dump() == {"tp": 2, "fp": 0, "fn": 3}
    assert end.f1 == pytest.approx(4 / 7)
    assert conditional.counts.model_dump() == {"tp": 2, "fp": 0, "fn": 0}
    assert conditional.f1 == 1.0
    assert report.inference_failure_count == 3
    assert report.conditional_sample_count == 3
    assert report.coverage["conditional"] == pytest.approx(3 / 6)
    assert report.samples[4].outcome.value == "ontology_invalid"
    assert "parent_cluster_bootstrap_micro_f1_v1" in report.statistical_policy
    assert "scientific_entity_end_to_end_micro_f1_v1" in report.metric_identities


def test_f03_all_failures_and_empty_gold_are_not_perfect():
    gold = _dataset([_record("s1"), _record("s2", with_entity=False)])
    report = score_scientific_dataset(
        gold,
        {
            "s1": StudentPrediction(
                sample_id="s1",
                status=StudentPredictionStatus.GENERATION_ERROR,
                error="x",
                latency_ms=0,
            ),
            "s2": None,
        },
        scope=_scope(),
    )
    metric = report.end_to_end_metrics["scientific_entity_end_to_end_micro_f1_v1"]
    assert metric.counts.model_dump() == {"tp": 0, "fp": 0, "fn": 1}
    assert metric.f1 == 0.0
    assert (
        report.conditional_metrics["scientific_entity_conditional_micro_f1_v1"].status.value
        == "NOT_EVALUABLE_DUE_TO_INFERENCE_FAILURE"
    )


def test_f03_unavailable_gold_is_not_converted_to_zero_or_eligible_support():
    unavailable = _record("unavailable").model_copy(update={"annotation_status": "unavailable"})
    gold = _dataset([unavailable]).model_copy(update={"eligibility": "ELIGIBLE_DEVELOPMENT_ONLY"})
    report = score_scientific_dataset(
        gold,
        {"unavailable": _graph("unavailable")},
        scope=_scope(),
    )
    metric = report.end_to_end_metrics["scientific_entity_end_to_end_micro_f1_v1"]
    assert report.gold_unavailable_count == 1
    assert report.applicable_sample_count == 0
    assert metric.status.value == "NOT_EVALUABLE"
    assert metric.counts.model_dump() == {"tp": 0, "fp": 0, "fn": 0}


def test_f09_exhaustive_empty_gold_counts_in_scope_predictions_as_false_positive():
    report = score_scientific_dataset(
        _dataset([_record("empty", with_entity=False)]),
        {"empty": _graph("empty")},
        scope=_scope(),
    )
    metric = report.end_to_end_metrics["scientific_entity_end_to_end_micro_f1_v1"]
    assert metric.counts.model_dump() == {"tp": 0, "fp": 1, "fn": 0}
    assert metric.status.value == "APPLICABLE"
    assert metric.f1 == 0.0


def test_f05_partial_scope_excludes_unexhaustive_predictions_without_counting_fp():
    record = _record("partial")
    disease = _entity("disease", "Patient", 0, entity_type="Disease", document_id="doc-partial")
    record = record.model_copy(update={"entities": [record.entities[0], disease]})
    gold = _dataset([record])
    graph = GraphIR.model_validate(
        {
            "document_id": "partial",
            "entities": [
                {
                    "id": "s",
                    "type": "Symptom",
                    "surface_form": "fever",
                    "provenance": {"document_id": "doc-partial", "text_span": (12, 17)},
                },
                {
                    "id": "d",
                    "type": "Disease",
                    "surface_form": "Patient",
                    "provenance": {"document_id": "doc-partial", "text_span": (0, 7)},
                },
            ],
        }
    )
    report = score_scientific_dataset(
        gold,
        {"partial": graph},
        scope=_scope(exhaustive_entities=("Symptom",), partial_entities=("Disease",)),
    )
    metric = report.end_to_end_metrics["scientific_entity_end_to_end_micro_f1_v1"]
    assert metric.counts.model_dump() == {"tp": 1, "fp": 0, "fn": 0}
    assert report.samples[0].excluded_entity_predictions == 1
    assert report.samples[0].gold_entities_excluded_by_scope == 1


def test_f05_scope_conflicts_and_prediction_dependent_changes_are_rejected():
    with pytest.raises((ScientificScopeError, ValidationError)):
        ScientificEvaluationScope(
            scope_id="bad",
            applicable_entity_types=("Disease",),
            exhaustive_entity_types=("Symptom",),
            provenance_reference="x",
        )
    scope = _scope()
    assert scope.identity == ScientificEvaluationScope.model_validate(scope.model_dump()).identity


def _count(
    sample_id: str, parent: str, tp: int, fp: int, fn: int, *, scope_id="scope"
) -> PairedMicroF1Count:
    return PairedMicroF1Count(
        sample_id=sample_id,
        parent_id=parent,
        metric="entity_f1",
        metric_version="scientific_v1",
        scope_id=scope_id,
        scope_version="1",
        tp=tp,
        fp=fp,
        fn=fn,
    )


def test_f04_parent_cluster_bootstrap_recomputes_micro_f1_and_is_deterministic():
    left = [_count("s1", "p1", 1, 0, 0), _count("s2", "p1", 0, 0, 9), _count("s3", "p2", 1, 0, 0)]
    right = [_count("s1", "p1", 1, 0, 0), _count("s2", "p1", 1, 0, 8), _count("s3", "p2", 1, 0, 0)]
    first = paired_micro_f1_cluster_bootstrap(
        left, right, resamples=500, seed=42, minimum_usable_replicates=100
    )
    second = paired_micro_f1_cluster_bootstrap(
        left, right, resamples=500, seed=42, minimum_usable_replicates=100
    )
    assert first == second
    assert first.left_micro_f1 == pytest.approx(4 / 13)
    assert first.right_micro_f1 == pytest.approx(3 / 7)
    assert first.delta_right_minus_left == pytest.approx(3 / 7 - 4 / 13)
    assert first.interval95 is not None
    assert first.minimum_usable_replicates == 100
    assert first.usable_replicate_proportion == 1.0
    average_sample_f1 = ((1.0) + 0.0 + 1.0) / 3
    assert average_sample_f1 != pytest.approx(first.left_micro_f1)
    assert first.hypothesis_test_applicable is False


def test_f04_rejects_incompatible_rows_and_reports_insufficient_clusters():
    left = [_count("s1", "p1", 1, 0, 0)]
    right = [_count("s1", "p1", 1, 0, 0)]
    result = paired_micro_f1_cluster_bootstrap(left, right, resamples=20)
    assert result.status == "NOT_APPLICABLE"
    assert result.interval95 is None
    with pytest.raises(PairedStatisticsError):
        paired_micro_f1_cluster_bootstrap(left, [_count("s2", "p1", 1, 0, 0)])
    with pytest.raises(PairedStatisticsError):
        paired_micro_f1_cluster_bootstrap(
            [_count("s1", "unknown", 1, 0, 0), _count("s2", "p2", 1, 0, 0)],
            [_count("s1", "unknown", 1, 0, 0), _count("s2", "p2", 1, 0, 0)],
        )


def test_f04_rejects_scope_mismatch_and_invalid_counts():
    left = [_count("s1", "p1", 1, 0, 0)]
    right = [_count("s1", "p1", 1, 0, 0, scope_id="other")]
    with pytest.raises(PairedStatisticsError):
        paired_micro_f1_cluster_bootstrap(left, right)
    mismatched_parent = [row.model_copy(update={"parent_id": "other"}) for row in left]
    with pytest.raises(PairedStatisticsError, match="parent_id"):
        paired_micro_f1_cluster_bootstrap(left, mismatched_parent)
    with pytest.raises(ValidationError):
        _count("s1", "p1", -1, 0, 0)


def test_f04_rejects_inconsistent_paired_gold_support():
    left = [_count("s1", "p1", 1, 0, 0), _count("s2", "p2", 0, 0, 1)]
    right = [_count("s1", "p1", 0, 0, 0), _count("s2", "p2", 1, 0, 0)]
    with pytest.raises(PairedStatisticsError, match="Gold support"):
        paired_micro_f1_cluster_bootstrap(left, right, resamples=20)


def test_f09_directed_relation_counts_and_malformed_endpoint_penalty():
    source = _entity("e-source", "fever", 12, entity_type="Patient", document_id="doc-rel")
    target = _entity("e-target", "cough", 18, document_id="doc-rel")
    relation = GoldRelation(
        annotation_id="r-rel",
        source_document_id="doc-rel",
        source_entity_id="e-source",
        target_entity_id="e-target",
        relation_type="HAS_SYMPTOM",
        annotation_status="complete",
        review_status="approved",
        provenance=_prov("rel"),
    )
    record = _record("rel", with_entity=False).model_copy(
        update={
            "source_document": SourceDocument(
                document_id="doc-rel", source_text="Patient has fever cough."
            ),
            "entities": [source, target],
            "relations": [relation],
        }
    )
    gold = _dataset([record])
    scope = _scope(
        exhaustive_entities=("Patient", "Symptom"),
        exhaustive_relations=("HAS_SYMPTOM", "TAKES"),
    )

    def graph(relations):
        return GraphIR.model_validate(
            {
                "document_id": "rel",
                "entities": [
                    {
                        "id": "p1",
                        "type": "Patient",
                        "surface_form": "fever",
                        "provenance": {"document_id": "doc-rel", "text_span": (12, 17)},
                    },
                    {
                        "id": "p2",
                        "type": "Symptom",
                        "surface_form": "cough",
                        "provenance": {"document_id": "doc-rel", "text_span": (18, 23)},
                    },
                ],
                "relations": relations,
            }
        )

    def counts(prediction):
        return (
            score_scientific_dataset(gold, {"rel": prediction}, scope=scope)
            .end_to_end_metrics["scientific_relation_end_to_end_micro_f1_v1"]
            .counts.model_dump()
        )

    assert counts(graph([{"source": "p1", "target": "p2", "relation": "HAS_SYMPTOM"}])) == {
        "tp": 1,
        "fp": 0,
        "fn": 0,
    }
    assert counts(graph([{"source": "p1", "target": "p2", "relation": "TAKES"}])) == {
        "tp": 0,
        "fp": 1,
        "fn": 1,
    }
    assert counts(graph([{"source": "p2", "target": "p1", "relation": "HAS_SYMPTOM"}])) == {
        "tp": 0,
        "fp": 1,
        "fn": 1,
    }
    assert counts(graph([])) == {"tp": 0, "fp": 0, "fn": 1}
    assert counts(graph([{"source": "p1", "target": "missing", "relation": "HAS_SYMPTOM"}])) == {
        "tp": 0,
        "fp": 1,
        "fn": 1,
    }
    assert counts(
        StudentPrediction(
            sample_id="rel",
            status=StudentPredictionStatus.PARSE_ERROR,
            error="synthetic",
            latency_ms=0,
        )
    ) == {"tp": 0, "fp": 0, "fn": 1}


def test_scientific_harness_path_propagates_scope_and_failures():
    gold = _dataset([_record("h1"), _record("h2")])
    scope = _scope()
    harness = EvaluationHarness()
    report = harness.run_scientific_evaluation(
        gold, MockPredictionProvider({"h1": _graph("h1"), "h2": None}), scope
    )
    assert report.scope_identity == scope.identity
    assert report.inference_failure_count == 1
    assert report.end_to_end_metrics["scientific_entity_end_to_end_micro_f1_v1"].counts.fn == 1
    assert report.scientific_acceptance == "BLOCKED"


def test_f08_checkout_equivalent_source_snapshot_excludes_ignored_protocol(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    current = capture_track_b_source_snapshot(
        repo_root,
        source_scope=TRACK_B_SOURCE_SCOPE_V2,
        snapshot_id="r5_05_07_track_b_source_snapshot_v2",
    )
    checkout = tmp_path / "checkout-equivalent"
    for relative in TRACK_B_SOURCE_SCOPE_V2:
        source = repo_root / relative
        target = checkout / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    recreated = capture_track_b_source_snapshot(
        checkout,
        source_scope=TRACK_B_SOURCE_SCOPE_V2,
        snapshot_id="r5_05_07_track_b_source_snapshot_v2",
    )
    assert recreated.aggregate_sha256 == current.aggregate_sha256
    assert not (
        checkout / "docs/r5/r5_05_02_scientific_evaluation_protocol_v1_0_2_draft.md"
    ).exists()
    mutated = checkout / "src/medtext2kg/evaluation/scientific_scoring.py"
    mutated.write_bytes(mutated.read_bytes() + b"\n# proposed-checkout mutation\n")
    changed = capture_track_b_source_snapshot(
        checkout,
        source_scope=TRACK_B_SOURCE_SCOPE_V2,
        snapshot_id="r5_05_07_track_b_source_snapshot_v2",
    )
    assert changed.aggregate_sha256 != current.aggregate_sha256


def test_f10_checkout_equivalent_comparison_source_snapshot_is_reproducible(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    current = capture_track_b_source_snapshot(
        repo_root,
        source_scope=TRACK_B_SOURCE_SCOPE_V3,
        snapshot_id="r5_05_07_track_b_source_snapshot_v3",
    )
    checkout = tmp_path / "checkout-equivalent-v3"
    for relative in TRACK_B_SOURCE_SCOPE_V3:
        source = repo_root / relative
        target = checkout / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    recreated = capture_track_b_source_snapshot(
        checkout,
        source_scope=TRACK_B_SOURCE_SCOPE_V3,
        snapshot_id="r5_05_07_track_b_source_snapshot_v3",
    )
    assert recreated.aggregate_sha256 == current.aggregate_sha256
    assert not (checkout / "AGENTS.md").exists()
    mutated = checkout / "src/medtext2kg/evaluation/scientific_comparison.py"
    mutated.write_bytes(mutated.read_bytes() + b"\n# comparison snapshot mutation\n")
    changed = capture_track_b_source_snapshot(
        checkout,
        source_scope=TRACK_B_SOURCE_SCOPE_V3,
        snapshot_id="r5_05_07_track_b_source_snapshot_v3",
    )
    assert changed.aggregate_sha256 != current.aggregate_sha256


def test_f10_f12_authorized_three_condition_comparison_and_tamper_rejection(tmp_path: Path):
    """Run A/B/C1 through the real acceptance boundary before comparing artifacts."""
    repo_root = Path(__file__).resolve().parents[1]
    records = [
        _comparison_record("s1", "parent-1"),
        _comparison_record("s2", "parent-1"),
        _comparison_record("s3", "parent-2"),
        _comparison_record("s4", "parent-2", empty=True),
    ]
    dataset = _dataset(records).model_copy(update={"dataset_id": "synthetic-comparison"})
    gold_bytes = dataset.model_dump_json().encode("utf-8")
    gold_digest = hashlib.sha256(gold_bytes).hexdigest()
    gold = tmp_path / "gold.json"
    gold.write_bytes(gold_bytes)
    freeze = build_gold_freeze_candidate(dataset, source_artifact_sha256=gold_digest).model_copy(
        update={"freeze_status": "OWNER_APPROVED"}
    )
    assert verify_gold_freeze_candidate(
        freeze, dataset, artifact_path=gold, artifact_root=tmp_path
    ).verified

    protocol_source, matrix_source = configured_protocol_input_paths()
    protocol = tmp_path / "approved_protocol.md"
    protocol.write_text(
        protocol_source.read_text(encoding="utf-8").replace(
            "DRAFT — PENDING OWNER APPROVAL", "APPROVED"
        ),
        encoding="utf-8",
    )
    (tmp_path / matrix_source.name).write_bytes(matrix_source.read_bytes())
    scope = ScientificEvaluationScope(
        scope_id="synthetic-comparison-scope",
        applicable_entity_types=("Patient", "Symptom"),
        exhaustive_entity_types=("Patient", "Symptom"),
        applicable_relation_types=("HAS_SYMPTOM",),
        exhaustive_relation_types=("HAS_SYMPTOM",),
        provenance_reference="synthetic-comparison-test-only",
    )
    methodology = ScientificMethodology(
        methodology_id="synthetic-comparison-methodology",
        methodology_version="1.0.0",
        evaluation_scope=scope,
        scope_provenance="synthetic-comparison-test-only",
        eligible_sample_set_sha256=freeze.selected_sample_set_sha256,
        parent_cluster_mapping_identity="synthetic-parent-map-v1",
        comparison_family_identity="synthetic-primary-family-v1",
        participating_conditions=("A", "B", "C1"),
    )
    sample_ids = [record.sample_id for record in records]
    prediction_specs = {
        "A": {
            "s1": _comparison_prediction("s1", _comparison_graph("s1")),
            "s2": _comparison_prediction("s2", _comparison_graph("s2")),
            "s3": _comparison_prediction("s3", _comparison_graph("s3", reverse=True)),
            "s4": _comparison_prediction("s4", _comparison_graph("s4")),
        },
        "B": {
            "s1": _comparison_prediction("s1", _comparison_graph("s1")),
            "s2": _comparison_prediction("s2", None, status=StudentPredictionStatus.PARSE_ERROR),
            "s3": _comparison_prediction("s3", _comparison_graph("s3")),
            "s4": _comparison_prediction("s4", _comparison_graph("s4", empty=True)),
        },
        "C1": {
            "s1": _comparison_prediction("s1", _comparison_graph("s1")),
            "s2": _comparison_prediction("s2", _comparison_graph("s2", relation="TAKES")),
            "s3": _comparison_prediction("s3", _comparison_graph("s3")),
            "s4": _comparison_prediction("s4", _comparison_graph("s4")),
        },
    }
    loaded_runs = []
    for condition, by_id in prediction_specs.items():
        predictions = [by_id[sample_id] for sample_id in sample_ids]
        prediction_bytes, prediction_provenance = canonicalize_prediction_snapshot(
            predictions,
            expected_sample_ids=sample_ids,
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.dataset_version,
            model_name=f"synthetic-{condition}",
            model_revision="synthetic-revision",
            adapter_id=f"adapter-{condition}",
            tokenizer_revision="synthetic-tokenizer",
            prompt_version="synthetic-prompt-v1",
            run_id=f"synthetic-run-{condition}",
            inference_config={"condition": condition, "seed": 42},
        )
        prediction_path = tmp_path / f"{condition}.jsonl"
        write_prediction_snapshot(prediction_path, prediction_bytes)
        plan = AcceptancePlan(
            plan_id=f"synthetic-comparison-{condition.lower()}",
            mode=AcceptanceMode.SCIENTIFIC,
            synthetic_fixture=False,
            protocol_document=str(protocol),
            protocol_document_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
            protocol_status="APPROVED",
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.dataset_version,
            split=dataset.split,
            eligibility="ELIGIBLE_VALIDATION",
            dataset_sha256=gold_digest,
            prediction_sha256=prediction_provenance.prediction_sha256,
            model_name=f"synthetic-{condition}",
            model_revision="synthetic-revision",
            prompt_version="synthetic-prompt-v1",
            adapter_id=f"adapter-{condition}",
            adapter_sha256=(condition.lower() * 64)[:64],
            tokenizer_revision="synthetic-tokenizer",
            ontology_identity="synthetic-ontology-v1",
            index_identity="synthetic-index-v1",
            permitted_artifact_paths=(str(gold), str(prediction_path)),
            inference_config={"condition": condition, "seed": 42},
            scientific_methodology=methodology,
            approval_record_sha256="0" * 64,
        )
        plan = plan.model_copy(
            update={"plan_identity_sha256": compute_acceptance_plan_identity(plan)}
        )
        approval = tmp_path / f"approval-{condition}.json"
        approval_payload = {
            "approval_record_id": f"synthetic-comparison-approval-{condition}",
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
        approval.write_text(json.dumps(approval_payload, sort_keys=True), encoding="utf-8")
        plan = plan.model_copy(
            update={"approval_record_sha256": hashlib.sha256(approval.read_bytes()).hexdigest()}
        )
        source_snapshot = capture_track_b_source_snapshot(repo_root)
        grant = authorize_scientific_execution(
            plan=plan,
            trusted_approval_record_path=approval,
            trusted_approval_anchor=plan.approval_record_sha256,
            trusted_plan_identity=plan.plan_identity_sha256,
            freeze_manifest=freeze,
            prediction=prediction_provenance,
            source_snapshot=source_snapshot,
            source_repo_root=repo_root,
        )
        register_authorized_dataset(
            gold,
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.dataset_version,
        )
        register_authorized_prediction(prediction_path, dataset_id=dataset.dataset_id)
        try:
            result = execute_acceptance(
                plan,
                gold_path=gold,
                prediction_path=prediction_path,
                output_dir=tmp_path / f"output-{condition}",
                trusted_approval_anchor=plan.approval_record_sha256,
                trusted_plan_identity=plan.plan_identity_sha256,
                trusted_approval_record_path=approval,
                repo_root=repo_root,
                scientific_authorization=grant,
            )
        finally:
            unregister_authorized_dataset(gold)
            unregister_authorized_prediction(prediction_path)
        assert result.status is AcceptanceStatus.COMPLETED
        assert result.scientific_verdict == "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"
        output = tmp_path / f"output-{condition}"
        loaded_runs.append(
            load_verified_condition_run(
                condition,
                scoring_report_path=output / "scientific_scoring_report.json",
                manifest_path=output / "evaluation_manifest.json",
                provenance_path=output / "scientific_provenance_envelope.json",
            )
        )

    first = loaded_runs[0]
    specs = tuple(
        ScientificComparisonSpec(
            comparison_id=comparison_id,
            left_condition=left,
            right_condition=right,
            metric=metric,
        )
        for comparison_id, left, right, metric in (
            ("A_vs_B_entity_end_to_end_micro_f1", "A", "B", METRIC_ENTITY),
            ("A_vs_B_relation_end_to_end_micro_f1", "A", "B", METRIC_RELATION),
            ("B_vs_C1_entity_end_to_end_micro_f1", "B", "C1", METRIC_ENTITY),
            ("B_vs_C1_relation_end_to_end_micro_f1", "B", "C1", METRIC_RELATION),
        )
    )
    plan = ScientificComparisonPlan(
        comparison_id="synthetic-comparison-run",
        protocol_id=first.evidence.provenance.protocol_id,
        protocol_version=first.evidence.provenance.protocol_version,
        protocol_document_sha256=first.evidence.provenance.protocol_document_sha256,
        protocol_specification_sha256=first.evidence.provenance.protocol_specification_sha256,
        methodology_identity_sha256=first.evidence.methodology_identity_sha256,
        dataset_id=first.evidence.dataset_id,
        dataset_version=first.evidence.dataset_version,
        dataset_sha256=first.evidence.dataset_sha256,
        freeze_identity_sha256=first.evidence.freeze_identity_sha256,
        selected_sample_set_sha256=first.evidence.selected_sample_set_sha256,
        evaluation_scope_identity=first.evidence.evaluation_scope_identity,
        evaluation_scope_version=first.evidence.evaluation_scope_version,
        metric_identities=first.evidence.metric_identities,
        parent_cluster_mapping_identity="synthetic-parent-map-v1",
        comparison_family_identity="synthetic-primary-family-v1",
        comparisons=specs,
        source_content_aggregate_sha256=first.evidence.source_content_aggregate_sha256,
        bootstrap_resamples=200,
        minimum_usable_replicates=100,
    )
    plan = plan.model_copy(update={"plan_identity_sha256": plan.identity})
    comparison_approval = tmp_path / "comparison-approval.json"
    record = TrustedComparisonApprovalRecord(
        approval_record_id="synthetic-comparison-owner-control",
        approval_scope="scientific_comparison",
        approval_status="APPROVED",
        approved_plan_identity_sha256=plan.plan_identity_sha256,
        methodology_identity_sha256=plan.methodology_identity_sha256,
        comparison_family_identity=plan.comparison_family_identity,
        condition_ids=("A", "B", "C1"),
    )
    comparison_approval.write_text(record.model_dump_json(exclude_none=True), encoding="utf-8")
    approval_anchor = hashlib.sha256(comparison_approval.read_bytes()).hexdigest()
    authorization = authorize_scientific_comparison(
        plan,
        loaded_runs,
        trusted_approval_record_path=comparison_approval,
        trusted_approval_anchor=approval_anchor,
        trusted_plan_identity=plan.plan_identity_sha256,
        source_repo_root=repo_root,
    )
    tampered_report = loaded_runs[1].scoring_path
    original_report = tampered_report.read_bytes()
    tampered_report.write_bytes(original_report + b"\n")
    with pytest.raises(Exception, match="condition manifest artifact verification failed"):
        execute_scientific_comparison(
            plan,
            loaded_runs,
            authorization,
            output_dir=tmp_path / "blocked",
            source_repo_root=repo_root,
        )
    tampered_report.write_bytes(original_report)
    execution = execute_scientific_comparison(
        plan,
        loaded_runs,
        authorization,
        output_dir=tmp_path / "comparison-output",
        source_repo_root=repo_root,
    )
    assert len(execution.report.comparisons) == 4
    assert {item.comparison_id for item in execution.report.comparisons} == set(
        (spec.comparison_id for spec in specs)
    )
    by_id = {item.comparison_id: item for item in execution.report.comparisons}
    assert by_id["A_vs_B_entity_end_to_end_micro_f1"].left_counts == {"tp": 6, "fp": 2, "fn": 0}
    assert by_id["A_vs_B_entity_end_to_end_micro_f1"].right_counts == {"tp": 4, "fp": 0, "fn": 2}
    assert by_id["A_vs_B_entity_end_to_end_micro_f1"].delta_right_minus_left == pytest.approx(
        0.8 - (12 / 14)
    )
    assert by_id["A_vs_B_relation_end_to_end_micro_f1"].left_counts == {"tp": 2, "fp": 2, "fn": 1}
    assert by_id["A_vs_B_relation_end_to_end_micro_f1"].right_counts == {"tp": 2, "fp": 0, "fn": 1}
    assert by_id["B_vs_C1_entity_end_to_end_micro_f1"].delta_right_minus_left == pytest.approx(
        (12 / 14) - 0.8
    )
    assert by_id["B_vs_C1_relation_end_to_end_micro_f1"].delta_right_minus_left == pytest.approx(
        (4 / 6) - 0.8
    )
    assert all(item.bootstrap.metric for item in execution.report.comparisons)
    assert execution.report.scientific_verdict == "R5_05_SCIENTIFIC_ACCEPTANCE_BLOCKED"
    verify_scientific_comparison_artifacts(
        report_path=execution.report_path,
        counts_path=execution.counts_path,
        manifest_path=execution.manifest_path,
        provenance_path=execution.provenance_path,
    )
