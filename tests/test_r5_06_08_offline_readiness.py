"""Synthetic, benchmark-independent R5-06/R5-07/R5-08 verification."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

import medtext2kg.evaluation.experiment_readiness as experiment_readiness_module
from medtext2kg.evaluation.adaptive_validation import (
    AdaptivePrediction,
    AdaptivePredictionStatus,
    AdaptiveRoutingPolicy,
    RepairCounts,
    RepairOutcome,
    RoutingDecision,
    evaluate_prediction,
    route_prediction,
    standard_policy_configurations,
    summarize_repair_effectiveness,
)
from medtext2kg.evaluation.calibration import (
    CalibrationError,
    CalibrationMethod,
    CalibrationPopulation,
    ConfidenceObservation,
    CorrectnessTarget,
    OntologySignalObservation,
    PopulationRole,
    RetrievalSignalObservation,
    ScoreOrientation,
    SignalStatus,
    TokenAlignment,
    TokenDistributionEvidence,
    TokenScoreEvidence,
    apply_calibrator,
    attribute_token_scores,
    calculate_calibration_metrics,
    collect_token_score_evidence,
    evaluate_selective_prediction,
    fit_logistic_calibrator,
    fit_prevalence_calibrator,
    graph_correctness_label_from_scientific_sample,
    ontology_signal_observation,
    sequence_score_observation,
    token_entropy_observation,
    token_min_score_observation,
    token_nll_observation,
    token_quantile_score_observation,
    validate_population_separation,
    verify_calibration_artifact_identity,
)
from medtext2kg.evaluation.experiment_readiness import (
    ExperimentCondition,
    ExperimentMatrix,
    ExperimentPopulation,
    OfflineConditionInput,
    OfflineExperimentConfig,
    build_reproducibility_identity,
    capture_dependency_identity,
    capture_offline_source_snapshot,
    evaluate_frozen_condition,
    export_comparative_artifacts,
    export_offline_artifacts,
    run_comparative_offline_experiment,
    run_offline_experiment,
    select_routing_policy,
    verify_comparative_artifacts,
    verify_frozen_configuration,
    verify_offline_artifacts,
    verify_offline_source_snapshot,
    verify_reproducibility_identity,
)
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from medtext2kg.validation.ontology_validator import OntologyValidator


def _graph(*, duplicate: bool = False) -> GraphIR:
    patient = MedicalEntity(id="p", type="Patient", properties={"patient_id": "p"})
    disease = MedicalEntity(
        id="d",
        type="Disease",
        canonical_name="flu",
        surface_form="flu",
        properties={"name": "flu"},
    )
    entities = [patient, disease, disease] if duplicate else [patient, disease]
    return GraphIR(
        document_id="doc-1",
        entities=entities,
        relations=[
            MedicalRelation(
                id="r",
                source="p",
                relation="HAS_DISEASE",
                target="d",
                properties={"negated": False},
            )
        ],
    )


def _observation(
    sample_id: str,
    score: float,
    label: bool | None,
    *,
    condition_id: str = "A",
    parent_id: str | None = None,
    calibrated_probability: float | None = None,
    calibration_artifact_id: str | None = None,
) -> ConfidenceObservation:
    return ConfidenceObservation(
        sample_id=sample_id,
        parent_id=parent_id,
        prediction_unit_id=f"unit-{sample_id}",
        condition_id=condition_id,
        signal_id="synthetic_score",
        signal_version="v1",
        status=SignalStatus.AVAILABLE,
        raw_score=score,
        correctness_target=CorrectnessTarget.ENTITY,
        correctness_label=label,
        calibrated_probability=calibrated_probability,
        calibration_artifact_id=calibration_artifact_id,
    )


def test_confidence_contracts_reject_missing_and_nonfinite_values():
    with pytest.raises(ValueError):
        ConfidenceObservation(
            sample_id="s1",
            prediction_unit_id="u1",
            condition_id="A",
            signal_id="score",
            signal_version="v1",
            status=SignalStatus.AVAILABLE,
        )
    with pytest.raises(ValueError):
        ConfidenceObservation(
            sample_id="s1",
            prediction_unit_id="u1",
            condition_id="A",
            signal_id="score",
            signal_version="v1",
            status=SignalStatus.AVAILABLE,
            raw_score=math.inf,
        )
    unavailable = ConfidenceObservation(
        sample_id="s1",
        prediction_unit_id="u1",
        condition_id="A",
        signal_id="score",
        signal_version="v1",
        status=SignalStatus.UNAVAILABLE,
        unavailable_reason="runtime_did_not_emit_scores",
    )
    assert unavailable.raw_score is None


def test_token_signals_are_explicitly_uncalibrated_and_alignment_is_conservative():
    evidence = TokenScoreEvidence(
        sample_id="s1",
        prediction_unit_id="graph-s1",
        condition_id="A",
        prompt_token_count=4,
        generated_token_count=3,
        token_log_probabilities=(-0.1, -0.2, -0.3),
    )
    sequence = sequence_score_observation(evidence)
    nll = token_nll_observation(evidence)
    assert sequence.raw_score == pytest.approx(-0.2)
    assert nll.raw_score == pytest.approx(0.2)
    assert nll.score_orientation is ScoreOrientation.LOWER_IS_MORE_CONFIDENT
    unavailable = attribute_token_scores(
        evidence,
        TokenAlignment(
            prediction_unit_id="entity-1",
            token_start=1,
            token_end=3,
            status=SignalStatus.UNAVAILABLE,
            ambiguity_reason="escaped_json_alignment_ambiguous",
        ),
    )
    assert unavailable.status is SignalStatus.UNAVAILABLE
    assert token_min_score_observation(evidence).raw_score == pytest.approx(-0.3)
    assert token_quantile_score_observation(evidence, quantile=0.5).raw_score == pytest.approx(-0.2)
    entropy = token_entropy_observation(
        TokenDistributionEvidence(
            sample_id="s1",
            prediction_unit_id="graph-s1",
            condition_id="A",
            token_entropies=(0.2, 0.4),
        )
    )
    assert entropy.raw_score == pytest.approx(0.3)
    collected = collect_token_score_evidence(
        sample_id="s1",
        prediction_unit_id="graph-s1",
        condition_id="A",
        prompt_token_count=4,
        generated_token_ids=(0, 1),
        generated_score_vectors=((0.0, -1.0), (-1.0, 0.0)),
    )
    assert collected.generated_token_count == 2
    assert collected.token_log_probabilities[0] == pytest.approx(-0.3132617, rel=1e-5)


def test_ontology_and_retrieval_signals_preserve_applicability_without_probability_claims():
    validation = OntologyValidator().validate(_graph(duplicate=True))
    signal = ontology_signal_observation(
        sample_id="s1",
        prediction_unit_id="graph-s1",
        condition_id="A",
        validator_identity="ontology-v1",
        validation=validation,
    )
    assert isinstance(signal, OntologySignalObservation)
    assert signal.graph_valid is False
    assert signal.violation_count > 0
    not_applicable = RetrievalSignalObservation(
        sample_id="s1",
        prediction_unit_id="graph-s1",
        condition_id="A",
        retrieval_config_identity="none",
        index_identity="none",
        status=SignalStatus.NOT_APPLICABLE,
        unavailable_reason="condition_does_not_use_retrieval",
    )
    assert not_applicable.similarity_score is None


def test_calibration_metrics_have_hand_calculated_values():
    rows = [
        _observation("s1", 0.1, False, calibrated_probability=0.1, calibration_artifact_id="a"),
        _observation("s2", 0.4, False, calibrated_probability=0.4, calibration_artifact_id="a"),
        _observation("s3", 0.8, True, calibrated_probability=0.8, calibration_artifact_id="a"),
        _observation("s4", 0.9, True, calibrated_probability=0.9, calibration_artifact_id="a"),
        ConfidenceObservation(
            sample_id="s5",
            prediction_unit_id="unit-s5",
            condition_id="A",
            signal_id="synthetic_score",
            signal_version="v1",
            status=SignalStatus.UNAVAILABLE,
            unavailable_reason="no_token_scores",
        ),
    ]
    metrics = calculate_calibration_metrics(rows, bins=5)
    assert metrics.status == "APPLICABLE"
    assert metrics.eligible_label_count == 4
    assert metrics.signal_coverage == pytest.approx(0.8)
    assert metrics.ece == pytest.approx(0.2)
    assert metrics.brier_score == pytest.approx(0.055)
    assert metrics.observed_correctness_rate == pytest.approx(0.5)
    assert metrics.auroc == pytest.approx(1.0)


def test_calibrators_round_trip_and_reject_unsupported_logistic_population():
    rows = [
        _observation(f"f{i}", value, i % 2 == 0, parent_id=f"p{i}")
        for i, value in enumerate((-2.0, -1.0, 1.0, 2.0))
    ]
    prevalence = fit_prevalence_calibrator(
        rows,
        fitting_population_id="fit",
        signal_id="synthetic_score",
        signal_version="v1",
        condition_id="A",
        correctness_target=CorrectnessTarget.ENTITY,
    )
    assert prevalence.method is CalibrationMethod.PREVALENCE
    assert prevalence.apply(100.0) == pytest.approx(0.5)
    logistic = fit_logistic_calibrator(
        rows,
        fitting_population_id="fit",
        signal_id="synthetic_score",
        signal_version="v1",
        condition_id="A",
        correctness_target=CorrectnessTarget.ENTITY,
    )
    calibrated = apply_calibrator(logistic, [_observation("e1", 2.0, None)])
    assert calibrated[0].calibrated_probability is not None
    assert calibrated[0].calibration_artifact_id == logistic.artifact_id
    assert verify_calibration_artifact_identity(logistic)
    with pytest.raises(CalibrationError, match="identity mismatch"):
        logistic.model_copy(update={"artifact_id": "f" * 64})
        verify_calibration_artifact_identity(logistic.model_copy(update={"artifact_id": "f" * 64}))
    with pytest.raises(CalibrationError):
        fit_logistic_calibrator(
            [_observation("x", 1.0, True), _observation("y", 1.0, True)],
            fitting_population_id="fit",
            signal_id="synthetic_score",
            signal_version="v1",
            condition_id="A",
            correctness_target=CorrectnessTarget.ENTITY,
        )
    with pytest.raises(CalibrationError, match="did not converge"):
        fit_logistic_calibrator(
            rows,
            fitting_population_id="fit",
            signal_id="synthetic_score",
            signal_version="v1",
            condition_id="A",
            correctness_target=CorrectnessTarget.ENTITY,
            max_iterations=1,
        )


def test_graph_correctness_target_uses_gold_applicability_and_failure_semantics():
    counts = SimpleNamespace(tp=1, fp=0, fn=0)
    sample = SimpleNamespace(
        sample_id="s1",
        gold_applicable=True,
        outcome="valid",
        entity_end_to_end_counts=counts,
        relation_end_to_end_counts=counts,
    )
    label = graph_correctness_label_from_scientific_sample(sample, gold_scope_id="scope")
    assert label.applicable is True and label.label is True
    unavailable = graph_correctness_label_from_scientific_sample(
        SimpleNamespace(
            sample_id="s2",
            gold_applicable=False,
            outcome="valid",
            entity_end_to_end_counts=counts,
            relation_end_to_end_counts=counts,
        ),
        gold_scope_id="scope",
    )
    assert unavailable.applicable is False and unavailable.label is None


def test_selective_evaluation_uses_deterministic_tie_ordering():
    rows = [
        _observation("b", 0.0, False, calibrated_probability=0.5, calibration_artifact_id="a"),
        _observation("a", 0.0, True, calibrated_probability=0.5, calibration_artifact_id="a"),
        _observation("c", 0.0, True, calibrated_probability=0.9, calibration_artifact_id="a"),
    ]
    selective = evaluate_selective_prediction(rows)
    assert selective.status == "APPLICABLE"
    assert selective.tie_policy == "grouped_exact_probability_desc"
    assert selective.points[0].threshold == pytest.approx(0.9)
    assert selective.aurc is not None


def test_selective_ties_are_grouped_and_identifier_invariant():
    rows = [
        _observation("x", 0.0, True, calibrated_probability=0.5, calibration_artifact_id="a"),
        _observation("y", 0.0, False, calibrated_probability=0.5, calibration_artifact_id="a"),
    ]
    renamed = [row.model_copy(update={"sample_id": f"renamed-{row.sample_id}"}) for row in rows]
    first = evaluate_selective_prediction(rows)
    second = evaluate_selective_prediction(list(reversed(renamed)))
    assert len(first.points) == 1
    assert first.points[0].coverage == pytest.approx(1.0)
    assert first.points[0].selective_error_rate == pytest.approx(0.5)
    assert first.aurc == pytest.approx(0.25)
    assert second.points == first.points
    assert second.aurc == first.aurc


def test_selective_aurc_uses_independent_grouped_trapezoid_fixtures():
    correctly_ordered = evaluate_selective_prediction(
        [
            _observation(
                "high", 0.0, True, calibrated_probability=0.9, calibration_artifact_id="a"
            ),
            _observation(
                "low", 0.0, False, calibrated_probability=0.5, calibration_artifact_id="a"
            ),
        ]
    )
    incorrectly_ordered = evaluate_selective_prediction(
        [
            _observation(
                "high", 0.0, False, calibrated_probability=0.9, calibration_artifact_id="a"
            ),
            _observation("low", 0.0, True, calibrated_probability=0.5, calibration_artifact_id="a"),
        ]
    )
    assert correctly_ordered.aurc == pytest.approx(0.125)
    assert incorrectly_ordered.aurc == pytest.approx(0.625)
    all_correct = evaluate_selective_prediction(
        [
            _observation("a", 0.0, True, calibrated_probability=0.8, calibration_artifact_id="a"),
            _observation("b", 0.0, True, calibrated_probability=0.2, calibration_artifact_id="a"),
        ]
    )
    all_incorrect = evaluate_selective_prediction(
        [
            _observation("a", 0.0, False, calibrated_probability=0.8, calibration_artifact_id="a"),
            _observation("b", 0.0, False, calibrated_probability=0.2, calibration_artifact_id="a"),
        ]
    )
    assert all_correct.aurc == pytest.approx(0.0)
    assert all_incorrect.aurc == pytest.approx(0.75)


def test_population_separation_rejects_sample_parent_overlap_and_unknown_lineage():
    report = validate_population_separation(
        [
            CalibrationPopulation(
                population_id="fit",
                role=PopulationRole.CALIBRATION_FIT,
                sample_ids=("s1",),
                parent_ids=("p1",),
                dataset_id="d",
                dataset_version="1",
            ),
            CalibrationPopulation(
                population_id="eval",
                role=PopulationRole.INDEPENDENT_EVALUATION,
                sample_ids=("s1", "s2"),
                parent_ids=("p1", "p2"),
                dataset_id="d",
                dataset_version="1",
                lineage_status="UNKNOWN",
            ),
        ]
    )
    assert report.status == "BLOCKED"
    assert report.sample_overlaps and report.parent_overlaps
    assert report.unknown_lineage_pairs


def test_adaptive_routing_never_accepts_invalid_or_unverified_graphs():
    validator = OntologyValidator()
    valid_graph = _graph()
    valid = AdaptivePrediction(
        prediction_id="p-valid",
        sample_id="s-valid",
        condition_id="A",
        status=AdaptivePredictionStatus.VALID,
        graph=valid_graph,
        validation=validator.validate(valid_graph),
        calibrated_probability=0.99,
        calibration_artifact_id="cal",
        evidence_available=True,
    )
    policy = AdaptiveRoutingPolicy(
        policy_id="synthetic-policy",
        accept_threshold=0.8,
        check_threshold=0.4,
    )
    assert route_prediction(valid, policy).decision is RoutingDecision.ACCEPT
    no_evidence = valid.model_copy(update={"evidence_available": False})
    assert route_prediction(no_evidence, policy).decision is RoutingDecision.CHECK
    invalid_graph = _graph(duplicate=True)
    invalid = AdaptivePrediction(
        prediction_id="p-invalid",
        sample_id="s-invalid",
        condition_id="A",
        status=AdaptivePredictionStatus.ONTOLOGY_INVALID,
        graph=invalid_graph,
        validation=validator.validate(invalid_graph),
        calibrated_probability=0.99,
        calibration_artifact_id="cal",
        evidence_available=True,
    )
    routed = evaluate_prediction(invalid, policy, validator=validator)
    assert routed.final_decision is RoutingDecision.REPAIR
    assert routed.repair and routed.repair.outcome is RepairOutcome.REPAIRED
    assert routed.repair.original_graph == invalid.graph
    assert len(invalid.graph.entities) == 3
    generation_failure = AdaptivePrediction(
        prediction_id="p-fail",
        sample_id="s-fail",
        condition_id="A",
        status=AdaptivePredictionStatus.GENERATION_ERROR,
    )
    assert route_prediction(generation_failure, policy).decision is RoutingDecision.ABSTAIN


def test_adaptive_policy_rejects_confidence_bypass_and_gold_is_not_routing_input():
    with pytest.raises(ValueError):
        AdaptiveRoutingPolicy(
            policy_id="unsafe",
            accept_threshold=0.8,
            check_threshold=0.2,
            missing_confidence_decision=RoutingDecision.ACCEPT,
        )
    policy = AdaptiveRoutingPolicy(policy_id="safe", accept_threshold=0.8, check_threshold=0.2)
    valid_graph = _graph()
    prediction = AdaptivePrediction(
        prediction_id="p",
        sample_id="s",
        condition_id="A",
        status=AdaptivePredictionStatus.VALID,
        graph=valid_graph,
        validation=OntologyValidator().validate(valid_graph),
        calibrated_probability=0.9,
        calibration_artifact_id="cal",
        evidence_available=True,
    )
    outcome = route_prediction(prediction, policy)
    assert outcome.gold_used_for_routing is False


def test_standard_policy_configurations_are_predeclared_and_distinct():
    policies = standard_policy_configurations()
    assert [policy.policy_id for policy in policies] == [
        "mandatory_validation_v1",
        "fixed_validation_repair_v1",
        "confidence_aware_adaptive_v1",
        "abstention_enabled_v1",
    ]
    assert policies[-1].missing_confidence_decision is RoutingDecision.ABSTAIN


def test_threshold_selection_records_distinct_candidates_and_objective():
    validator = OntologyValidator()
    graph = _graph()
    predictions = (
        AdaptivePrediction(
            prediction_id="high",
            sample_id="high",
            condition_id="A",
            status=AdaptivePredictionStatus.VALID,
            graph=graph,
            validation=validator.validate(graph),
            calibrated_probability=0.8,
            calibration_artifact_id="cal",
            evidence_available=True,
        ),
        AdaptivePrediction(
            prediction_id="low",
            sample_id="low",
            condition_id="A",
            status=AdaptivePredictionStatus.VALID,
            graph=graph,
            validation=validator.validate(graph),
            calibrated_probability=0.4,
            calibration_artifact_id="cal",
            evidence_available=True,
        ),
    )
    selection = select_routing_policy(
        predictions=predictions,
        correctness_by_prediction_id={"high": True, "low": False},
        selection_population_id="adaptive-selection",
        candidate_policies=(
            AdaptiveRoutingPolicy(
                policy_id="strict",
                accept_threshold=0.95,
                check_threshold=0.85,
                repair_enabled=False,
            ),
            AdaptiveRoutingPolicy(
                policy_id="lenient",
                accept_threshold=0.75,
                check_threshold=0.25,
                repair_enabled=False,
            ),
        ),
        minimum_coverage=0.5,
    )
    assert selection.selected_policy_id == "lenient"
    assert selection.selected_accept_threshold == pytest.approx(0.75)
    assert selection.selected_check_threshold == pytest.approx(0.25)
    assert selection.candidate_results[0].coverage == pytest.approx(0.0)
    assert selection.candidate_results[0].selection_status == "NO_SERVED_ROWS"
    assert selection.candidate_results[1].coverage == pytest.approx(1.0)
    assert selection.candidate_results[1].selective_risk == pytest.approx(0.5)


def test_repair_effectiveness_reports_transitions_and_count_metrics():
    summary = summarize_repair_effectiveness(
        before_entity_counts=RepairCounts(tp=1, fp=2, fn=1),
        after_entity_counts=RepairCounts(tp=2, fp=0, fn=0),
        before_relation_counts=RepairCounts(tp=0, fp=1, fn=2),
        after_relation_counts=RepairCounts(tp=1, fp=0, fn=1),
        correctness_transitions=((False, True), (True, True), (True, False), (None, None)),
        abstained_count=1,
    )
    assert summary.incorrect_to_correct == 1
    assert summary.correct_to_correct == 1
    assert summary.correct_to_incorrect == 1
    assert summary.not_evaluable_count == 1
    assert summary.after_entity_counts.f1 == pytest.approx(1.0)


def test_offline_experiment_fit_apply_evaluate_and_artifact_round_trip(tmp_path):
    fitting = [
        _observation("f1", -2.0, False, parent_id="pf1"),
        _observation("f2", -1.0, False, parent_id="pf2"),
        _observation("f3", 1.0, True, parent_id="pf3"),
        _observation("f4", 2.0, True, parent_id="pf4"),
    ]
    evaluation = [
        _observation("e1", -1.5, False, parent_id="pe1"),
        _observation("e2", 1.5, True, parent_id="pe2"),
    ]
    populations = (
        ExperimentPopulation(
            population_id="fit",
            role="calibration_fit",
            sample_ids=("f1", "f2", "f3", "f4"),
            parent_ids=("pf1", "pf2", "pf3", "pf4"),
            dataset_id="synthetic",
            dataset_version="1",
        ),
        ExperimentPopulation(
            population_id="eval",
            role="evaluation",
            sample_ids=("e1", "e2"),
            parent_ids=("pe1", "pe2"),
            dataset_id="synthetic",
            dataset_version="1",
        ),
    )
    config = OfflineExperimentConfig(
        experiment_id="r5-offline-synthetic",
        methodology_id="method-v1",
        protocol_id="protocol-v1",
        matrix=ExperimentMatrix(
            conditions=(
                ExperimentCondition(condition_id="A", description="Direct SFT", model_identity="A"),
                ExperimentCondition(condition_id="B", description="Text KD", model_identity="B"),
                ExperimentCondition(
                    condition_id="C1", description="Ontology KD", model_identity="C"
                ),
            )
        ),
        populations=populations,
        calibration_method=CalibrationMethod.LOGISTIC,
        adaptive_policy=AdaptiveRoutingPolicy(
            policy_id="policy-v1",
            accept_threshold=0.75,
            check_threshold=0.4,
        ),
        source_snapshot_id="synthetic-source-v1",
        source_snapshot_sha256="a" * 64,
    )
    validator = OntologyValidator()
    graph = _graph()
    bad_graph = _graph(duplicate=True)
    predictions = [
        AdaptivePrediction(
            prediction_id="pred-e1",
            sample_id="e1",
            condition_id="A",
            status=AdaptivePredictionStatus.VALID,
            graph=graph,
            validation=validator.validate(graph),
            calibrated_probability=0.0,
            calibration_artifact_id="placeholder",
            evidence_available=True,
        ),
        AdaptivePrediction(
            prediction_id="pred-e2",
            sample_id="e2",
            condition_id="A",
            status=AdaptivePredictionStatus.ONTOLOGY_INVALID,
            graph=bad_graph,
            validation=validator.validate(bad_graph),
            calibrated_probability=0.0,
            calibration_artifact_id="placeholder",
            evidence_available=True,
        ),
    ]
    result = run_offline_experiment(
        config,
        fitting_observations=fitting,
        evaluation_observations=evaluation,
        predictions=predictions,
        correctness_by_prediction_id={"pred-e1": True, "pred-e2": False},
    )
    assert result.status == "COMPLETED"
    assert result.calibration_metrics.eligible_label_count == 2
    assert result.adaptive_summary.repaired_count == 1
    # The same approved synthetic population is executed independently for
    # the predeclared A/B/C1 conditions; no condition is compared by caller
    # supplied aggregate values.
    for condition_id in ("B", "C1"):
        condition_fitting = [
            row.model_copy(update={"condition_id": condition_id}) for row in fitting
        ]
        condition_evaluation = [
            row.model_copy(update={"condition_id": condition_id}) for row in evaluation
        ]
        condition_predictions = [
            row.model_copy(
                update={
                    "condition_id": condition_id,
                    "prediction_id": f"{condition_id}-{row.prediction_id}",
                }
            )
            for row in predictions
        ]
        condition_result = run_offline_experiment(
            config,
            fitting_observations=condition_fitting,
            evaluation_observations=condition_evaluation,
            predictions=condition_predictions,
            correctness_by_prediction_id={
                f"{condition_id}-pred-e1": True,
                f"{condition_id}-pred-e2": False,
            },
        )
        assert condition_result.status == "COMPLETED"
        assert condition_result.adaptive_summary.total_predictions == 2
    manifest = export_offline_artifacts(tmp_path, config=config, result=result)
    assert verify_offline_artifacts(tmp_path).model_dump() == manifest.model_dump()
    (tmp_path / "offline_experiment_result.json").write_text("tampered", encoding="utf-8")
    with pytest.raises(Exception, match="checksum mismatch"):
        verify_offline_artifacts(tmp_path)


def test_offline_source_snapshot_is_explicit_and_mutation_sensitive(tmp_path):
    source = tmp_path / "src.py"
    source.write_text("one", encoding="utf-8")
    snapshot = capture_offline_source_snapshot(
        tmp_path,
        source_scope=("src.py",),
    )
    assert len(snapshot.files) == 1
    assert verify_offline_source_snapshot(snapshot, tmp_path)
    source.write_text("two", encoding="utf-8")
    assert not verify_offline_source_snapshot(snapshot, tmp_path)


def test_dependency_bound_reproducibility_identity_detects_overlay_and_lock_mutation(tmp_path):
    (tmp_path / "src.py").write_text("offline", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (tmp_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    source = capture_offline_source_snapshot(tmp_path, source_scope=("src.py",))
    dependencies = capture_dependency_identity(tmp_path)
    identity = build_reproducibility_identity(
        base_commit_sha="1" * 40,
        source_snapshot=source,
        dependencies=dependencies,
        protocol_identity="protocol-draft-v1",
    )
    assert verify_reproducibility_identity(identity, tmp_path, source_snapshot=source)
    (tmp_path / "src.py").write_text("mutated dependency implementation", encoding="utf-8")
    with pytest.raises(Exception, match="offline source identity mismatch"):
        verify_reproducibility_identity(identity, tmp_path, source_snapshot=source)
    (tmp_path / "src.py").write_text("offline", encoding="utf-8")
    (tmp_path / "uv.lock").write_text("version = 2\n", encoding="utf-8")
    with pytest.raises(Exception, match="dependency identity mismatch"):
        verify_reproducibility_identity(identity, tmp_path, source_snapshot=source)


def test_integrated_comparative_fit_select_freeze_evaluate_abc1(tmp_path, monkeypatch):
    populations = (
        ExperimentPopulation(
            population_id="fit",
            role="calibration_fit",
            sample_ids=("f1", "f2"),
            parent_ids=("pf1", "pf2"),
            dataset_id="gold",
            dataset_version="1",
        ),
        ExperimentPopulation(
            population_id="method",
            role="method_selection",
            sample_ids=("m1", "m2"),
            parent_ids=("pm1", "pm2"),
            dataset_id="gold",
            dataset_version="1",
        ),
        ExperimentPopulation(
            population_id="threshold",
            role="adaptive_selection",
            sample_ids=("t1", "t2"),
            parent_ids=("pt1", "pt2"),
            dataset_id="gold",
            dataset_version="1",
        ),
        ExperimentPopulation(
            population_id="eval",
            role="evaluation",
            sample_ids=("e1", "e2"),
            parent_ids=("pe1", "pe2"),
            dataset_id="gold",
            dataset_version="1",
        ),
    )
    config = OfflineExperimentConfig(
        experiment_id="abc1-comparative",
        methodology_id="method-v1",
        protocol_id="protocol-v1",
        matrix=ExperimentMatrix(
            conditions=(
                ExperimentCondition(condition_id="A", description="SFT", model_identity="A"),
                ExperimentCondition(condition_id="B", description="KD", model_identity="B"),
                ExperimentCondition(
                    condition_id="C1", description="Ontology KD", model_identity="C"
                ),
            )
        ),
        populations=populations,
        calibration_method=CalibrationMethod.LOGISTIC,
        adaptive_policy=AdaptiveRoutingPolicy(
            policy_id="selection-placeholder", accept_threshold=0.8, check_threshold=0.4
        ),
        source_snapshot_id="offline-source-v1",
        source_snapshot_sha256="a" * 64,
    )
    validator = OntologyValidator()
    valid_graph = _graph()
    invalid_graph = _graph(duplicate=True)

    def prediction(condition_id, sample_id, *, invalid=False, prediction_id=None):
        graph = invalid_graph if invalid else valid_graph
        status = (
            AdaptivePredictionStatus.ONTOLOGY_INVALID if invalid else AdaptivePredictionStatus.VALID
        )
        return AdaptivePrediction(
            prediction_id=prediction_id or f"{condition_id}-{sample_id}",
            sample_id=sample_id,
            condition_id=condition_id,
            status=status,
            graph=graph,
            validation=validator.validate(graph),
            evidence_available=True,
        )

    def condition(condition_id, model_identity, *, invalid_final=False, missing_final=False):
        fit = tuple(
            _observation(f"f{i}", score, label, condition_id=condition_id, parent_id=f"pf{i}")
            for i, (score, label) in enumerate(((-2.0, False), (2.0, True)), start=1)
        )
        method = tuple(
            _observation(f"m{i}", score, label, condition_id=condition_id, parent_id=f"pm{i}")
            for i, (score, label) in enumerate(((-1.5, False), (1.5, True)), start=1)
        )
        threshold = tuple(
            _observation(f"t{i}", score, label, condition_id=condition_id, parent_id=f"pt{i}")
            for i, (score, label) in enumerate(((-1.0, False), (1.0, True)), start=1)
        )
        final = (
            _observation("e1", -1.0, False, condition_id=condition_id, parent_id="pe1"),
            ConfidenceObservation(
                sample_id="e2",
                parent_id="pe2",
                prediction_unit_id="unit-e2",
                condition_id=condition_id,
                signal_id="synthetic_score",
                signal_version="v1",
                status=SignalStatus.UNAVAILABLE,
                unavailable_reason="synthetic_missing_token_scores",
                correctness_target=CorrectnessTarget.ENTITY,
            )
            if missing_final
            else _observation("e2", 1.0, True, condition_id=condition_id, parent_id="pe2"),
        )
        final_predictions = (
            prediction(condition_id, "e1"),
            prediction(condition_id, "e2", invalid=invalid_final),
        )
        return OfflineConditionInput(
            condition_id=condition_id,
            model_identity=model_identity,
            fitting_observations=fit,
            method_selection_observations=method,
            threshold_selection_observations=threshold,
            final_evaluation_observations=final,
            method_selection_predictions=(
                prediction(condition_id, "m1"),
                prediction(condition_id, "m2"),
            ),
            threshold_selection_predictions=(
                prediction(condition_id, "t1"),
                prediction(condition_id, "t2"),
            ),
            final_predictions=final_predictions,
            correctness_by_prediction_id={
                f"{condition_id}-t1": False,
                f"{condition_id}-t2": True,
                f"{condition_id}-e1": True,
                f"{condition_id}-e2": False,
            },
            original_entity_counts={
                "e1": RepairCounts(tp=1, fp=0, fn=0),
                "e2": RepairCounts(tp=0, fp=1, fn=1),
            },
            original_relation_counts={
                "e1": RepairCounts(tp=1, fp=0, fn=0),
                "e2": RepairCounts(tp=0, fp=1, fn=1),
            },
            repaired_entity_counts={
                "e1": RepairCounts(tp=1, fp=0, fn=0),
                "e2": RepairCounts(tp=1, fp=0, fn=0),
            },
            repaired_relation_counts={
                "e1": RepairCounts(tp=1, fp=0, fn=0),
                "e2": RepairCounts(tp=1, fp=0, fn=0),
            },
        )

    result = run_comparative_offline_experiment(
        config,
        conditions=(
            condition("A", "A"),
            condition("B", "B"),
            condition("C1", "C", invalid_final=True, missing_final=True),
        ),
        common_gold_identity="gold-bytes-v1",
        common_population_identity="eval-samples-v1",
        resamples=1000,
    )
    assert result.status == "COMPLETED"
    assert set(result.condition_ids) == {"A", "B", "C1"}
    assert all(selection.selected_method for selection in result.method_selections.values())
    assert all(selection.selected_policy_id for selection in result.threshold_selections.values())
    assert all(verify_frozen_configuration(item) for item in result.frozen_configurations.values())
    for selection in result.threshold_selections.values():
        assert len(selection.candidate_results) == 4
        assert selection.selected_accept_threshold is not None
        assert selection.selected_check_threshold is not None
        assert any(candidate.feasible for candidate in selection.candidate_results)
    for frozen in result.frozen_configurations.values():
        assert frozen.selected_accept_threshold == frozen.selected_policy.accept_threshold
        assert frozen.selected_check_threshold == frozen.selected_policy.check_threshold
    assert result.policy_reports["C1"]
    assert result.policy_reports["C1"][0].calibration_metrics.excluded_count >= 1
    assert all(len(reports) == 4 for reports in result.policy_reports.values())
    repaired_report = next(
        report
        for report in result.policy_reports["C1"]
        if report.policy_id == "fixed_validation_repair_v1"
    )
    assert repaired_report.original_metrics.entity_f1 == pytest.approx(0.5)
    assert repaired_report.final_metrics.entity_f1 == pytest.approx(1.0)
    assert repaired_report.original_metrics.relation_f1 == pytest.approx(0.5)
    assert repaired_report.final_metrics.relation_f1 == pytest.approx(1.0)
    assert repaired_report.candidate_metrics.entity_f1 == pytest.approx(1.0)
    assert repaired_report.accepted_only_metrics.entity_f1 == pytest.approx(1.0)
    assert repaired_report.served_output_metrics.entity_counts == RepairCounts(tp=1, fp=0, fn=1)
    assert repaired_report.served_output_metrics.entity_f1 == pytest.approx(2 / 3)
    assert repaired_report.served_output_metrics.relation_counts == RepairCounts(tp=1, fp=0, fn=1)
    assert repaired_report.served_output_metrics.relation_f1 == pytest.approx(2 / 3)
    assert repaired_report.repair_effectiveness is not None
    assert repaired_report.repair_effectiveness.incorrect_to_correct >= 1
    assert {row.sample_id for row in repaired_report.sample_evidence} == {"e1", "e2"}
    mandatory_report = next(
        report
        for report in result.policy_reports["C1"]
        if report.policy_id == "mandatory_validation_v1"
    )
    assert mandatory_report.adaptive_summary.coverage == pytest.approx(0.0)
    assert mandatory_report.served_output_metrics.entity_counts == RepairCounts(tp=0, fp=0, fn=2)
    assert mandatory_report.served_output_metrics.entity_f1 == pytest.approx(0.0)
    assert mandatory_report.accepted_only_metrics.entity_f1 is None

    def zero_support_condition(condition_id, model_identity):
        original = condition(condition_id, model_identity)
        return original.model_copy(
            update={
                "final_evaluation_observations": tuple(
                    observation.model_copy(
                        update={"raw_score": (1.0 if observation.sample_id == "e1" else -1.0)}
                    )
                    for observation in original.final_evaluation_observations
                ),
                "original_entity_counts": {
                    **original.original_entity_counts,
                    "e2": RepairCounts(tp=0, fp=0, fn=0),
                },
                "original_relation_counts": {
                    **original.original_relation_counts,
                    "e2": RepairCounts(tp=0, fp=0, fn=0),
                },
                "repaired_entity_counts": {
                    **original.repaired_entity_counts,
                    "e2": RepairCounts(tp=0, fp=0, fn=0),
                },
                "repaired_relation_counts": {
                    **original.repaired_relation_counts,
                    "e2": RepairCounts(tp=0, fp=0, fn=0),
                },
            }
        )

    zero_support_result = run_comparative_offline_experiment(
        config,
        conditions=(
            zero_support_condition("A", "A"),
            zero_support_condition("B", "B"),
            zero_support_condition("C1", "C"),
        ),
        common_gold_identity="gold-bytes-v1",
        common_population_identity="eval-samples-v1",
        resamples=100,
    )
    zero_support_report = next(
        report
        for report in zero_support_result.policy_reports["C1"]
        if report.policy_id == "mandatory_validation_v1"
    )
    assert zero_support_report.adaptive_summary.coverage == pytest.approx(0.5)
    assert zero_support_report.served_output_metrics.entity_counts == RepairCounts(tp=1, fp=0, fn=0)
    assert zero_support_report.served_output_metrics.entity_f1 == pytest.approx(1.0)
    assert result.entity_comparisons["A_vs_B"] is not None
    frozen_reports = evaluate_frozen_condition(
        config,
        condition=condition("A", "A"),
        frozen_configuration=result.frozen_configurations["A"],
        candidate_policies=standard_policy_configurations(),
    )
    assert len(frozen_reports) == 4
    with monkeypatch.context() as patcher:
        patcher.setattr(
            experiment_readiness_module,
            "select_calibration_method",
            lambda *args, **kwargs: pytest.fail("final evaluation refit calibrator"),
        )
        patcher.setattr(
            experiment_readiness_module,
            "select_routing_policy",
            lambda *args, **kwargs: pytest.fail("final evaluation reselected threshold"),
        )
        assert (
            len(
                evaluate_frozen_condition(
                    config,
                    condition=condition("A", "A"),
                    frozen_configuration=result.frozen_configurations["A"],
                    candidate_policies=standard_policy_configurations(),
                )
            )
            == 4
        )

    # Final-evaluation labels are consumed only after the development choices
    # have been frozen.  Changing them must not alter the selected calibrator,
    # routing policy, or frozen configuration identity.
    tampered_final_conditions = []
    for original in (
        condition("A", "A"),
        condition("B", "B"),
        condition("C1", "C", invalid_final=True, missing_final=True),
    ):
        final_observations = tuple(
            observation.model_copy(
                update={
                    "correctness_label": (
                        None
                        if observation.correctness_label is None
                        else not observation.correctness_label
                    )
                }
            )
            for observation in original.final_evaluation_observations
        )
        final_prediction_ids = {
            prediction.prediction_id for prediction in original.final_predictions
        }
        correctness = {
            prediction_id: (not value if prediction_id in final_prediction_ids else value)
            for prediction_id, value in original.correctness_by_prediction_id.items()
        }
        tampered_final_conditions.append(
            original.model_copy(
                update={
                    "final_evaluation_observations": final_observations,
                    "correctness_by_prediction_id": correctness,
                }
            )
        )
    tampered_final_result = run_comparative_offline_experiment(
        config,
        conditions=tuple(tampered_final_conditions),
        common_gold_identity="gold-bytes-v1",
        common_population_identity="eval-samples-v1",
        resamples=1000,
    )
    assert {
        key: value.selected_method for key, value in tampered_final_result.method_selections.items()
    } == {key: value.selected_method for key, value in result.method_selections.items()}
    assert {
        key: value.selected_policy_id
        for key, value in tampered_final_result.threshold_selections.items()
    } == {key: value.selected_policy_id for key, value in result.threshold_selections.items()}
    assert {
        key: value.configuration_id
        for key, value in tampered_final_result.frozen_configurations.items()
    } == {key: value.configuration_id for key, value in result.frozen_configurations.items()}
    with pytest.raises(Exception, match="exactly A, B, and C1"):
        run_comparative_offline_experiment(
            config,
            conditions=(condition("A", "A"), condition("B", "B")),
            common_gold_identity="gold-bytes-v1",
            common_population_identity="eval-samples-v1",
        )
    tampered = result.frozen_configurations["A"].model_copy(
        update={
            "selected_policy": AdaptiveRoutingPolicy(
                policy_id="tampered", accept_threshold=0.99, check_threshold=0.5
            )
        }
    )
    with pytest.raises(Exception, match="identity mismatch"):
        verify_frozen_configuration(tampered)
    manifest = export_comparative_artifacts(tmp_path, result)
    assert verify_comparative_artifacts(tmp_path).model_dump() == manifest.model_dump()
    (tmp_path / "offline_comparative_result.json").write_text("tampered", encoding="utf-8")
    with pytest.raises(Exception, match="checksum mismatch"):
        verify_comparative_artifacts(tmp_path)
