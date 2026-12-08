"""R5-08 offline experiment configuration, orchestration, and artifact checks."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from medtext2kg.evaluation.adaptive_validation import (
    AdaptiveEvaluationSummary,
    AdaptivePrediction,
    AdaptiveRoutingPolicy,
    AdaptiveValidationResult,
    RepairCounts,
    RepairEffectivenessSummary,
    RoutingDecision,
    evaluate_adaptive_outcomes,
    evaluate_prediction,
    standard_policy_configurations,
    summarize_repair_effectiveness,
)
from medtext2kg.evaluation.calibration import (
    CalibrationArtifact,
    CalibrationError,
    CalibrationMethod,
    CalibrationMetrics,
    CalibrationPopulation,
    ConfidenceObservation,
    PopulationSeparationReport,
    SelectiveEvaluation,
    apply_calibrator,
    calculate_calibration_metrics,
    evaluate_selective_prediction,
    fit_logistic_calibrator,
    fit_prevalence_calibrator,
    validate_population_separation,
)
from medtext2kg.evaluation.paired_statistics import (
    PairedMicroF1BootstrapResult,
    PairedMicroF1Count,
    paired_micro_f1_cluster_bootstrap,
)

EXPERIMENT_READINESS_VERSION = "r5_08_offline_experiment_readiness_v1"

R5_06_SOURCE_SCOPE_V1: tuple[str, ...] = (
    "src/medtext2kg/evaluation/__init__.py",
    "src/medtext2kg/evaluation/calibration.py",
    "tests/test_r5_06_08_offline_readiness.py",
)
R5_07_SOURCE_SCOPE_V1: tuple[str, ...] = (
    "src/medtext2kg/evaluation/__init__.py",
    "src/medtext2kg/evaluation/adaptive_validation.py",
    "tests/test_r5_06_08_offline_readiness.py",
)
R5_08_SOURCE_SCOPE_V1: tuple[str, ...] = (
    "src/medtext2kg/evaluation/__init__.py",
    "src/medtext2kg/evaluation/experiment_readiness.py",
    "tests/test_r5_06_08_offline_readiness.py",
)
R5_OFFLINE_SOURCE_SCOPE_V1: tuple[str, ...] = tuple(
    sorted(set(R5_06_SOURCE_SCOPE_V1) | set(R5_07_SOURCE_SCOPE_V1) | set(R5_08_SOURCE_SCOPE_V1))
)


class ExperimentReadinessError(ValueError):
    """Raised when an offline experiment cannot be represented safely."""


class OfflineSourceFileIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class OfflineSourceSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot_id: Literal["r5_06_08_offline_source_snapshot_v1"] = (
        "r5_06_08_offline_source_snapshot_v1"
    )
    files: tuple[OfflineSourceFileIdentity, ...]
    aggregate_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class DependencyFileIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class OfflineReproducibilityIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    identity_version: Literal["r5_08_offline_reproducibility_identity_v1"] = (
        "r5_08_offline_reproducibility_identity_v1"
    )
    base_commit_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    source_snapshot_id: str = Field(min_length=1)
    source_snapshot_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dependencies: tuple[DependencyFileIdentity, ...]
    dependency_aggregate_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    protocol_identity: str = Field(min_length=1)
    identity_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def capture_offline_source_snapshot(
    repo_root: str | Path,
    *,
    source_scope: Sequence[str] = R5_OFFLINE_SOURCE_SCOPE_V1,
) -> OfflineSourceSnapshot:
    """Capture only explicit new offline source files; reject unsafe paths/symlinks."""

    root = Path(repo_root).resolve()
    files: list[OfflineSourceFileIdentity] = []
    for relative in sorted(set(source_scope)):
        candidate_relative = Path(relative)
        if candidate_relative.is_absolute() or ".." in candidate_relative.parts:
            raise ExperimentReadinessError("offline source scope contains an unsafe path")
        candidate = root / candidate_relative
        if candidate.is_symlink() or not candidate.is_file():
            raise ExperimentReadinessError(
                "offline source scope contains a missing or symlinked file"
            )
        files.append(
            OfflineSourceFileIdentity(
                path=candidate_relative.as_posix(),
                sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
            )
        )
    aggregate = canonical_identity({"files": [item.model_dump(mode="json") for item in files]})
    return OfflineSourceSnapshot(files=tuple(files), aggregate_sha256=aggregate)


def verify_offline_source_snapshot(
    snapshot: OfflineSourceSnapshot,
    repo_root: str | Path,
) -> bool:
    return (
        capture_offline_source_snapshot(
            repo_root, source_scope=[item.path for item in snapshot.files]
        )
        == snapshot
    )


def capture_dependency_identity(
    repo_root: str | Path,
    *,
    dependency_paths: Sequence[str] = ("pyproject.toml", "uv.lock"),
) -> tuple[DependencyFileIdentity, ...]:
    """Capture only tracked dependency descriptors; lockfile bytes remain immutable."""

    root = Path(repo_root).resolve()
    identities: list[DependencyFileIdentity] = []
    for relative in sorted(set(dependency_paths)):
        candidate_relative = Path(relative)
        if candidate_relative.is_absolute() or ".." in candidate_relative.parts:
            raise ExperimentReadinessError("dependency scope contains an unsafe path")
        candidate = root / candidate_relative
        if candidate.is_symlink() or not candidate.is_file():
            raise ExperimentReadinessError("dependency scope contains a missing or symlinked file")
        identities.append(
            DependencyFileIdentity(
                path=candidate_relative.as_posix(),
                sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
            )
        )
    return tuple(identities)


def build_reproducibility_identity(
    *,
    base_commit_sha: str,
    source_snapshot: OfflineSourceSnapshot,
    dependencies: Sequence[DependencyFileIdentity],
    protocol_identity: str,
) -> OfflineReproducibilityIdentity:
    if not dependencies:
        raise ExperimentReadinessError("at least one dependency identity is required")
    dependency_payload = [item.model_dump(mode="json") for item in dependencies]
    dependency_aggregate = canonical_identity(dependency_payload)
    payload = {
        "identity_version": "r5_08_offline_reproducibility_identity_v1",
        "base_commit_sha": base_commit_sha,
        "source_snapshot_id": source_snapshot.snapshot_id,
        "source_snapshot_sha256": source_snapshot.aggregate_sha256,
        "dependencies": dependency_payload,
        "dependency_aggregate_sha256": dependency_aggregate,
        "protocol_identity": protocol_identity,
    }
    return OfflineReproducibilityIdentity(
        **payload,
        identity_sha256=canonical_identity(payload),
    )


def verify_reproducibility_identity(
    identity: OfflineReproducibilityIdentity,
    repo_root: str | Path,
    *,
    source_snapshot: OfflineSourceSnapshot,
) -> bool:
    dependencies = capture_dependency_identity(
        repo_root, dependency_paths=tuple(item.path for item in identity.dependencies)
    )
    if dependencies != identity.dependencies:
        raise ExperimentReadinessError("dependency identity mismatch")
    if source_snapshot != capture_offline_source_snapshot(
        repo_root, source_scope=tuple(item.path for item in source_snapshot.files)
    ):
        raise ExperimentReadinessError("offline source identity mismatch")
    payload = identity.model_dump(mode="json")
    expected = payload.pop("identity_sha256")
    if canonical_identity(payload) != expected:
        raise ExperimentReadinessError("reproducibility identity checksum mismatch")
    return True


class ExperimentCondition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    condition_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    model_identity: str = Field(min_length=1)
    retrieval_identity: str | None = None
    status: Literal["FROZEN", "PROPOSED"] = "FROZEN"


class ExperimentMatrix(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    matrix_id: Literal["r5_08_experiment_matrix_v1"] = "r5_08_experiment_matrix_v1"
    conditions: tuple[ExperimentCondition, ...]
    primary_conditions: tuple[str, ...] = ("A", "B", "C1")
    optional_conditions: tuple[str, ...] = ("C2", "C0", "D", "E")

    @model_validator(mode="after")
    def validate_matrix(self) -> "ExperimentMatrix":
        ids = [condition.condition_id for condition in self.conditions]
        if len(ids) != len(set(ids)):
            raise ExperimentReadinessError("experiment condition IDs must be unique")
        if not set(self.primary_conditions).issubset(ids):
            raise ExperimentReadinessError("A, B, and C1 are required primary conditions")
        return self


class ExperimentPopulation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    population_id: str = Field(min_length=1)
    role: Literal["calibration_fit", "method_selection", "adaptive_selection", "evaluation"]
    sample_ids: tuple[str, ...]
    parent_ids: tuple[str, ...] = ()
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    lineage_status: Literal["VERIFIED", "UNKNOWN"] = "VERIFIED"

    @model_validator(mode="after")
    def unique_sample_ids(self) -> "ExperimentPopulation":
        if len(self.sample_ids) != len(set(self.sample_ids)):
            raise ExperimentReadinessError("population sample IDs must be unique")
        return self


class OfflineExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    config_version: Literal["r5_08_offline_experiment_config_v1"] = (
        "r5_08_offline_experiment_config_v1"
    )
    experiment_id: str = Field(min_length=1)
    methodology_id: str = Field(min_length=1)
    protocol_id: str = Field(min_length=1)
    matrix: ExperimentMatrix
    populations: tuple[ExperimentPopulation, ...]
    calibration_method: CalibrationMethod
    adaptive_policy: AdaptiveRoutingPolicy
    synthetic_fixture: Literal[True] = True
    source_snapshot_id: str = Field(min_length=1)
    source_snapshot_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_populations(self) -> "OfflineExperimentConfig":
        population_ids = [population.population_id for population in self.populations]
        if len(population_ids) != len(set(population_ids)):
            raise ExperimentReadinessError("population IDs must be unique")
        if not any(population.role == "evaluation" for population in self.populations):
            raise ExperimentReadinessError("an independent evaluation population is required")
        return self


class OfflineExperimentResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    result_version: Literal["r5_08_offline_experiment_result_v1"] = (
        "r5_08_offline_experiment_result_v1"
    )
    experiment_id: str = Field(min_length=1)
    config_identity: str = Field(min_length=1)
    synthetic_evidence: Literal[True] = True
    separation: PopulationSeparationReport
    calibration_artifact: CalibrationArtifact
    calibration_metrics: CalibrationMetrics
    selective_evaluation: SelectiveEvaluation
    adaptive_results: tuple[AdaptiveValidationResult, ...]
    adaptive_summary: AdaptiveEvaluationSummary
    status: Literal["COMPLETED", "BLOCKED"]
    limitations: tuple[str, ...] = ()
    repair_effectiveness: RepairEffectivenessSummary | None = None


class OfflineArtifactManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_version: Literal["r5_08_offline_artifact_manifest_v1"] = (
        "r5_08_offline_artifact_manifest_v1"
    )
    experiment_id: str = Field(min_length=1)
    config_identity: str = Field(min_length=1)
    result_identity: str = Field(min_length=1)
    artifacts: dict[str, str]
    synthetic_evidence: Literal[True] = True


class CalibrationMethodSelection(BaseModel):
    """Selection evidence produced only from the designated development split."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    selection_version: Literal["r5_06_calibration_method_selection_v1"] = (
        "r5_06_calibration_method_selection_v1"
    )
    condition_id: str = Field(min_length=1)
    fitting_population_id: str = Field(min_length=1)
    selection_population_id: str = Field(min_length=1)
    selection_metric_id: Literal["brier_score"] = "brier_score"
    candidate_methods: tuple[CalibrationMethod, ...]
    candidate_scores: dict[str, float | None]
    candidate_artifact_ids: dict[str, str | None]
    candidate_artifacts: dict[str, CalibrationArtifact]
    selected_method: CalibrationMethod
    selected_artifact_id: str
    tie_policy: Literal["lowest_brier_then_predeclared_method_order"] = (
        "lowest_brier_then_predeclared_method_order"
    )
    failures: dict[str, str] = {}


class RoutingThresholdCandidateResult(BaseModel):
    """One predeclared policy/threshold candidate evaluated on development data."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    policy_id: str = Field(min_length=1)
    accept_threshold: float = Field(ge=0, le=1)
    check_threshold: float = Field(ge=0, le=1)
    served_count: int = Field(ge=0)
    coverage: float = Field(ge=0, le=1)
    selective_risk: float | None = Field(default=None, ge=0, le=1)
    feasible: bool
    selection_status: Literal["FEASIBLE", "BELOW_MINIMUM_COVERAGE", "NO_SERVED_ROWS"]


class RoutingThresholdSelection(BaseModel):
    """Threshold/policy selection evidence produced only from development data."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    selection_version: Literal["r5_07_routing_selection_v1"] = "r5_07_routing_selection_v1"
    condition_id: str = Field(min_length=1)
    selection_population_id: str = Field(min_length=1)
    objective_id: Literal["minimize_served_error_subject_to_coverage"] = (
        "minimize_served_error_subject_to_coverage"
    )
    minimum_coverage: float = Field(ge=0, le=1)
    candidate_policy_ids: tuple[str, ...]
    candidate_risks: dict[str, float | None]
    candidate_coverages: dict[str, float]
    candidate_results: tuple[RoutingThresholdCandidateResult, ...] = ()
    selected_policy_id: str | None
    selected_accept_threshold: float | None = Field(default=None, ge=0, le=1)
    selected_check_threshold: float | None = Field(default=None, ge=0, le=1)
    tie_policy: Literal["lowest_risk_then_highest_coverage_then_policy_id"] = (
        "lowest_risk_then_highest_coverage_then_policy_id"
    )
    no_feasible_candidate_reason: str | None = None


class FrozenExperimentConfiguration(BaseModel):
    """Immutable selected configuration consumed by final evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    freeze_version: Literal["r5_08_frozen_selected_configuration_v1"] = (
        "r5_08_frozen_selected_configuration_v1"
    )
    experiment_id: str = Field(min_length=1)
    condition_id: str = Field(min_length=1)
    fitting_population_id: str = Field(min_length=1)
    method_selection_population_id: str = Field(min_length=1)
    threshold_selection_population_id: str = Field(min_length=1)
    evaluation_population_id: str = Field(min_length=1)
    correctness_target: str = Field(min_length=1)
    signal_id: str = Field(min_length=1)
    signal_version: str = Field(min_length=1)
    selected_method: CalibrationMethod
    selected_calibrator: CalibrationArtifact
    selected_policy: AdaptiveRoutingPolicy
    selected_accept_threshold: float = Field(ge=0, le=1)
    selected_check_threshold: float = Field(ge=0, le=1)
    metric_ids: tuple[str, ...]
    statistical_policy_id: str = Field(min_length=1)
    source_snapshot_id: str = Field(min_length=1)
    source_snapshot_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    configuration_id: str = Field(pattern=r"^[0-9a-f]{64}$")


class OfflineExtractionMetrics(BaseModel):
    """Count metrics for one explicitly identified extraction population."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    entity_counts: RepairCounts
    relation_counts: RepairCounts
    entity_precision: float | None = Field(default=None, ge=0, le=1)
    entity_recall: float | None = Field(default=None, ge=0, le=1)
    entity_f1: float | None = Field(default=None, ge=0, le=1)
    relation_precision: float | None = Field(default=None, ge=0, le=1)
    relation_recall: float | None = Field(default=None, ge=0, le=1)
    relation_f1: float | None = Field(default=None, ge=0, le=1)
    applicable_sample_count: int = Field(ge=0)
    total_sample_count: int = Field(ge=0)


class OfflineSamplePolicyEvidence(BaseModel):
    """Per-sample routing and count evidence used to derive policy metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    condition_id: str = Field(min_length=1)
    policy_id: str = Field(min_length=1)
    sample_id: str = Field(min_length=1)
    parent_id: str = Field(min_length=1)
    original_outcome: str = Field(min_length=1)
    routing_decision: RoutingDecision
    final_decision: RoutingDecision
    served_output: bool
    entity_gold_support: int = Field(ge=0)
    relation_gold_support: int = Field(ge=0)
    original_entity_counts: RepairCounts
    original_relation_counts: RepairCounts
    repaired_entity_counts: RepairCounts
    repaired_relation_counts: RepairCounts
    served_entity_counts: RepairCounts
    served_relation_counts: RepairCounts


class OfflinePolicyReport(BaseModel):
    """Per-condition/per-policy evidence in a comparative run."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    condition_id: str = Field(min_length=1)
    policy_id: str = Field(min_length=1)
    # ``final_metrics`` is retained as the historical candidate-quality field;
    # the explicit names below prevent candidate quality from being confused
    # with the output actually served after routing.
    original_metrics: OfflineExtractionMetrics
    final_metrics: OfflineExtractionMetrics
    candidate_metrics: OfflineExtractionMetrics
    accepted_only_metrics: OfflineExtractionMetrics
    served_output_metrics: OfflineExtractionMetrics
    calibration_metrics: CalibrationMetrics
    selective_evaluation: SelectiveEvaluation
    adaptive_summary: AdaptiveEvaluationSummary
    sample_evidence: tuple[OfflineSamplePolicyEvidence, ...] = ()
    repair_effectiveness: RepairEffectivenessSummary | None = None
    synthetic_evidence: Literal[True] = True


class OfflineComparativeResult(BaseModel):
    """One common-population A/B/C1 offline comparative execution."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    result_version: Literal["r5_08_offline_comparative_result_v1"] = (
        "r5_08_offline_comparative_result_v1"
    )
    experiment_id: str = Field(min_length=1)
    config_identity: str = Field(min_length=1)
    common_gold_identity: str = Field(min_length=1)
    common_population_identity: str = Field(min_length=1)
    condition_ids: tuple[str, ...]
    frozen_configurations: dict[str, FrozenExperimentConfiguration]
    method_selections: dict[str, CalibrationMethodSelection]
    threshold_selections: dict[str, RoutingThresholdSelection]
    policy_reports: dict[str, tuple[OfflinePolicyReport, ...]]
    entity_comparisons: dict[str, PairedMicroF1BootstrapResult | None]
    relation_comparisons: dict[str, PairedMicroF1BootstrapResult | None]
    status: Literal["COMPLETED", "BLOCKED"]
    synthetic_evidence: Literal[True] = True
    limitations: tuple[str, ...] = ()


class OfflineComparativeManifest(BaseModel):
    """Non-self-referential comparative artifact manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_version: Literal["r5_08_offline_comparative_manifest_v1"] = (
        "r5_08_offline_comparative_manifest_v1"
    )
    experiment_id: str = Field(min_length=1)
    result_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    artifacts: dict[str, str]
    synthetic_evidence: Literal[True] = True


class OfflineConditionInput(BaseModel):
    """Verified synthetic condition inputs; all rows must cover their roles."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    condition_id: str = Field(min_length=1)
    model_identity: str = Field(min_length=1)
    retrieval_identity: str | None = None
    fitting_observations: tuple[ConfidenceObservation, ...]
    method_selection_observations: tuple[ConfidenceObservation, ...]
    threshold_selection_observations: tuple[ConfidenceObservation, ...]
    final_evaluation_observations: tuple[ConfidenceObservation, ...]
    method_selection_predictions: tuple[AdaptivePrediction, ...]
    threshold_selection_predictions: tuple[AdaptivePrediction, ...]
    final_predictions: tuple[AdaptivePrediction, ...]
    correctness_by_prediction_id: dict[str, bool]
    original_entity_counts: dict[str, RepairCounts]
    original_relation_counts: dict[str, RepairCounts]
    repaired_entity_counts: dict[str, RepairCounts] = Field(default_factory=dict)
    repaired_relation_counts: dict[str, RepairCounts] = Field(default_factory=dict)


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def canonical_identity(payload: Any) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _as_calibration_populations(
    populations: Sequence[ExperimentPopulation],
) -> tuple[CalibrationPopulation, ...]:
    return tuple(
        CalibrationPopulation(
            population_id=population.population_id,
            role={"evaluation": "independent_evaluation"}.get(population.role, population.role),
            sample_ids=population.sample_ids,
            parent_ids=population.parent_ids,
            dataset_id=population.dataset_id,
            dataset_version=population.dataset_version,
            lineage_status=population.lineage_status,
        )
        for population in populations
    )


def run_offline_experiment(
    config: OfflineExperimentConfig,
    *,
    fitting_observations: Iterable[ConfidenceObservation],
    evaluation_observations: Iterable[ConfidenceObservation],
    predictions: Iterable[AdaptivePrediction],
    correctness_by_prediction_id: dict[str, bool],
    repair_effectiveness: RepairEffectivenessSummary | None = None,
) -> OfflineExperimentResult:
    """Run calibration, selective evaluation, and Gold-free adaptive routing."""

    populations = _as_calibration_populations(config.populations)
    separation = validate_population_separation(populations)
    if separation.status != "PASS":
        raise ExperimentReadinessError(
            "population separation is blocked: " + "; ".join(separation.issues)
        )
    fitting = list(fitting_observations)
    evaluation = list(evaluation_observations)
    if not fitting:
        raise ExperimentReadinessError("calibration fitting population is empty")
    if not evaluation:
        raise ExperimentReadinessError("independent evaluation population is empty")
    fitting_population = next(
        (population for population in config.populations if population.role == "calibration_fit"),
        None,
    )
    evaluation_population = next(
        (population for population in config.populations if population.role == "evaluation"),
        None,
    )
    if fitting_population is None:
        raise ExperimentReadinessError("a calibration_fit population is required")
    if evaluation_population is None:
        raise ExperimentReadinessError("an independent evaluation population is required")
    if {row.sample_id for row in fitting} != set(fitting_population.sample_ids):
        raise ExperimentReadinessError(
            "calibration observations must cover exactly the calibration_fit population"
        )
    if {row.sample_id for row in evaluation} != set(evaluation_population.sample_ids):
        raise ExperimentReadinessError(
            "evaluation observations must cover exactly the independent evaluation population"
        )
    if len({row.sample_id for row in fitting}) != len(fitting) or len(
        {row.sample_id for row in evaluation}
    ) != len(evaluation):
        raise ExperimentReadinessError("calibration observations must have unique sample IDs")
    for rows, population, label in (
        (fitting, fitting_population, "calibration_fit"),
        (evaluation, evaluation_population, "evaluation"),
    ):
        if population.parent_ids:
            observed_parents = {row.parent_id for row in rows}
            if None in observed_parents or observed_parents != set(population.parent_ids):
                raise ExperimentReadinessError(
                    f"{label} observations must cover the declared parent identities"
                )
    if config.calibration_method is CalibrationMethod.PREVALENCE:
        artifact = fit_prevalence_calibrator(
            fitting,
            fitting_population_id=fitting_population.population_id,
            signal_id=fitting[0].signal_id,
            signal_version=fitting[0].signal_version,
            condition_id=fitting[0].condition_id,
            correctness_target=fitting[0].correctness_target,
        )
    else:
        artifact = fit_logistic_calibrator(
            fitting,
            fitting_population_id=fitting_population.population_id,
            signal_id=fitting[0].signal_id,
            signal_version=fitting[0].signal_version,
            condition_id=fitting[0].condition_id,
            correctness_target=fitting[0].correctness_target,
        )
    calibrated = apply_calibrator(artifact, evaluation)
    calibration_metrics = calculate_calibration_metrics(calibrated)
    selective = evaluate_selective_prediction(calibrated)
    calibrated_by_sample = {row.sample_id: row for row in calibrated}
    prediction_rows = []
    for row in predictions:
        calibrated_row = calibrated_by_sample.get(row.sample_id)
        if calibrated_row is not None and calibrated_row.calibrated_probability is not None:
            row = row.model_copy(
                update={
                    "calibrated_probability": calibrated_row.calibrated_probability,
                    "calibration_artifact_id": calibrated_row.calibration_artifact_id,
                }
            )
        prediction_rows.append(row)
    evaluation_population_ids = {
        sample_id
        for population in config.populations
        if population.role == "evaluation"
        for sample_id in population.sample_ids
    }
    if {row.sample_id for row in prediction_rows} != evaluation_population_ids:
        raise ExperimentReadinessError(
            "adaptive predictions must cover exactly the independent evaluation population"
        )
    if len({row.sample_id for row in prediction_rows}) != len(prediction_rows):
        raise ExperimentReadinessError("adaptive predictions must have unique sample IDs")
    if len(prediction_rows) != len({row.prediction_id for row in prediction_rows}):
        raise ExperimentReadinessError("prediction IDs must be unique")
    adaptive_results = tuple(
        evaluate_prediction(row, config.adaptive_policy) for row in prediction_rows
    )
    adaptive_summary = evaluate_adaptive_outcomes(adaptive_results, correctness_by_prediction_id)
    config_identity = canonical_identity(config.model_dump(mode="json"))
    return OfflineExperimentResult(
        experiment_id=config.experiment_id,
        config_identity=config_identity,
        separation=separation,
        calibration_artifact=artifact,
        calibration_metrics=calibration_metrics,
        selective_evaluation=selective,
        adaptive_results=adaptive_results,
        adaptive_summary=adaptive_summary,
        repair_effectiveness=repair_effectiveness,
        status="COMPLETED",
        limitations=(
            "Synthetic evidence only; no model, GPU, clinical Gold, or production "
            "routing was used.",
            "Calibration fitting and routing thresholds are not approved for final evaluation.",
        ),
    )


def export_offline_artifacts(
    output_dir: str | Path,
    *,
    config: OfflineExperimentConfig,
    result: OfflineExperimentResult,
) -> OfflineArtifactManifest:
    """Write deterministic JSON artifacts with a non-self-referential manifest."""

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    config_payload = config.model_dump(mode="json")
    result_payload = result.model_dump(mode="json")
    config_identity = canonical_identity(config_payload)
    result_identity = canonical_identity(result_payload)
    files = {
        "config": ("offline_experiment_config.json", config_payload),
        "result": ("offline_experiment_result.json", result_payload),
    }
    hashes: dict[str, str] = {}
    for role, (filename, payload) in files.items():
        data = _canonical_bytes(payload)
        (root / filename).write_bytes(data)
        hashes[role] = hashlib.sha256(data).hexdigest()
    manifest = OfflineArtifactManifest(
        experiment_id=config.experiment_id,
        config_identity=config_identity,
        result_identity=result_identity,
        artifacts=hashes,
    )
    (root / "offline_experiment_manifest.json").write_bytes(
        _canonical_bytes(manifest.model_dump(mode="json"))
    )
    return manifest


def verify_offline_artifacts(output_dir: str | Path) -> OfflineArtifactManifest:
    root = Path(output_dir)
    manifest = OfflineArtifactManifest.model_validate_json(
        (root / "offline_experiment_manifest.json").read_text(encoding="utf-8")
    )
    for role, digest in manifest.artifacts.items():
        filename = {
            "config": "offline_experiment_config.json",
            "result": "offline_experiment_result.json",
        }.get(role)
        if filename is None or not (root / filename).is_file():
            raise ExperimentReadinessError(
                "offline artifact manifest references a missing artifact"
            )
        actual = hashlib.sha256((root / filename).read_bytes()).hexdigest()
        if actual != digest:
            raise ExperimentReadinessError(f"offline artifact checksum mismatch for {role}")
    config = json.loads((root / "offline_experiment_config.json").read_text(encoding="utf-8"))
    result = json.loads((root / "offline_experiment_result.json").read_text(encoding="utf-8"))
    OfflineExperimentConfig.model_validate(config)
    OfflineExperimentResult.model_validate(result)
    if (
        canonical_identity(config) != manifest.config_identity
        or canonical_identity(result) != manifest.result_identity
    ):
        raise ExperimentReadinessError("offline artifact identity mismatch")
    return manifest


def _require_population(config: OfflineExperimentConfig, role: str) -> ExperimentPopulation:
    matches = [population for population in config.populations if population.role == role]
    if len(matches) != 1:
        raise ExperimentReadinessError(f"exactly one population with role {role!r} is required")
    return matches[0]


def _require_exact_observation_population(
    observations: Sequence[ConfidenceObservation],
    population: ExperimentPopulation,
    *,
    condition_id: str,
    role: str,
) -> None:
    sample_ids = [row.sample_id for row in observations]
    if len(sample_ids) != len(set(sample_ids)) or set(sample_ids) != set(population.sample_ids):
        raise ExperimentReadinessError(
            f"{condition_id}: {role} observations do not exactly cover the declared population"
        )
    if any(row.condition_id != condition_id for row in observations):
        raise ExperimentReadinessError(f"{condition_id}: {role} observation condition mismatch")
    if population.parent_ids:
        parent_ids = {row.parent_id for row in observations}
        if None in parent_ids or parent_ids != set(population.parent_ids):
            raise ExperimentReadinessError(
                f"{condition_id}: {role} observations do not cover declared parents"
            )


def _require_exact_prediction_population(
    predictions: Sequence[AdaptivePrediction],
    population: ExperimentPopulation,
    *,
    condition_id: str,
    role: str,
) -> None:
    sample_ids = [row.sample_id for row in predictions]
    prediction_ids = [row.prediction_id for row in predictions]
    if len(sample_ids) != len(set(sample_ids)) or set(sample_ids) != set(population.sample_ids):
        raise ExperimentReadinessError(
            f"{condition_id}: {role} predictions do not exactly cover the declared population"
        )
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ExperimentReadinessError(f"{condition_id}: duplicate prediction IDs")
    if any(row.condition_id != condition_id for row in predictions):
        raise ExperimentReadinessError(f"{condition_id}: {role} prediction condition mismatch")


def _fit_candidate(
    method: CalibrationMethod,
    observations: Sequence[ConfidenceObservation],
    *,
    fitting_population_id: str,
) -> CalibrationArtifact:
    first = observations[0]
    kwargs = {
        "fitting_population_id": fitting_population_id,
        "signal_id": first.signal_id,
        "signal_version": first.signal_version,
        "condition_id": first.condition_id,
        "correctness_target": first.correctness_target,
        "score_orientation": first.score_orientation,
    }
    if kwargs["correctness_target"] is None:
        raise ExperimentReadinessError("calibration candidates require a correctness target")
    if method is CalibrationMethod.PREVALENCE:
        return fit_prevalence_calibrator(observations, **kwargs)
    return fit_logistic_calibrator(observations, **kwargs)


def select_calibration_method(
    *,
    fitting_observations: Sequence[ConfidenceObservation],
    selection_observations: Sequence[ConfidenceObservation],
    fitting_population_id: str,
    selection_population_id: str,
    candidate_methods: Sequence[CalibrationMethod] = (
        CalibrationMethod.PREVALENCE,
        CalibrationMethod.LOGISTIC,
    ),
) -> CalibrationMethodSelection:
    """Fit candidates on fitting data and choose by selection-population Brier score."""

    if not fitting_observations or not selection_observations:
        raise ExperimentReadinessError("calibration method selection requires two non-empty roles")
    artifacts: dict[CalibrationMethod, CalibrationArtifact] = {}
    scores: dict[str, float | None] = {}
    artifact_ids: dict[str, str | None] = {}
    failures: dict[str, str] = {}
    for method in candidate_methods:
        key = method.value
        try:
            artifact = _fit_candidate(
                method,
                fitting_observations,
                fitting_population_id=fitting_population_id,
            )
            calibrated = apply_calibrator(artifact, selection_observations)
            metrics = calculate_calibration_metrics(calibrated)
            score = metrics.brier_score if metrics.status == "APPLICABLE" else None
            artifacts[method] = artifact
            artifact_ids[key] = artifact.artifact_id
            scores[key] = score
            if score is None:
                failures[key] = "selection metric not applicable"
        except (CalibrationError, ExperimentReadinessError, ValueError) as exc:
            artifact_ids[key] = None
            scores[key] = None
            failures[key] = str(exc)
    viable = [method for method in candidate_methods if scores.get(method.value) is not None]
    if not viable:
        raise ExperimentReadinessError("no calibration candidate is applicable on selection data")
    selected_method = min(
        viable,
        key=lambda method: (float(scores[method.value]), list(candidate_methods).index(method)),
    )
    selected_artifact = artifacts[selected_method]
    return CalibrationMethodSelection(
        condition_id=fitting_observations[0].condition_id,
        fitting_population_id=fitting_population_id,
        selection_population_id=selection_population_id,
        candidate_methods=tuple(candidate_methods),
        candidate_scores=scores,
        candidate_artifact_ids=artifact_ids,
        candidate_artifacts={method.value: artifact for method, artifact in artifacts.items()},
        selected_method=selected_method,
        selected_artifact_id=selected_artifact.artifact_id,
        failures=failures,
    )


def _attach_calibration(
    artifact: CalibrationArtifact,
    predictions: Sequence[AdaptivePrediction],
    observations: Sequence[ConfidenceObservation],
) -> tuple[AdaptivePrediction, ...]:
    calibrated = apply_calibrator(artifact, observations)
    by_sample = {row.sample_id: row for row in calibrated}
    output: list[AdaptivePrediction] = []
    for prediction in predictions:
        row = by_sample.get(prediction.sample_id)
        if row is None or row.calibrated_probability is None:
            output.append(prediction.model_copy(update={"calibrated_probability": None}))
        else:
            output.append(
                prediction.model_copy(
                    update={
                        "calibrated_probability": row.calibrated_probability,
                        "calibration_artifact_id": artifact.artifact_id,
                    }
                )
            )
    return tuple(output)


def select_routing_policy(
    *,
    predictions: Sequence[AdaptivePrediction],
    correctness_by_prediction_id: Mapping[str, bool],
    selection_population_id: str,
    candidate_policies: Sequence[AdaptiveRoutingPolicy],
    minimum_coverage: float = 0.5,
) -> RoutingThresholdSelection:
    """Select a policy on development data; routing itself never receives Gold."""

    if not predictions or not 0 <= minimum_coverage <= 1:
        raise ExperimentReadinessError("routing selection requires predictions and valid coverage")
    scores: dict[str, float | None] = {}
    coverages: dict[str, float] = {}
    candidate_results: list[RoutingThresholdCandidateResult] = []
    for policy in candidate_policies:
        outcomes = tuple(evaluate_prediction(prediction, policy) for prediction in predictions)
        served = sum(
            result.final_decision
            in {RoutingDecision.ACCEPT, RoutingDecision.CHECK, RoutingDecision.REPAIR}
            for result in outcomes
        )
        coverage = served / len(outcomes)
        coverages[policy.policy_id] = coverage
        served_ids = {
            result.prediction_id
            for result in outcomes
            if result.final_decision
            in {RoutingDecision.ACCEPT, RoutingDecision.CHECK, RoutingDecision.REPAIR}
        }
        errors = sum(
            not correctness_by_prediction_id[prediction_id]
            for prediction_id in served_ids
            if prediction_id in correctness_by_prediction_id
        )
        scores[policy.policy_id] = errors / served if served else None
        feasible = coverage >= minimum_coverage and scores[policy.policy_id] is not None
        candidate_results.append(
            RoutingThresholdCandidateResult(
                policy_id=policy.policy_id,
                accept_threshold=policy.accept_threshold,
                check_threshold=policy.check_threshold,
                served_count=served,
                coverage=coverage,
                selective_risk=scores[policy.policy_id],
                feasible=feasible,
                selection_status=(
                    "FEASIBLE"
                    if feasible
                    else ("NO_SERVED_ROWS" if served == 0 else "BELOW_MINIMUM_COVERAGE")
                ),
            )
        )
    feasible = [
        policy
        for policy in candidate_policies
        if coverages[policy.policy_id] >= minimum_coverage and scores[policy.policy_id] is not None
    ]
    if not feasible:
        return RoutingThresholdSelection(
            condition_id=predictions[0].condition_id,
            selection_population_id=selection_population_id,
            minimum_coverage=minimum_coverage,
            candidate_policy_ids=tuple(policy.policy_id for policy in candidate_policies),
            candidate_risks=scores,
            candidate_coverages=coverages,
            candidate_results=tuple(candidate_results),
            selected_policy_id=None,
            no_feasible_candidate_reason="no candidate met coverage and served-risk requirements",
        )
    selected = min(
        feasible,
        key=lambda policy: (
            float(scores[policy.policy_id]),
            -coverages[policy.policy_id],
            policy.policy_id,
        ),
    )
    return RoutingThresholdSelection(
        condition_id=predictions[0].condition_id,
        selection_population_id=selection_population_id,
        minimum_coverage=minimum_coverage,
        candidate_policy_ids=tuple(policy.policy_id for policy in candidate_policies),
        candidate_risks=scores,
        candidate_coverages=coverages,
        candidate_results=tuple(candidate_results),
        selected_policy_id=selected.policy_id,
        selected_accept_threshold=selected.accept_threshold,
        selected_check_threshold=selected.check_threshold,
    )


def freeze_selected_configuration(
    *,
    config: OfflineExperimentConfig,
    condition_id: str,
    method_selection: CalibrationMethodSelection,
    threshold_selection: RoutingThresholdSelection,
    calibrator: CalibrationArtifact,
    policy: AdaptiveRoutingPolicy,
    correctness_target: str,
    statistical_policy_id: str = "descriptive_effects_and_parent_bootstrap_v1",
) -> FrozenExperimentConfiguration:
    """Create a canonical selected configuration before final evaluation."""

    payload = {
        "freeze_version": "r5_08_frozen_selected_configuration_v1",
        "experiment_id": config.experiment_id,
        "condition_id": condition_id,
        "fitting_population_id": method_selection.fitting_population_id,
        "method_selection_population_id": method_selection.selection_population_id,
        "threshold_selection_population_id": threshold_selection.selection_population_id,
        "evaluation_population_id": _require_population(config, "evaluation").population_id,
        "correctness_target": correctness_target,
        "signal_id": calibrator.signal_id,
        "signal_version": calibrator.signal_version,
        "selected_method": method_selection.selected_method,
        "selected_calibrator": calibrator.model_dump(mode="json"),
        "selected_policy": policy.model_dump(mode="json"),
        "selected_accept_threshold": policy.accept_threshold,
        "selected_check_threshold": policy.check_threshold,
        "metric_ids": ("entity_end_to_end_micro_f1_v1", "relation_end_to_end_micro_f1_v1"),
        "statistical_policy_id": statistical_policy_id,
        "source_snapshot_id": config.source_snapshot_id,
        "source_snapshot_sha256": config.source_snapshot_sha256,
    }
    return FrozenExperimentConfiguration(
        **payload,
        configuration_id=canonical_identity(payload),
    )


def verify_frozen_configuration(configuration: FrozenExperimentConfiguration) -> bool:
    payload = configuration.model_dump(mode="json")
    identity = payload.pop("configuration_id")
    if canonical_identity(payload) != identity:
        raise ExperimentReadinessError("frozen selected configuration identity mismatch")
    return True


def _aggregate_counts(
    counts_by_sample: Mapping[str, RepairCounts],
    sample_ids: Sequence[str],
) -> RepairCounts:
    if set(counts_by_sample) != set(sample_ids):
        raise ExperimentReadinessError(
            "per-sample extraction counts do not cover the evaluation population"
        )
    return RepairCounts(
        tp=sum(counts_by_sample[sample_id].tp for sample_id in sample_ids),
        fp=sum(counts_by_sample[sample_id].fp for sample_id in sample_ids),
        fn=sum(counts_by_sample[sample_id].fn for sample_id in sample_ids),
    )


def _extraction_metrics(
    entity_counts: RepairCounts,
    relation_counts: RepairCounts,
    *,
    total_sample_count: int,
    applicable_sample_count: int | None = None,
) -> OfflineExtractionMetrics:
    return OfflineExtractionMetrics(
        entity_counts=entity_counts,
        relation_counts=relation_counts,
        entity_precision=entity_counts.precision,
        entity_recall=entity_counts.recall,
        entity_f1=entity_counts.f1,
        relation_precision=relation_counts.precision,
        relation_recall=relation_counts.recall,
        relation_f1=relation_counts.f1,
        applicable_sample_count=(
            total_sample_count if applicable_sample_count is None else applicable_sample_count
        ),
        total_sample_count=total_sample_count,
    )


def _condition_policy_report(
    condition: OfflineConditionInput,
    *,
    policy: AdaptiveRoutingPolicy,
    artifact: CalibrationArtifact,
    final_observations: Sequence[ConfidenceObservation],
    final_predictions: Sequence[AdaptivePrediction],
    evaluation_sample_ids: Sequence[str],
) -> OfflinePolicyReport:
    calibrated = apply_calibrator(artifact, final_observations)
    calibration_metrics = calculate_calibration_metrics(calibrated)
    selective = evaluate_selective_prediction(calibrated)
    calibrated_predictions = _attach_calibration(artifact, final_predictions, final_observations)
    adaptive_results = tuple(evaluate_prediction(row, policy) for row in calibrated_predictions)
    adaptive_summary = evaluate_adaptive_outcomes(
        adaptive_results, condition.correctness_by_prediction_id
    )
    original_entity = _aggregate_counts(condition.original_entity_counts, evaluation_sample_ids)
    original_relation = _aggregate_counts(condition.original_relation_counts, evaluation_sample_ids)
    final_entity_by_sample: dict[str, RepairCounts] = {}
    final_relation_by_sample: dict[str, RepairCounts] = {}
    accepted_entity_by_sample: dict[str, RepairCounts] = {}
    accepted_relation_by_sample: dict[str, RepairCounts] = {}
    served_entity_by_sample: dict[str, RepairCounts] = {}
    served_relation_by_sample: dict[str, RepairCounts] = {}
    sample_evidence: list[OfflineSamplePolicyEvidence] = []
    prediction_by_id = {
        prediction.prediction_id: prediction for prediction in calibrated_predictions
    }
    parent_by_sample = {
        observation.sample_id: observation.parent_id
        for observation in final_observations
        if observation.parent_id is not None
    }
    if set(parent_by_sample) != set(evaluation_sample_ids):
        raise ExperimentReadinessError(
            "final evaluation observations must provide one parent identity per sample"
        )
    for result in adaptive_results:
        prediction = prediction_by_id[result.prediction_id]
        sample_id = prediction.sample_id
        repaired = result.repair is not None and result.repair.outcome.value == "REPAIRED"
        candidate_entity = (
            condition.repaired_entity_counts.get(
                sample_id, condition.original_entity_counts[sample_id]
            )
            if repaired
            else condition.original_entity_counts[sample_id]
        )
        candidate_relation = (
            condition.repaired_relation_counts.get(
                sample_id, condition.original_relation_counts[sample_id]
            )
            if repaired
            else condition.original_relation_counts[sample_id]
        )
        final_entity_by_sample[sample_id] = candidate_entity
        final_relation_by_sample[sample_id] = candidate_relation
        served = result.final_decision in {
            RoutingDecision.ACCEPT,
            RoutingDecision.CHECK,
            RoutingDecision.REPAIR,
        }
        entity_support = (
            condition.original_entity_counts[sample_id].tp
            + condition.original_entity_counts[sample_id].fn
        )
        relation_support = (
            condition.original_relation_counts[sample_id].tp
            + condition.original_relation_counts[sample_id].fn
        )
        served_entity = candidate_entity if served else RepairCounts(tp=0, fp=0, fn=entity_support)
        served_relation = (
            candidate_relation if served else RepairCounts(tp=0, fp=0, fn=relation_support)
        )
        served_entity_by_sample[sample_id] = served_entity
        served_relation_by_sample[sample_id] = served_relation
        if served:
            accepted_entity_by_sample[sample_id] = candidate_entity
            accepted_relation_by_sample[sample_id] = candidate_relation
        sample_evidence.append(
            OfflineSamplePolicyEvidence(
                condition_id=condition.condition_id,
                policy_id=policy.policy_id,
                sample_id=sample_id,
                parent_id=parent_by_sample[sample_id],
                original_outcome=prediction.status.value,
                routing_decision=result.routing.decision,
                final_decision=result.final_decision,
                served_output=served,
                entity_gold_support=entity_support,
                relation_gold_support=relation_support,
                original_entity_counts=condition.original_entity_counts[sample_id],
                original_relation_counts=condition.original_relation_counts[sample_id],
                repaired_entity_counts=candidate_entity,
                repaired_relation_counts=candidate_relation,
                served_entity_counts=served_entity,
                served_relation_counts=served_relation,
            )
        )
    final_entity = _aggregate_counts(final_entity_by_sample, evaluation_sample_ids)
    final_relation = _aggregate_counts(final_relation_by_sample, evaluation_sample_ids)
    served_entity = _aggregate_counts(served_entity_by_sample, evaluation_sample_ids)
    served_relation = _aggregate_counts(served_relation_by_sample, evaluation_sample_ids)
    accepted_entity = (
        _aggregate_counts(accepted_entity_by_sample, tuple(accepted_entity_by_sample))
        if accepted_entity_by_sample
        else RepairCounts(tp=0, fp=0, fn=0)
    )
    accepted_relation = (
        _aggregate_counts(accepted_relation_by_sample, tuple(accepted_relation_by_sample))
        if accepted_relation_by_sample
        else RepairCounts(tp=0, fp=0, fn=0)
    )
    transitions = tuple(
        (
            condition.original_entity_counts[sample_id].fp == 0
            and condition.original_entity_counts[sample_id].fn == 0
            and condition.original_relation_counts[sample_id].fp == 0
            and condition.original_relation_counts[sample_id].fn == 0,
            final_entity_by_sample[sample_id].fp == 0
            and final_entity_by_sample[sample_id].fn == 0
            and final_relation_by_sample[sample_id].fp == 0
            and final_relation_by_sample[sample_id].fn == 0,
        )
        for sample_id in evaluation_sample_ids
    )
    effectiveness = summarize_repair_effectiveness(
        before_entity_counts=original_entity,
        after_entity_counts=final_entity,
        before_relation_counts=original_relation,
        after_relation_counts=final_relation,
        correctness_transitions=transitions,
        abstained_count=adaptive_summary.abstained_count,
    )
    return OfflinePolicyReport(
        condition_id=condition.condition_id,
        policy_id=policy.policy_id,
        original_metrics=_extraction_metrics(
            original_entity, original_relation, total_sample_count=len(evaluation_sample_ids)
        ),
        final_metrics=_extraction_metrics(
            final_entity, final_relation, total_sample_count=len(evaluation_sample_ids)
        ),
        candidate_metrics=_extraction_metrics(
            final_entity, final_relation, total_sample_count=len(evaluation_sample_ids)
        ),
        accepted_only_metrics=_extraction_metrics(
            accepted_entity,
            accepted_relation,
            total_sample_count=len(evaluation_sample_ids),
            applicable_sample_count=(
                adaptive_summary.accepted_count
                + adaptive_summary.checked_count
                + adaptive_summary.repaired_count
            ),
        ),
        served_output_metrics=_extraction_metrics(
            served_entity,
            served_relation,
            total_sample_count=len(evaluation_sample_ids),
        ),
        calibration_metrics=calibration_metrics,
        selective_evaluation=selective,
        adaptive_summary=adaptive_summary,
        sample_evidence=tuple(sample_evidence),
        repair_effectiveness=effectiveness,
    )


def evaluate_frozen_condition(
    config: OfflineExperimentConfig,
    *,
    condition: OfflineConditionInput,
    frozen_configuration: FrozenExperimentConfiguration,
    candidate_policies: Sequence[AdaptiveRoutingPolicy],
) -> tuple[OfflinePolicyReport, ...]:
    """Evaluate final rows using an already frozen configuration only.

    This boundary deliberately does not fit, select, or mutate any calibration
    or routing configuration.  Its inputs are checked before any final rows are
    consumed, so callers cannot silently retune against the evaluation role.
    """

    verify_frozen_configuration(frozen_configuration)
    if frozen_configuration.condition_id != condition.condition_id:
        raise ExperimentReadinessError("frozen configuration condition mismatch")
    evaluation_population = _require_population(config, "evaluation")
    _require_exact_observation_population(
        condition.final_evaluation_observations,
        evaluation_population,
        condition_id=condition.condition_id,
        role="evaluation",
    )
    _require_exact_prediction_population(
        condition.final_predictions,
        evaluation_population,
        condition_id=condition.condition_id,
        role="evaluation",
    )
    policy_by_id = {policy.policy_id: policy for policy in candidate_policies}
    selected_policy = policy_by_id.get(frozen_configuration.selected_policy.policy_id)
    if selected_policy is None:
        raise ExperimentReadinessError("frozen policy is not in the approved policy set")
    report_policy_ids = list(dict.fromkeys([policy.policy_id for policy in candidate_policies]))
    reports: list[OfflinePolicyReport] = []
    for policy_id in report_policy_ids:
        reports.append(
            _condition_policy_report(
                condition,
                policy=policy_by_id[policy_id],
                artifact=frozen_configuration.selected_calibrator,
                final_observations=condition.final_evaluation_observations,
                final_predictions=condition.final_predictions,
                evaluation_sample_ids=tuple(evaluation_population.sample_ids),
            )
        )
    return tuple(reports)


def run_comparative_offline_experiment(
    config: OfflineExperimentConfig,
    *,
    conditions: Sequence[OfflineConditionInput],
    common_gold_identity: str,
    common_population_identity: str,
    candidate_methods: Sequence[CalibrationMethod] = (
        CalibrationMethod.PREVALENCE,
        CalibrationMethod.LOGISTIC,
    ),
    candidate_policies: Sequence[AdaptiveRoutingPolicy] | None = None,
    minimum_coverage: float = 0.5,
    resamples: int = 1_000,
) -> OfflineComparativeResult:
    """Run one common-population A/B/C1 comparison without caller counts.

    Counts are typed per-sample evidence produced by an offline scoring pass;
    condition identities, population coverage, and parent support are checked
    before any comparison consumes them. Calibration and policy selection use
    development populations only; final evaluation is never used for selection.
    """

    if not common_gold_identity or not common_population_identity:
        raise ExperimentReadinessError("common Gold and population identities are required")
    fit_population = _require_population(config, "calibration_fit")
    method_population = _require_population(config, "method_selection")
    threshold_population = _require_population(config, "adaptive_selection")
    evaluation_population = _require_population(config, "evaluation")
    populations = _as_calibration_populations(config.populations)
    separation = validate_population_separation(populations)
    if separation.status != "PASS":
        raise ExperimentReadinessError("comparative populations are not independent")
    matrix_by_id = {condition.condition_id: condition for condition in config.matrix.conditions}
    required = tuple(config.matrix.primary_conditions)
    supplied = {condition.condition_id for condition in conditions}
    if supplied != set(required) or len(conditions) != len(supplied):
        raise ExperimentReadinessError("comparative execution requires exactly A, B, and C1 once")
    policies = tuple(candidate_policies or standard_policy_configurations())
    if not policies:
        raise ExperimentReadinessError("at least one routing policy is required")
    frozen: dict[str, FrozenExperimentConfiguration] = {}
    method_selections: dict[str, CalibrationMethodSelection] = {}
    threshold_selections: dict[str, RoutingThresholdSelection] = {}
    policy_reports: dict[str, tuple[OfflinePolicyReport, ...]] = {}
    selected_counts: dict[str, tuple[dict[str, RepairCounts], dict[str, RepairCounts]]] = {}
    selected_relation_counts: dict[
        str, tuple[dict[str, RepairCounts], dict[str, RepairCounts]]
    ] = {}
    for condition in conditions:
        matrix_condition = matrix_by_id.get(condition.condition_id)
        if matrix_condition is None or matrix_condition.status != "FROZEN":
            raise ExperimentReadinessError("condition is not an approved frozen matrix condition")
        if condition.model_identity != matrix_condition.model_identity:
            raise ExperimentReadinessError("condition model identity does not match the matrix")
        _require_exact_observation_population(
            condition.fitting_observations,
            fit_population,
            condition_id=condition.condition_id,
            role="calibration_fit",
        )
        _require_exact_observation_population(
            condition.method_selection_observations,
            method_population,
            condition_id=condition.condition_id,
            role="method_selection",
        )
        _require_exact_observation_population(
            condition.threshold_selection_observations,
            threshold_population,
            condition_id=condition.condition_id,
            role="adaptive_selection",
        )
        _require_exact_observation_population(
            condition.final_evaluation_observations,
            evaluation_population,
            condition_id=condition.condition_id,
            role="evaluation",
        )
        _require_exact_prediction_population(
            condition.method_selection_predictions,
            method_population,
            condition_id=condition.condition_id,
            role="method_selection",
        )
        _require_exact_prediction_population(
            condition.threshold_selection_predictions,
            threshold_population,
            condition_id=condition.condition_id,
            role="adaptive_selection",
        )
        _require_exact_prediction_population(
            condition.final_predictions,
            evaluation_population,
            condition_id=condition.condition_id,
            role="evaluation",
        )
        evaluation_ids = tuple(evaluation_population.sample_ids)
        _aggregate_counts(condition.original_entity_counts, evaluation_ids)
        _aggregate_counts(condition.original_relation_counts, evaluation_ids)
        method_selection = select_calibration_method(
            fitting_observations=condition.fitting_observations,
            selection_observations=condition.method_selection_observations,
            fitting_population_id=fit_population.population_id,
            selection_population_id=method_population.population_id,
            candidate_methods=candidate_methods,
        )
        selected_artifact = method_selection.candidate_artifacts[
            method_selection.selected_method.value
        ]
        threshold_predictions = _attach_calibration(
            selected_artifact,
            condition.threshold_selection_predictions,
            condition.threshold_selection_observations,
        )
        threshold_selection = select_routing_policy(
            predictions=threshold_predictions,
            correctness_by_prediction_id=condition.correctness_by_prediction_id,
            selection_population_id=threshold_population.population_id,
            candidate_policies=policies,
            minimum_coverage=minimum_coverage,
        )
        if threshold_selection.selected_policy_id is None:
            raise ExperimentReadinessError(
                f"{condition.condition_id}: no routing policy met the predeclared coverage"
            )
        selected_policy = next(
            policy
            for policy in policies
            if policy.policy_id == threshold_selection.selected_policy_id
        )
        frozen_config = freeze_selected_configuration(
            config=config,
            condition_id=condition.condition_id,
            method_selection=method_selection,
            threshold_selection=threshold_selection,
            calibrator=selected_artifact,
            policy=selected_policy,
            correctness_target=condition.final_evaluation_observations[0].correctness_target.value,
        )
        verify_frozen_configuration(frozen_config)
        frozen[condition.condition_id] = frozen_config
        method_selections[condition.condition_id] = method_selection
        threshold_selections[condition.condition_id] = threshold_selection
        report_policies = list(
            evaluate_frozen_condition(
                config,
                condition=condition,
                frozen_configuration=frozen_config,
                candidate_policies=policies,
            )
        )
        policy_reports[condition.condition_id] = tuple(report_policies)
        selected_report = next(
            report for report in report_policies if report.policy_id == selected_policy.policy_id
        )
        selected_counts[condition.condition_id] = (
            {
                sample_id: condition.original_entity_counts[sample_id]
                for sample_id in evaluation_ids
            },
            {
                sample_id: condition.repaired_entity_counts.get(
                    sample_id, condition.original_entity_counts[sample_id]
                )
                for sample_id in evaluation_ids
            },
        )
        selected_relation_counts[condition.condition_id] = (
            {
                sample_id: condition.original_relation_counts[sample_id]
                for sample_id in evaluation_ids
            },
            {
                sample_id: condition.repaired_relation_counts.get(
                    sample_id, condition.original_relation_counts[sample_id]
                )
                for sample_id in evaluation_ids
            },
        )
        if selected_report.final_metrics.total_sample_count != len(evaluation_ids):
            raise ExperimentReadinessError("comparative report lost an evaluation row")
    parent_by_sample = dict(
        zip(evaluation_population.sample_ids, evaluation_population.parent_ids, strict=True)
    )
    entity_comparisons: dict[str, PairedMicroF1BootstrapResult | None] = {}
    relation_comparisons: dict[str, PairedMicroF1BootstrapResult | None] = {}
    for left_id, right_id in (("A", "B"), ("B", "C1")):
        key = f"{left_id}_vs_{right_id}"
        left_entity = [
            PairedMicroF1Count(
                sample_id=sample_id,
                parent_id=parent_by_sample[sample_id],
                metric="entity_end_to_end_micro_f1",
                metric_version="v1",
                scope_id=common_population_identity,
                scope_version="v1",
                tp=selected_counts[left_id][0][sample_id].tp,
                fp=selected_counts[left_id][0][sample_id].fp,
                fn=selected_counts[left_id][0][sample_id].fn,
            )
            for sample_id in evaluation_population.sample_ids
        ]
        right_entity = [
            PairedMicroF1Count(
                sample_id=sample_id,
                parent_id=parent_by_sample[sample_id],
                metric="entity_end_to_end_micro_f1",
                metric_version="v1",
                scope_id=common_population_identity,
                scope_version="v1",
                tp=selected_counts[right_id][0][sample_id].tp,
                fp=selected_counts[right_id][0][sample_id].fp,
                fn=selected_counts[right_id][0][sample_id].fn,
            )
            for sample_id in evaluation_population.sample_ids
        ]
        left_relation = [
            PairedMicroF1Count(
                sample_id=sample_id,
                parent_id=parent_by_sample[sample_id],
                metric="relation_end_to_end_micro_f1",
                metric_version="v1",
                scope_id=common_population_identity,
                scope_version="v1",
                tp=selected_relation_counts[left_id][0][sample_id].tp,
                fp=selected_relation_counts[left_id][0][sample_id].fp,
                fn=selected_relation_counts[left_id][0][sample_id].fn,
            )
            for sample_id in evaluation_population.sample_ids
        ]
        right_relation = [
            PairedMicroF1Count(
                sample_id=sample_id,
                parent_id=parent_by_sample[sample_id],
                metric="relation_end_to_end_micro_f1",
                metric_version="v1",
                scope_id=common_population_identity,
                scope_version="v1",
                tp=selected_relation_counts[right_id][0][sample_id].tp,
                fp=selected_relation_counts[right_id][0][sample_id].fp,
                fn=selected_relation_counts[right_id][0][sample_id].fn,
            )
            for sample_id in evaluation_population.sample_ids
        ]
        entity_comparisons[key] = paired_micro_f1_cluster_bootstrap(
            left_entity, right_entity, resamples=resamples
        )
        relation_comparisons[key] = paired_micro_f1_cluster_bootstrap(
            left_relation, right_relation, resamples=resamples
        )
    return OfflineComparativeResult(
        experiment_id=config.experiment_id,
        config_identity=canonical_identity(config.model_dump(mode="json")),
        common_gold_identity=common_gold_identity,
        common_population_identity=common_population_identity,
        condition_ids=tuple(required),
        frozen_configurations=frozen,
        method_selections=method_selections,
        threshold_selections=threshold_selections,
        policy_reports=policy_reports,
        entity_comparisons=entity_comparisons,
        relation_comparisons=relation_comparisons,
        status="COMPLETED",
        limitations=(
            "Synthetic evidence only; condition inputs are not owner-authorized scientific runs.",
            "Calibration and routing selection policies are proposed development policies.",
            "Paired bootstrap is descriptive for the synthetic parent population.",
        ),
    )


def export_comparative_artifacts(
    output_dir: str | Path,
    result: OfflineComparativeResult,
) -> OfflineComparativeManifest:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    payload = result.model_dump(mode="json")
    data = _canonical_bytes(payload)
    (root / "offline_comparative_result.json").write_bytes(data)
    manifest = OfflineComparativeManifest(
        experiment_id=result.experiment_id,
        result_identity=canonical_identity(payload),
        artifacts={"result": hashlib.sha256(data).hexdigest()},
    )
    (root / "offline_comparative_manifest.json").write_bytes(
        _canonical_bytes(manifest.model_dump(mode="json"))
    )
    return manifest


def verify_comparative_artifacts(output_dir: str | Path) -> OfflineComparativeManifest:
    root = Path(output_dir)
    manifest = OfflineComparativeManifest.model_validate_json(
        (root / "offline_comparative_manifest.json").read_text(encoding="utf-8")
    )
    result_path = root / "offline_comparative_result.json"
    if not result_path.is_file() or hashlib.sha256(
        result_path.read_bytes()
    ).hexdigest() != manifest.artifacts.get("result"):
        raise ExperimentReadinessError("comparative result artifact checksum mismatch")
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    result = OfflineComparativeResult.model_validate(payload)
    if (
        result.experiment_id != manifest.experiment_id
        or canonical_identity(payload) != manifest.result_identity
    ):
        raise ExperimentReadinessError("comparative result identity mismatch")
    return manifest


__all__ = [
    "EXPERIMENT_READINESS_VERSION",
    "R5_06_SOURCE_SCOPE_V1",
    "R5_07_SOURCE_SCOPE_V1",
    "R5_08_SOURCE_SCOPE_V1",
    "R5_OFFLINE_SOURCE_SCOPE_V1",
    "ExperimentCondition",
    "ExperimentMatrix",
    "ExperimentPopulation",
    "ExperimentReadinessError",
    "CalibrationMethodSelection",
    "RoutingThresholdCandidateResult",
    "RoutingThresholdSelection",
    "FrozenExperimentConfiguration",
    "OfflineConditionInput",
    "OfflineExtractionMetrics",
    "OfflineSamplePolicyEvidence",
    "OfflinePolicyReport",
    "OfflineComparativeResult",
    "OfflineComparativeManifest",
    "OfflineArtifactManifest",
    "OfflineSourceFileIdentity",
    "OfflineSourceSnapshot",
    "DependencyFileIdentity",
    "OfflineReproducibilityIdentity",
    "OfflineExperimentConfig",
    "OfflineExperimentResult",
    "canonical_identity",
    "capture_offline_source_snapshot",
    "capture_dependency_identity",
    "build_reproducibility_identity",
    "export_offline_artifacts",
    "run_offline_experiment",
    "verify_offline_artifacts",
    "verify_offline_source_snapshot",
    "verify_reproducibility_identity",
    "select_calibration_method",
    "select_routing_policy",
    "freeze_selected_configuration",
    "verify_frozen_configuration",
    "run_comparative_offline_experiment",
    "evaluate_frozen_condition",
    "export_comparative_artifacts",
    "verify_comparative_artifacts",
]
