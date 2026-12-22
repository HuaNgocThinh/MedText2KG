"""Offline confidence, calibration, and selective-prediction contracts for R5-06.

This module deliberately separates model-derived scores from calibrated
probabilities.  It never creates scores from text alone and never treats
ontology validity or retrieval similarity as a correctness probability.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from medtext2kg.validation.models import ValidationResult

CALIBRATION_CONTRACT_VERSION = "r5_06_confidence_calibration_v1"
CALIBRATION_IMPLEMENTATION_VERSION = "r5_06_calibration_v1"


class CalibrationError(ValueError):
    """Raised when confidence evidence cannot be used safely."""


class SignalStatus(StrEnum):
    AVAILABLE = "AVAILABLE"
    UNAVAILABLE = "UNAVAILABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class ScoreOrientation(StrEnum):
    HIGHER_IS_MORE_CONFIDENT = "HIGHER_IS_MORE_CONFIDENT"
    LOWER_IS_MORE_CONFIDENT = "LOWER_IS_MORE_CONFIDENT"


class CorrectnessTarget(StrEnum):
    ENTITY = "ENTITY"
    RELATION = "RELATION"
    GRAPH = "GRAPH"


class CalibrationMethod(StrEnum):
    PREVALENCE = "PREVALENCE"
    LOGISTIC = "LOGISTIC"


class PredictionOutcomeCategory(StrEnum):
    VALID = "valid"
    ONTOLOGY_INVALID = "ontology_invalid"
    PARSE_ERROR = "parse_error"
    GENERATION_ERROR = "generation_error"
    MISSING_PREDICTION = "missing_prediction"


class OntologySignalObservation(BaseModel):
    """Validation-derived signal; it is not a correctness label."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1)
    prediction_unit_id: str = Field(min_length=1)
    condition_id: str = Field(min_length=1)
    validator_identity: str = Field(min_length=1)
    graph_valid: bool | None = None
    violation_count: int | None = Field(default=None, ge=0)
    violation_codes: tuple[str, ...] = ()
    violation_severities: tuple[str, ...] = ()
    status: SignalStatus
    unavailable_reason: str | None = None

    @model_validator(mode="after")
    def validate_signal(self) -> "OntologySignalObservation":
        if self.status is SignalStatus.AVAILABLE:
            if self.graph_valid is None or self.violation_count is None:
                raise CalibrationError(
                    "available ontology signals require graph validity and counts"
                )
            if self.unavailable_reason is not None:
                raise CalibrationError(
                    "available ontology signals cannot have an unavailable reason"
                )
        elif not self.unavailable_reason:
            raise CalibrationError("unavailable ontology signals require a reason")
        return self


class RetrievalSignalObservation(BaseModel):
    """Retrieval evidence with explicit non-applicability for non-RAG conditions."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    sample_id: str = Field(min_length=1)
    prediction_unit_id: str = Field(min_length=1)
    condition_id: str = Field(min_length=1)
    retrieval_config_identity: str = Field(min_length=1)
    index_identity: str = Field(min_length=1)
    status: SignalStatus
    similarity_score: float | None = None
    candidate_rank: int | None = Field(default=None, ge=1)
    unavailable_reason: str | None = None

    @model_validator(mode="after")
    def validate_signal(self) -> "RetrievalSignalObservation":
        if self.status is SignalStatus.AVAILABLE:
            if self.similarity_score is None or not math.isfinite(self.similarity_score):
                raise CalibrationError("available retrieval signals require a finite similarity")
            if self.candidate_rank is None:
                raise CalibrationError("available retrieval signals require a candidate rank")
            if self.unavailable_reason is not None:
                raise CalibrationError(
                    "available retrieval signals cannot have an unavailable reason"
                )
        elif not self.unavailable_reason:
            raise CalibrationError("unavailable retrieval signals require a reason")
        return self


class TokenScoreEvidence(BaseModel):
    """Token-level evidence supplied by an explicitly instrumented generator."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    sample_id: str = Field(min_length=1)
    prediction_unit_id: str = Field(min_length=1)
    condition_id: str = Field(min_length=1)
    signal_id: str = "generated_token_log_probability_v1"
    prompt_token_count: int = Field(ge=0)
    generated_token_count: int = Field(ge=0)
    token_log_probabilities: tuple[float, ...] = ()
    include_special_tokens: bool = False
    include_eos: bool = False
    decoding_processed_distribution: bool = False
    status: SignalStatus = SignalStatus.AVAILABLE
    unavailable_reason: str | None = None

    @model_validator(mode="after")
    def validate_payload(self) -> "TokenScoreEvidence":
        if self.status is SignalStatus.AVAILABLE:
            if self.generated_token_count != len(self.token_log_probabilities):
                raise CalibrationError("generated_token_count must equal the supplied score count")
            if not self.token_log_probabilities:
                raise CalibrationError("available token evidence requires at least one score")
            if self.unavailable_reason is not None:
                raise CalibrationError("available token evidence cannot have an unavailable reason")
            if any(not math.isfinite(value) for value in self.token_log_probabilities):
                raise CalibrationError("token log probabilities must be finite")
        elif not self.unavailable_reason:
            raise CalibrationError("unavailable token evidence requires an explicit reason")
        return self


class TokenDistributionEvidence(BaseModel):
    """Optional per-token entropy evidence from an actual model distribution."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    sample_id: str = Field(min_length=1)
    prediction_unit_id: str = Field(min_length=1)
    condition_id: str = Field(min_length=1)
    token_entropies: tuple[float, ...] = ()
    status: SignalStatus = SignalStatus.AVAILABLE
    unavailable_reason: str | None = None

    @model_validator(mode="after")
    def validate_distribution(self) -> "TokenDistributionEvidence":
        if self.status is SignalStatus.AVAILABLE:
            if not self.token_entropies:
                raise CalibrationError("available distribution evidence requires token entropies")
            if any(value < 0 or not math.isfinite(value) for value in self.token_entropies):
                raise CalibrationError("token entropies must be finite and non-negative")
        elif not self.unavailable_reason:
            raise CalibrationError("unavailable distribution evidence requires a reason")
        return self


class TokenAlignment(BaseModel):
    """A proposed structured-unit to generated-token alignment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prediction_unit_id: str = Field(min_length=1)
    token_start: int = Field(ge=0)
    token_end: int = Field(gt=0)
    status: SignalStatus = SignalStatus.AVAILABLE
    ambiguity_reason: str | None = None

    @model_validator(mode="after")
    def validate_range(self) -> "TokenAlignment":
        if self.token_end <= self.token_start:
            raise CalibrationError("token alignment must be a non-empty half-open range")
        if self.status is SignalStatus.UNAVAILABLE and not self.ambiguity_reason:
            raise CalibrationError("unavailable alignment requires a reason")
        return self


class ConfidenceObservation(BaseModel):
    """One raw or calibrated observation for an emitted prediction unit."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    sample_id: str = Field(min_length=1)
    parent_id: str | None = None
    prediction_unit_id: str = Field(min_length=1)
    condition_id: str = Field(min_length=1)
    signal_id: str = Field(min_length=1)
    signal_version: str = Field(min_length=1)
    status: SignalStatus
    unavailable_reason: str | None = None
    raw_score: float | None = None
    score_orientation: ScoreOrientation = ScoreOrientation.HIGHER_IS_MORE_CONFIDENT
    correctness_target: CorrectnessTarget | None = None
    correctness_label: bool | None = None
    calibrated_probability: float | None = None
    calibration_artifact_id: str | None = None
    outcome: PredictionOutcomeCategory | None = None

    @model_validator(mode="after")
    def validate_observation(self) -> "ConfidenceObservation":
        if self.status is SignalStatus.AVAILABLE:
            if self.raw_score is None or not math.isfinite(self.raw_score):
                raise CalibrationError(
                    "available confidence observations require a finite raw score"
                )
            if self.unavailable_reason is not None:
                raise CalibrationError("available observations cannot have an unavailable reason")
        else:
            if self.raw_score is not None:
                raise CalibrationError("unavailable observations cannot carry a raw score")
            if not self.unavailable_reason:
                raise CalibrationError("unavailable observations require a reason")
        if self.calibrated_probability is not None:
            if (
                not math.isfinite(self.calibrated_probability)
                or not 0 <= self.calibrated_probability <= 1
            ):
                raise CalibrationError("calibrated_probability must be finite and in [0, 1]")
            if not self.calibration_artifact_id:
                raise CalibrationError("calibrated probabilities require an artifact identity")
        if self.correctness_label is not None and self.correctness_target is None:
            raise CalibrationError("a correctness label requires a correctness target")
        return self


class CorrectnessLabel(BaseModel):
    """A Gold-derived binary target with explicit applicability."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1)
    prediction_unit_id: str = Field(min_length=1)
    target: CorrectnessTarget
    applicable: bool
    label: bool | None = None
    reason: str | None = None
    gold_scope_id: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_label(self) -> "CorrectnessLabel":
        if self.applicable and self.label is None:
            raise CalibrationError("applicable correctness labels require True or False")
        if not self.applicable and self.label is not None:
            raise CalibrationError("inapplicable correctness labels cannot carry a value")
        if not self.applicable and not self.reason:
            raise CalibrationError("inapplicable correctness labels require a reason")
        return self


class ReliabilityBin(BaseModel):
    """One equal-width reliability bin."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int = Field(ge=0)
    lower: float = Field(ge=0, le=1)
    upper: float = Field(ge=0, le=1)
    count: int = Field(ge=0)
    mean_probability: float | None = Field(default=None, ge=0, le=1)
    observed_rate: float | None = Field(default=None, ge=0, le=1)
    absolute_gap: float | None = Field(default=None, ge=0, le=1)


class CalibrationMetrics(BaseModel):
    """Versioned calibration and discrimination metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    metric_id: Literal["r5_06_calibration_metrics_v1"] = "r5_06_calibration_metrics_v1"
    status: Literal["APPLICABLE", "NOT_APPLICABLE"]
    total_observations: int = Field(ge=0)
    signal_available_count: int = Field(ge=0)
    eligible_label_count: int = Field(ge=0)
    excluded_count: int = Field(ge=0)
    signal_coverage: float = Field(ge=0, le=1)
    correctness_label_coverage: float = Field(ge=0, le=1)
    ece: float | None = Field(default=None, ge=0, le=1)
    brier_score: float | None = Field(default=None, ge=0, le=1)
    negative_log_likelihood: float | None = Field(default=None, ge=0)
    observed_correctness_rate: float | None = Field(default=None, ge=0, le=1)
    mean_predicted_probability: float | None = Field(default=None, ge=0, le=1)
    auroc: float | None = Field(default=None, ge=0, le=1)
    auprc: float | None = Field(default=None, ge=0, le=1)
    reliability_bins: tuple[ReliabilityBin, ...] = ()
    bin_count: int = Field(default=10, ge=1, le=1000)
    notes: tuple[str, ...] = ()


class CalibrationArtifact(BaseModel):
    """Safe JSON calibrator artifact; no executable serialization is used."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    artifact_version: Literal["r5_06_calibration_artifact_v1"] = "r5_06_calibration_artifact_v1"
    artifact_id: str = Field(min_length=1)
    implementation_version: str = CALIBRATION_IMPLEMENTATION_VERSION
    method: CalibrationMethod
    signal_id: str = Field(min_length=1)
    signal_version: str = Field(min_length=1)
    condition_id: str = Field(min_length=1)
    correctness_target: CorrectnessTarget
    score_orientation: ScoreOrientation
    fitting_population_id: str = Field(min_length=1)
    fitting_sample_ids: tuple[str, ...] = ()
    fitting_status: Literal["FITTED", "SINGLE_CLASS", "NOT_FIT"]
    positive_count: int = Field(ge=0)
    negative_count: int = Field(ge=0)
    parameters: dict[str, float] = Field(default_factory=dict)
    notes: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_parameters(self) -> "CalibrationArtifact":
        if any(not math.isfinite(value) for value in self.parameters.values()):
            raise CalibrationError("calibrator parameters must be finite")
        if self.method is CalibrationMethod.PREVALENCE and "prevalence" not in self.parameters:
            raise CalibrationError("prevalence calibrators require a prevalence parameter")
        if self.method is CalibrationMethod.LOGISTIC and not {"intercept", "slope"}.issubset(
            self.parameters
        ):
            raise CalibrationError("logistic calibrators require intercept and slope")
        return self

    def apply(self, raw_score: float) -> float:
        if not math.isfinite(raw_score):
            raise CalibrationError("cannot calibrate a non-finite score")
        if self.method is CalibrationMethod.PREVALENCE:
            value = self.parameters["prevalence"]
        else:
            oriented = (
                raw_score
                if self.score_orientation is ScoreOrientation.HIGHER_IS_MORE_CONFIDENT
                else -raw_score
            )
            z = self.parameters["intercept"] + self.parameters["slope"] * oriented
            if z >= 0:
                exp_neg = math.exp(-z) if z < 745 else 0.0
                value = 1.0 / (1.0 + exp_neg)
            else:
                exp_pos = math.exp(z) if z > -745 else 0.0
                value = exp_pos / (1.0 + exp_pos)
        return min(1.0, max(0.0, value))


class PopulationRole(StrEnum):
    TRAINING = "training"
    DEVELOPMENT = "development"
    CALIBRATION_FIT = "calibration_fit"
    METHOD_SELECTION = "method_selection"
    ADAPTIVE_SELECTION = "adaptive_selection"
    INDEPENDENT_EVALUATION = "independent_evaluation"


class CalibrationPopulation(BaseModel):
    """A named population role used to prevent calibration/evaluation leakage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    population_id: str = Field(min_length=1)
    role: PopulationRole
    sample_ids: tuple[str, ...] = ()
    parent_ids: tuple[str, ...] = ()
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    lineage_status: Literal["VERIFIED", "UNKNOWN"] = "VERIFIED"
    source_text_available: bool = False

    @model_validator(mode="after")
    def validate_ids(self) -> "CalibrationPopulation":
        if len(self.sample_ids) != len(set(self.sample_ids)):
            raise CalibrationError("population sample IDs must be unique")
        if len(self.parent_ids) != len(set(self.parent_ids)):
            raise CalibrationError("population parent IDs must be unique")
        return self


class PopulationSeparationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["PASS", "BLOCKED"]
    populations: tuple[str, ...]
    sample_overlaps: tuple[tuple[str, str, tuple[str, ...]], ...] = ()
    parent_overlaps: tuple[tuple[str, str, tuple[str, ...]], ...] = ()
    unknown_lineage_pairs: tuple[tuple[str, str], ...] = ()
    issues: tuple[str, ...] = ()


class SelectivePoint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    accepted_count: int = Field(ge=0)
    rejected_count: int = Field(ge=0)
    coverage: float = Field(ge=0, le=1)
    selective_error_rate: float | None = Field(default=None, ge=0, le=1)
    threshold: float | None = Field(default=None, ge=0, le=1)


class SelectiveEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    metric_id: Literal["r5_06_selective_evaluation_v2"] = "r5_06_selective_evaluation_v2"
    status: Literal["APPLICABLE", "NOT_APPLICABLE"]
    total_observations: int = Field(ge=0)
    eligible_observations: int = Field(ge=0)
    excluded_observations: int = Field(ge=0)
    emitted_unit_coverage: float = Field(ge=0, le=1)
    sample_level_coverage: float | None = Field(default=None, ge=0, le=1)
    aurc: float | None = Field(default=None, ge=0, le=1)
    points: tuple[SelectivePoint, ...] = ()
    tie_policy: Literal["grouped_exact_probability_desc"] = "grouped_exact_probability_desc"
    integration_policy: Literal["trapezoid_from_zero_risk"] = "trapezoid_from_zero_risk"
    notes: tuple[str, ...] = ()


def _digest(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _artifact_identity_payload(
    *,
    method: CalibrationMethod,
    signal_id: str,
    signal_version: str,
    condition_id: str,
    correctness_target: CorrectnessTarget,
    score_orientation: ScoreOrientation,
    fitting_population_id: str,
    fitting_sample_ids: Sequence[str],
    parameters: dict[str, float],
) -> dict[str, Any]:
    """Return the immutable, non-self-referential calibrator identity payload."""

    return {
        "implementation_version": CALIBRATION_IMPLEMENTATION_VERSION,
        "method": method,
        "signal_id": signal_id,
        "signal_version": signal_version,
        "condition_id": condition_id,
        "target": correctness_target,
        "score_orientation": score_orientation,
        "population": fitting_population_id,
        "fitting_sample_ids": tuple(sorted(fitting_sample_ids)),
        "parameters": parameters,
    }


def verify_calibration_artifact_identity(artifact: CalibrationArtifact) -> bool:
    """Verify a JSON calibrator's ID before it is applied to any observation."""

    expected = _digest(
        _artifact_identity_payload(
            method=artifact.method,
            signal_id=artifact.signal_id,
            signal_version=artifact.signal_version,
            condition_id=artifact.condition_id,
            correctness_target=artifact.correctness_target,
            score_orientation=artifact.score_orientation,
            fitting_population_id=artifact.fitting_population_id,
            fitting_sample_ids=artifact.fitting_sample_ids,
            parameters=artifact.parameters,
        )
    )
    if expected != artifact.artifact_id:
        raise CalibrationError("calibration artifact identity mismatch")
    return True


def sequence_score_observation(evidence: TokenScoreEvidence) -> ConfidenceObservation:
    """Derive uncalibrated sequence-level signals from supplied token evidence."""

    if evidence.status is not SignalStatus.AVAILABLE:
        return ConfidenceObservation(
            sample_id=evidence.sample_id,
            prediction_unit_id=evidence.prediction_unit_id,
            condition_id=evidence.condition_id,
            signal_id=evidence.signal_id,
            signal_version="v1",
            status=evidence.status,
            unavailable_reason=evidence.unavailable_reason,
        )
    return ConfidenceObservation(
        sample_id=evidence.sample_id,
        prediction_unit_id=evidence.prediction_unit_id,
        condition_id=evidence.condition_id,
        signal_id="mean_generated_token_log_probability",
        signal_version="v1",
        status=SignalStatus.AVAILABLE,
        raw_score=sum(evidence.token_log_probabilities) / len(evidence.token_log_probabilities),
    )


def collect_token_score_evidence(
    *,
    sample_id: str,
    prediction_unit_id: str,
    condition_id: str,
    prompt_token_count: int,
    generated_token_ids: Sequence[int],
    generated_score_vectors: Sequence[Sequence[float]] | None,
    include_special_tokens: bool = False,
    include_eos: bool = False,
    decoding_processed_distribution: bool = False,
) -> TokenScoreEvidence:
    """Collect scores only from supplied generation distributions.

    This adapter is intentionally framework-neutral: callers may pass scores
    emitted by a Transformers ``generate(..., output_scores=True)`` call or a
    deterministic fixture.  No scores are reconstructed when distributions are
    absent, and the returned evidence records whether decoding processors were
    applied by the runtime.
    """

    if generated_score_vectors is None:
        return TokenScoreEvidence(
            sample_id=sample_id,
            prediction_unit_id=prediction_unit_id,
            condition_id=condition_id,
            prompt_token_count=prompt_token_count,
            generated_token_count=0,
            include_special_tokens=include_special_tokens,
            include_eos=include_eos,
            decoding_processed_distribution=decoding_processed_distribution,
            status=SignalStatus.UNAVAILABLE,
            unavailable_reason="generation_runtime_did_not_emit_score_distributions",
        )
    if len(generated_token_ids) != len(generated_score_vectors):
        raise CalibrationError("token IDs and score vectors must have equal lengths")
    log_probabilities: list[float] = []
    for token_id, vector in zip(generated_token_ids, generated_score_vectors, strict=True):
        if token_id < 0 or token_id >= len(vector):
            raise CalibrationError("generated token ID is outside its score vector")
        if not vector or any(math.isnan(value) or value == math.inf for value in vector):
            raise CalibrationError(
                "generation score vectors must be non-empty and cannot contain NaN "
                "or positive infinity"
            )
        if all(value == -math.inf for value in vector) or vector[token_id] == -math.inf:
            raise CalibrationError("generation score vector has no finite selected-token support")
        maximum = max(vector)
        log_normalizer = maximum + math.log(sum(math.exp(value - maximum) for value in vector))
        log_probabilities.append(float(vector[token_id] - log_normalizer))
    if not log_probabilities:
        return TokenScoreEvidence(
            sample_id=sample_id,
            prediction_unit_id=prediction_unit_id,
            condition_id=condition_id,
            prompt_token_count=prompt_token_count,
            generated_token_count=0,
            include_special_tokens=include_special_tokens,
            include_eos=include_eos,
            decoding_processed_distribution=decoding_processed_distribution,
            status=SignalStatus.UNAVAILABLE,
            unavailable_reason="generation_runtime_emitted_no_generated_tokens",
        )
    return TokenScoreEvidence(
        sample_id=sample_id,
        prediction_unit_id=prediction_unit_id,
        condition_id=condition_id,
        prompt_token_count=prompt_token_count,
        generated_token_count=len(log_probabilities),
        token_log_probabilities=tuple(log_probabilities),
        include_special_tokens=include_special_tokens,
        include_eos=include_eos,
        decoding_processed_distribution=decoding_processed_distribution,
    )


def ontology_signal_observation(
    *,
    sample_id: str,
    prediction_unit_id: str,
    condition_id: str,
    validator_identity: str,
    validation: ValidationResult | None,
) -> OntologySignalObservation:
    """Convert an actual validator result into non-probabilistic diagnostics."""

    if validation is None:
        return OntologySignalObservation(
            sample_id=sample_id,
            prediction_unit_id=prediction_unit_id,
            condition_id=condition_id,
            validator_identity=validator_identity,
            status=SignalStatus.UNAVAILABLE,
            unavailable_reason="validation_result_unavailable",
        )
    return OntologySignalObservation(
        sample_id=sample_id,
        prediction_unit_id=prediction_unit_id,
        condition_id=condition_id,
        validator_identity=validator_identity,
        graph_valid=validation.is_valid,
        violation_count=len(validation.errors),
        violation_codes=tuple(error.code for error in validation.errors),
        violation_severities=tuple(error.severity.value for error in validation.errors),
        status=SignalStatus.AVAILABLE,
    )


def token_nll_observation(evidence: TokenScoreEvidence) -> ConfidenceObservation:
    """Derive mean generated-token NLL as a lower-is-more-confident score."""

    observation = sequence_score_observation(evidence)
    if observation.status is not SignalStatus.AVAILABLE:
        return observation.model_copy(
            update={
                "signal_id": "mean_generated_token_negative_log_likelihood",
                "score_orientation": ScoreOrientation.LOWER_IS_MORE_CONFIDENT,
            }
        )
    return observation.model_copy(
        update={
            "signal_id": "mean_generated_token_negative_log_likelihood",
            "score_orientation": ScoreOrientation.LOWER_IS_MORE_CONFIDENT,
            "raw_score": -observation.raw_score,
        }
    )


def token_min_score_observation(evidence: TokenScoreEvidence) -> ConfidenceObservation:
    """Return the minimum generated-token log probability when supplied."""

    observation = sequence_score_observation(evidence)
    return observation.model_copy(
        update={
            "signal_id": "minimum_generated_token_log_probability",
            "raw_score": (
                min(evidence.token_log_probabilities)
                if evidence.status is SignalStatus.AVAILABLE
                else None
            ),
        }
    )


def token_quantile_score_observation(
    evidence: TokenScoreEvidence,
    *,
    quantile: float = 0.1,
) -> ConfidenceObservation:
    """Return a deterministic lower-quantile generated-token log probability."""

    if not 0 <= quantile <= 1:
        raise CalibrationError("quantile must be in [0, 1]")
    observation = sequence_score_observation(evidence)
    if evidence.status is not SignalStatus.AVAILABLE:
        return observation.model_copy(update={"signal_id": "token_log_probability_quantile"})
    values = sorted(evidence.token_log_probabilities)
    position = quantile * (len(values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    value = (
        values[lower]
        if lower == upper
        else values[lower] + (values[upper] - values[lower]) * (position - lower)
    )
    return observation.model_copy(
        update={"signal_id": f"token_log_probability_quantile_{quantile:g}", "raw_score": value}
    )


def token_entropy_observation(evidence: TokenDistributionEvidence) -> ConfidenceObservation:
    """Return mean entropy as a lower-is-more-confident raw diagnostic."""

    kwargs = {
        "sample_id": evidence.sample_id,
        "prediction_unit_id": evidence.prediction_unit_id,
        "condition_id": evidence.condition_id,
        "signal_id": "mean_generated_token_entropy",
        "signal_version": "v1",
        "score_orientation": ScoreOrientation.LOWER_IS_MORE_CONFIDENT,
    }
    if evidence.status is not SignalStatus.AVAILABLE:
        return ConfidenceObservation(
            **kwargs,
            status=evidence.status,
            unavailable_reason=evidence.unavailable_reason,
        )
    return ConfidenceObservation(
        **kwargs,
        status=SignalStatus.AVAILABLE,
        raw_score=sum(evidence.token_entropies) / len(evidence.token_entropies),
    )


def attribute_token_scores(
    evidence: TokenScoreEvidence,
    alignment: TokenAlignment | None,
) -> ConfidenceObservation:
    """Attribute token scores only when an explicit unambiguous alignment exists."""

    base = dict(
        sample_id=evidence.sample_id,
        prediction_unit_id=alignment.prediction_unit_id
        if alignment
        else evidence.prediction_unit_id,
        condition_id=evidence.condition_id,
        signal_id="unit_mean_generated_token_log_probability",
        signal_version="v1",
        score_orientation=ScoreOrientation.HIGHER_IS_MORE_CONFIDENT,
    )
    if evidence.status is not SignalStatus.AVAILABLE:
        return ConfidenceObservation(
            **base,
            status=evidence.status,
            unavailable_reason=evidence.unavailable_reason,
        )
    if alignment is None or alignment.status is not SignalStatus.AVAILABLE:
        return ConfidenceObservation(
            **base,
            status=SignalStatus.UNAVAILABLE,
            unavailable_reason=(
                alignment.ambiguity_reason if alignment else "alignment_unavailable"
            ),
        )
    if alignment.token_end > len(evidence.token_log_probabilities):
        return ConfidenceObservation(
            **base,
            status=SignalStatus.UNAVAILABLE,
            unavailable_reason="alignment_exceeds_available_token_scores",
        )
    values = evidence.token_log_probabilities[alignment.token_start : alignment.token_end]
    if not values:
        return ConfidenceObservation(
            **base,
            status=SignalStatus.UNAVAILABLE,
            unavailable_reason="empty_token_alignment",
        )
    return ConfidenceObservation(
        **base, status=SignalStatus.AVAILABLE, raw_score=sum(values) / len(values)
    )


def _eligible_observations(
    observations: Iterable[ConfidenceObservation],
) -> list[ConfidenceObservation]:
    return [
        observation
        for observation in observations
        if observation.status is SignalStatus.AVAILABLE
        and observation.calibrated_probability is not None
        and observation.correctness_label is not None
    ]


def _auc_roc(labels: Sequence[bool], scores: Sequence[float]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    ordering = sorted(range(len(scores)), key=lambda index: scores[index])
    rank_sum = 0.0
    index = 0
    while index < len(ordering):
        end = index + 1
        while end < len(ordering) and scores[ordering[end]] == scores[ordering[index]]:
            end += 1
        average_rank = (index + 1 + end) / 2
        rank_sum += average_rank * sum(labels[position] for position in ordering[index:end])
        index = end
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _auc_pr(labels: Sequence[bool], scores: Sequence[float]) -> float | None:
    positives = sum(labels)
    if positives == 0:
        return None
    order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    tp = fp = 0
    previous_recall = 0.0
    area = 0.0
    for index in order:
        if labels[index]:
            tp += 1
        else:
            fp += 1
        recall = tp / positives
        precision = tp / (tp + fp)
        area += (recall - previous_recall) * precision
        previous_recall = recall
    return area


def calculate_calibration_metrics(
    observations: Iterable[ConfidenceObservation],
    *,
    bins: int = 10,
) -> CalibrationMetrics:
    """Calculate ECE/Brier/NLL without treating missing evidence as zero."""

    if not 1 <= bins <= 1000:
        raise CalibrationError("bins must be between 1 and 1000")
    rows = list(observations)
    available = [row for row in rows if row.status is SignalStatus.AVAILABLE]
    eligible = _eligible_observations(rows)
    artifact_ids = {
        row.calibration_artifact_id for row in eligible if row.calibration_artifact_id is not None
    }
    if len(artifact_ids) > 1:
        raise CalibrationError("calibration metrics cannot mix artifact identities")
    excluded = len(rows) - len(eligible)
    signal_coverage = len(available) / len(rows) if rows else 0.0
    label_coverage = len(eligible) / len(available) if available else 0.0
    if not eligible:
        return CalibrationMetrics(
            status="NOT_APPLICABLE",
            total_observations=len(rows),
            signal_available_count=len(available),
            eligible_label_count=0,
            excluded_count=excluded,
            signal_coverage=signal_coverage,
            correctness_label_coverage=label_coverage,
            bin_count=bins,
            notes=(
                "No observations have both calibrated probability and applicable Gold correctness.",
            ),
        )
    probabilities = [float(row.calibrated_probability) for row in eligible]
    labels = [bool(row.correctness_label) for row in eligible]
    reliability: list[ReliabilityBin] = []
    ece = 0.0
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        selected = [
            position
            for position, probability in enumerate(probabilities)
            if lower <= probability <= upper and (probability < upper or index == bins - 1)
        ]
        if selected:
            mean_probability = sum(probabilities[pos] for pos in selected) / len(selected)
            observed_rate = sum(labels[pos] for pos in selected) / len(selected)
            gap = abs(mean_probability - observed_rate)
            ece += len(selected) / len(eligible) * gap
            reliability.append(
                ReliabilityBin(
                    index=index,
                    lower=lower,
                    upper=upper,
                    count=len(selected),
                    mean_probability=mean_probability,
                    observed_rate=observed_rate,
                    absolute_gap=gap,
                )
            )
        else:
            reliability.append(ReliabilityBin(index=index, lower=lower, upper=upper, count=0))
    clipped = [min(1 - 1e-15, max(1e-15, probability)) for probability in probabilities]
    nll = -sum(
        label * math.log(probability) + (1 - label) * math.log(1 - probability)
        for label, probability in zip(labels, clipped, strict=True)
    ) / len(labels)
    return CalibrationMetrics(
        status="APPLICABLE",
        total_observations=len(rows),
        signal_available_count=len(available),
        eligible_label_count=len(eligible),
        excluded_count=excluded,
        signal_coverage=signal_coverage,
        correctness_label_coverage=label_coverage,
        ece=ece,
        brier_score=sum(
            (probability - label) ** 2
            for probability, label in zip(probabilities, labels, strict=True)
        )
        / len(labels),
        negative_log_likelihood=nll,
        observed_correctness_rate=sum(labels) / len(labels),
        mean_predicted_probability=sum(probabilities) / len(probabilities),
        auroc=_auc_roc(labels, probabilities),
        auprc=_auc_pr(labels, probabilities),
        reliability_bins=tuple(reliability),
        bin_count=bins,
        notes=(
            "ECE uses equal-width bins with the upper boundary included only in the final bin.",
            "NLL clips probabilities to [1e-15, 1-1e-15] for numerical safety.",
        ),
    )


def _fit_rows(
    observations: Iterable[ConfidenceObservation],
    *,
    signal_id: str,
    signal_version: str,
    condition_id: str,
    correctness_target: CorrectnessTarget,
) -> list[ConfidenceObservation]:
    rows = [
        row
        for row in observations
        if row.status is SignalStatus.AVAILABLE
        and row.raw_score is not None
        and row.correctness_label is not None
    ]
    if any(
        row.signal_id != signal_id
        or row.signal_version != signal_version
        or row.condition_id != condition_id
        or row.correctness_target is not correctness_target
        for row in rows
    ):
        raise CalibrationError("calibration fitting population contains incompatible identities")
    if not rows:
        raise CalibrationError("calibration fitting requires applicable labeled observations")
    return rows


def fit_prevalence_calibrator(
    observations: Iterable[ConfidenceObservation],
    *,
    fitting_population_id: str,
    signal_id: str,
    signal_version: str,
    condition_id: str,
    correctness_target: CorrectnessTarget,
    score_orientation: ScoreOrientation = ScoreOrientation.HIGHER_IS_MORE_CONFIDENT,
) -> CalibrationArtifact:
    rows = _fit_rows(
        observations,
        signal_id=signal_id,
        signal_version=signal_version,
        condition_id=condition_id,
        correctness_target=correctness_target,
    )
    positive = sum(bool(row.correctness_label) for row in rows)
    negative = len(rows) - positive
    prevalence = positive / len(rows)
    status = "FITTED" if positive and negative else "SINGLE_CLASS"
    fitting_sample_ids = tuple(sorted(row.sample_id for row in rows))
    artifact_id = _digest(
        _artifact_identity_payload(
            method=CalibrationMethod.PREVALENCE,
            signal_id=signal_id,
            signal_version=signal_version,
            condition_id=condition_id,
            correctness_target=correctness_target,
            score_orientation=score_orientation,
            fitting_population_id=fitting_population_id,
            fitting_sample_ids=fitting_sample_ids,
            parameters={"prevalence": prevalence},
        )
    )
    return CalibrationArtifact(
        artifact_id=artifact_id,
        method=CalibrationMethod.PREVALENCE,
        signal_id=signal_id,
        signal_version=signal_version,
        condition_id=condition_id,
        correctness_target=correctness_target,
        score_orientation=score_orientation,
        fitting_population_id=fitting_population_id,
        fitting_sample_ids=fitting_sample_ids,
        fitting_status=status,
        positive_count=positive,
        negative_count=negative,
        parameters={"prevalence": prevalence},
        notes=("A single-class fitting population is retained as descriptive only.",)
        if status == "SINGLE_CLASS"
        else (),
    )


def fit_logistic_calibrator(
    observations: Iterable[ConfidenceObservation],
    *,
    fitting_population_id: str,
    signal_id: str,
    signal_version: str,
    condition_id: str,
    correctness_target: CorrectnessTarget,
    score_orientation: ScoreOrientation = ScoreOrientation.HIGHER_IS_MORE_CONFIDENT,
    max_iterations: int = 1000,
    regularization: float = 1e-2,
) -> CalibrationArtifact:
    if max_iterations <= 0:
        raise CalibrationError("max_iterations must be positive")
    if not math.isfinite(regularization) or regularization < 0:
        raise CalibrationError("regularization must be a finite non-negative value")
    rows = _fit_rows(
        observations,
        signal_id=signal_id,
        signal_version=signal_version,
        condition_id=condition_id,
        correctness_target=correctness_target,
    )
    positive = sum(bool(row.correctness_label) for row in rows)
    negative = len(rows) - positive
    oriented = [
        row.raw_score
        if score_orientation is ScoreOrientation.HIGHER_IS_MORE_CONFIDENT
        else -row.raw_score
        for row in rows
    ]
    if not positive or not negative:
        raise CalibrationError("logistic calibration requires both correctness classes")
    if len(set(oriented)) < 2:
        raise CalibrationError("logistic calibration requires non-constant scores")
    prevalence = positive / len(rows)
    intercept = math.log(prevalence / (1 - prevalence))
    slope = 0.0
    converged = False
    for _ in range(max_iterations):
        probabilities = [
            1 / (1 + math.exp(-max(-40.0, min(40.0, intercept + slope * value))))
            for value in oriented
        ]
        g0 = sum(
            probability - bool(row.correctness_label)
            for probability, row in zip(probabilities, rows, strict=True)
        )
        g1 = sum(
            (probability - bool(row.correctness_label)) * value
            for probability, row, value in zip(probabilities, rows, oriented, strict=True)
        )
        # A small deterministic slope penalty prevents complete separation from
        # producing an unbounded Newton trajectory.  The intercept remains
        # unregularized so the empirical prevalence remains the anchor point.
        g1 += regularization * slope
        h00 = sum(probability * (1 - probability) for probability in probabilities) + 1e-6
        h01 = sum(
            probability * (1 - probability) * value
            for probability, value in zip(probabilities, oriented, strict=True)
        )
        h11 = (
            sum(
                probability * (1 - probability) * value * value
                for probability, value in zip(probabilities, oriented, strict=True)
            )
            + 1e-6
        )
        h11 += regularization
        determinant = h00 * h11 - h01 * h01
        if not math.isfinite(determinant) or abs(determinant) < 1e-12:
            raise CalibrationError("logistic calibration Hessian is not identifiable")
        delta_intercept = (h11 * g0 - h01 * g1) / determinant
        delta_slope = (-h01 * g0 + h00 * g1) / determinant
        intercept -= delta_intercept
        slope -= delta_slope
        if abs(delta_intercept) + abs(delta_slope) < 1e-10:
            converged = True
            break
    if not converged:
        raise CalibrationError("logistic calibration did not converge within max_iterations")
    if not math.isfinite(intercept) or not math.isfinite(slope):
        raise CalibrationError("logistic calibration did not converge to finite parameters")
    parameters = {
        "intercept": intercept,
        "slope": slope,
        "regularization": regularization,
    }
    fitting_sample_ids = tuple(sorted(row.sample_id for row in rows))
    artifact_id = _digest(
        _artifact_identity_payload(
            method=CalibrationMethod.LOGISTIC,
            signal_id=signal_id,
            signal_version=signal_version,
            condition_id=condition_id,
            correctness_target=correctness_target,
            score_orientation=score_orientation,
            fitting_population_id=fitting_population_id,
            fitting_sample_ids=fitting_sample_ids,
            parameters=parameters,
        )
    )
    return CalibrationArtifact(
        artifact_id=artifact_id,
        method=CalibrationMethod.LOGISTIC,
        signal_id=signal_id,
        signal_version=signal_version,
        condition_id=condition_id,
        correctness_target=correctness_target,
        score_orientation=score_orientation,
        fitting_population_id=fitting_population_id,
        fitting_sample_ids=fitting_sample_ids,
        fitting_status="FITTED",
        positive_count=positive,
        negative_count=negative,
        parameters=parameters,
    )


def apply_calibrator(
    artifact: CalibrationArtifact,
    observations: Iterable[ConfidenceObservation],
) -> tuple[ConfidenceObservation, ...]:
    verify_calibration_artifact_identity(artifact)
    result: list[ConfidenceObservation] = []
    for observation in observations:
        if observation.status is not SignalStatus.AVAILABLE:
            result.append(observation)
            continue
        if (
            observation.signal_id != artifact.signal_id
            or observation.signal_version != artifact.signal_version
            or observation.condition_id != artifact.condition_id
        ):
            raise CalibrationError("calibrator and observation identities are incompatible")
        if (
            observation.correctness_target is not None
            and observation.correctness_target is not artifact.correctness_target
        ):
            raise CalibrationError("calibrator and observation targets are incompatible")
        if observation.raw_score is None:
            raise CalibrationError("available observations require raw scores before calibration")
        result.append(
            observation.model_copy(
                update={
                    "calibrated_probability": artifact.apply(observation.raw_score),
                    "calibration_artifact_id": artifact.artifact_id,
                }
            )
        )
    return tuple(result)


def graph_correctness_label_from_scientific_sample(
    sample_score: Any,
    *,
    gold_scope_id: str,
) -> CorrectnessLabel:
    """Derive a graph-level label from an R5-05 per-sample score.

    Entity- and relation-unit labels require the scorer's explicit one-to-one
    alignment evidence; aggregate TP/FP/FN counts alone are intentionally not
    expanded into duplicated unit probabilities.  Operational failures remain
    incorrect for an applicable Gold graph, while unavailable/partial Gold is
    excluded explicitly.
    """

    if not getattr(sample_score, "gold_applicable", False):
        return CorrectnessLabel(
            sample_id=sample_score.sample_id,
            prediction_unit_id=f"graph:{sample_score.sample_id}",
            target=CorrectnessTarget.GRAPH,
            applicable=False,
            reason="gold_scope_not_applicable_or_not_exhaustive",
            gold_scope_id=gold_scope_id,
        )
    raw_outcome = getattr(sample_score, "outcome", "")
    outcome = getattr(raw_outcome, "value", str(raw_outcome))
    operational_failure = outcome in {
        "generation_error",
        "malformed_json",
        "schema_failure",
        "missing_prediction",
    }
    entity_counts = sample_score.entity_end_to_end_counts
    relation_counts = sample_score.relation_end_to_end_counts
    label = not operational_failure and all(
        counts.fp == 0 and counts.fn == 0 for counts in (entity_counts, relation_counts)
    )
    return CorrectnessLabel(
        sample_id=sample_score.sample_id,
        prediction_unit_id=f"graph:{sample_score.sample_id}",
        target=CorrectnessTarget.GRAPH,
        applicable=True,
        label=label,
        gold_scope_id=gold_scope_id,
    )


def validate_population_separation(
    populations: Sequence[CalibrationPopulation],
) -> PopulationSeparationReport:
    issues: list[str] = []
    sample_overlaps: list[tuple[str, str, tuple[str, ...]]] = []
    parent_overlaps: list[tuple[str, str, tuple[str, ...]]] = []
    unknown_lineage_pairs: list[tuple[str, str]] = []
    for left_index, left in enumerate(populations):
        for right in populations[left_index + 1 :]:
            shared_samples = tuple(sorted(set(left.sample_ids) & set(right.sample_ids)))
            if shared_samples:
                sample_overlaps.append((left.population_id, right.population_id, shared_samples))
                issues.append("sample IDs overlap between population roles")
            if left.lineage_status == "UNKNOWN" or right.lineage_status == "UNKNOWN":
                unknown_lineage_pairs.append((left.population_id, right.population_id))
                issues.append("parent lineage is unknown for at least one population pair")
            shared_parents = tuple(sorted(set(left.parent_ids) & set(right.parent_ids)))
            if shared_parents:
                parent_overlaps.append((left.population_id, right.population_id, shared_parents))
                issues.append("parent identities overlap between population roles")
    final_ids = {
        population.population_id
        for population in populations
        if population.role is PopulationRole.INDEPENDENT_EVALUATION
    }
    for population in populations:
        if (
            population.role
            in {
                PopulationRole.CALIBRATION_FIT,
                PopulationRole.METHOD_SELECTION,
                PopulationRole.ADAPTIVE_SELECTION,
            }
            and population.population_id in final_ids
        ):
            issues.append("independent evaluation population was reused for fitting or selection")
    return PopulationSeparationReport(
        status="PASS" if not issues else "BLOCKED",
        populations=tuple(population.population_id for population in populations),
        sample_overlaps=tuple(sample_overlaps),
        parent_overlaps=tuple(parent_overlaps),
        unknown_lineage_pairs=tuple(unknown_lineage_pairs),
        issues=tuple(dict.fromkeys(issues)),
    )


def evaluate_selective_prediction(
    observations: Iterable[ConfidenceObservation],
) -> SelectiveEvaluation:
    rows = list(observations)
    available = [
        row
        for row in rows
        if row.status is SignalStatus.AVAILABLE
        and row.calibrated_probability is not None
        and row.correctness_label is not None
    ]
    if not available:
        return SelectiveEvaluation(
            status="NOT_APPLICABLE",
            total_observations=len(rows),
            eligible_observations=0,
            excluded_observations=len(rows),
            emitted_unit_coverage=0.0,
            notes=("No labeled calibrated units are available.",),
        )
    ordered = sorted(available, key=lambda row: -float(row.calibrated_probability))
    points: list[SelectivePoint] = []
    errors = 0
    index = 0
    while index < len(ordered):
        probability = ordered[index].calibrated_probability
        end = index + 1
        while end < len(ordered) and ordered[end].calibrated_probability == probability:
            end += 1
        errors += sum(not bool(row.correctness_label) for row in ordered[index:end])
        accepted_count = end
        points.append(
            SelectivePoint(
                accepted_count=accepted_count,
                rejected_count=len(ordered) - accepted_count,
                coverage=accepted_count / len(ordered),
                selective_error_rate=errors / accepted_count,
                threshold=probability,
            )
        )
        index = end
    # The documented convention uses an explicit zero-risk origin at zero
    # coverage, then trapezoidal integration over attainable grouped prefixes.
    aurc = 0.0
    previous_coverage = 0.0
    previous_risk = 0.0
    for point in points:
        risk = point.selective_error_rate or 0.0
        aurc += (point.coverage - previous_coverage) * (risk + previous_risk) / 2
        previous_coverage = point.coverage
        previous_risk = risk
    return SelectiveEvaluation(
        status="APPLICABLE",
        total_observations=len(rows),
        eligible_observations=len(available),
        excluded_observations=len(rows) - len(available),
        emitted_unit_coverage=len(available) / len(rows) if rows else 0.0,
        sample_level_coverage=(
            len({row.sample_id for row in available}) / len({row.sample_id for row in rows})
            if rows
            else 0.0
        ),
        aurc=aurc,
        points=tuple(points),
    )


__all__ = [
    "CALIBRATION_CONTRACT_VERSION",
    "CALIBRATION_IMPLEMENTATION_VERSION",
    "CalibrationArtifact",
    "CalibrationError",
    "CalibrationMethod",
    "CalibrationMetrics",
    "CalibrationPopulation",
    "ConfidenceObservation",
    "CorrectnessLabel",
    "CorrectnessTarget",
    "PopulationRole",
    "PopulationSeparationReport",
    "ReliabilityBin",
    "ScoreOrientation",
    "SelectiveEvaluation",
    "SelectivePoint",
    "SignalStatus",
    "TokenAlignment",
    "TokenDistributionEvidence",
    "TokenScoreEvidence",
    "apply_calibrator",
    "attribute_token_scores",
    "calculate_calibration_metrics",
    "collect_token_score_evidence",
    "evaluate_selective_prediction",
    "fit_logistic_calibrator",
    "fit_prevalence_calibrator",
    "graph_correctness_label_from_scientific_sample",
    "ontology_signal_observation",
    "sequence_score_observation",
    "token_entropy_observation",
    "token_min_score_observation",
    "token_nll_observation",
    "token_quantile_score_observation",
    "verify_calibration_artifact_identity",
    "validate_population_separation",
]
