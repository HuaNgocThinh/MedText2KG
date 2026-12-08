"""Offline adaptive-validation routing and conservative deterministic repair.

Routing is Gold-free and always validates structure/ontology before accepting a
graph.  Repairs are derived artifacts: the original prediction is never
mutated or overwritten, and unsupported semantic invention is never attempted.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from medtext2kg.validation.models import ValidationResult
from medtext2kg.validation.ontology_validator import OntologyValidator

ADAPTIVE_VALIDATION_CONTRACT_VERSION = "r5_07_adaptive_validation_v1"


class AdaptiveValidationError(ValueError):
    """Raised when a routing or repair contract is not safe to apply."""


class RoutingDecision(StrEnum):
    ACCEPT = "ACCEPT"
    CHECK = "CHECK"
    REPAIR = "REPAIR"
    ABSTAIN = "ABSTAIN"
    ESCALATE = "ESCALATE"


class AdaptivePredictionStatus(StrEnum):
    VALID = "valid"
    ONTOLOGY_INVALID = "ontology_invalid"
    PARSE_ERROR = "parse_error"
    GENERATION_ERROR = "generation_error"
    MISSING_PREDICTION = "missing_prediction"


class RepairOutcome(StrEnum):
    NOT_ATTEMPTED = "NOT_ATTEMPTED"
    REPAIRED = "REPAIRED"
    UNRESOLVED = "UNRESOLVED"
    FAILED_REVALIDATION = "FAILED_REVALIDATION"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"


class AdaptivePrediction(BaseModel):
    """Prediction input to routing; it contains no Gold correctness label."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    prediction_id: str = Field(min_length=1)
    sample_id: str = Field(min_length=1)
    condition_id: str = Field(min_length=1)
    status: AdaptivePredictionStatus
    graph: GraphIR | None = None
    validation: ValidationResult | None = None
    calibrated_probability: float | None = Field(default=None, ge=0, le=1)
    confidence_observation_id: str | None = None
    calibration_artifact_id: str | None = None
    evidence_available: bool = False
    structural_valid: bool = True
    provenance_verified: bool = True
    operational_latency_ms: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_payload(self) -> "AdaptivePrediction":
        failed = {
            AdaptivePredictionStatus.GENERATION_ERROR,
            AdaptivePredictionStatus.PARSE_ERROR,
            AdaptivePredictionStatus.MISSING_PREDICTION,
        }
        if self.status in failed and (self.graph is not None or self.validation is not None):
            raise AdaptiveValidationError("operational failures cannot carry a parsed graph")
        if self.status is AdaptivePredictionStatus.ONTOLOGY_INVALID:
            if self.graph is None or self.validation is None or self.validation.is_valid:
                raise AdaptiveValidationError(
                    "ontology_invalid requires a failed validation result"
                )
        if self.status is AdaptivePredictionStatus.VALID:
            if self.graph is None or self.validation is None or not self.validation.is_valid:
                raise AdaptiveValidationError("valid predictions require a validated graph")
        if self.calibrated_probability is not None and not self.calibration_artifact_id:
            raise AdaptiveValidationError("calibrated probabilities require an artifact identity")
        return self


class AdaptiveRoutingPolicy(BaseModel):
    """Predeclared policy with mandatory validation and explicit fallbacks."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    policy_id: str = Field(min_length=1)
    policy_version: str = "v1"
    accept_threshold: float = Field(ge=0, le=1)
    check_threshold: float = Field(ge=0, le=1)
    missing_confidence_decision: RoutingDecision = RoutingDecision.CHECK
    invalid_graph_decision: RoutingDecision = RoutingDecision.REPAIR
    require_evidence: bool = True
    require_provenance: bool = True
    repair_enabled: bool = True
    max_repair_attempts: int = Field(default=1, ge=0, le=10)
    repair_budget: int = Field(default=1, ge=0, le=10)
    fallback_when_calibrator_incompatible: RoutingDecision = RoutingDecision.CHECK

    @model_validator(mode="after")
    def validate_thresholds(self) -> "AdaptiveRoutingPolicy":
        if self.check_threshold > self.accept_threshold:
            raise AdaptiveValidationError("check_threshold cannot exceed accept_threshold")
        if self.missing_confidence_decision is RoutingDecision.ACCEPT:
            raise AdaptiveValidationError("missing confidence cannot fall back to ACCEPT")
        if self.fallback_when_calibrator_incompatible is RoutingDecision.ACCEPT:
            raise AdaptiveValidationError("incompatible calibration cannot fall back to ACCEPT")
        if self.invalid_graph_decision is RoutingDecision.ACCEPT:
            raise AdaptiveValidationError("invalid graphs cannot route directly to ACCEPT")
        return self


class RoutingOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prediction_id: str = Field(min_length=1)
    sample_id: str = Field(min_length=1)
    decision: RoutingDecision
    reason_codes: tuple[str, ...] = ()
    policy_id: str = Field(min_length=1)
    calibrated_confidence_identity: str | None = None
    constraint_violation_codes: tuple[str, ...] = ()
    repair_eligible: bool = False
    escalation_reason: str | None = None
    gold_used_for_routing: Literal[False] = False


class RepairTrace(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    trace_id: str = Field(min_length=1)
    prediction_id: str = Field(min_length=1)
    original_graph_sha256: str
    derived_graph_sha256: str | None = None
    rule_id: str = Field(min_length=1)
    rule_version: str = Field(min_length=1)
    before_validation: ValidationResult | None = None
    after_validation: ValidationResult | None = None
    removed_entity_ids: tuple[str, ...] = ()
    removed_relation_ids: tuple[str, ...] = ()
    semantic_content_changed: bool = False
    evidence_used: tuple[str, ...] = ()
    outcome: RepairOutcome
    attempts: int = Field(ge=0)
    max_attempts: int = Field(ge=0)


class RepairResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prediction_id: str = Field(min_length=1)
    outcome: RepairOutcome
    original_prediction_unchanged: Literal[True] = True
    original_graph: GraphIR | None = None
    derived_graph: GraphIR | None = None
    trace: RepairTrace


class AdaptiveValidationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prediction_id: str = Field(min_length=1)
    original_status: AdaptivePredictionStatus
    routing: RoutingOutcome
    repair: RepairResult | None = None
    final_decision: RoutingDecision
    original_graph_preserved: Literal[True] = True


class AdaptiveEvaluationSummary(BaseModel):
    """Gold is accepted only here, after routing decisions are fixed."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    metric_id: Literal["r5_07_adaptive_evaluation_summary_v1"] = (
        "r5_07_adaptive_evaluation_summary_v1"
    )
    total_predictions: int = Field(ge=0)
    accepted_count: int = Field(ge=0)
    checked_count: int = Field(ge=0)
    repaired_count: int = Field(ge=0)
    repair_attempt_count: int = Field(ge=0)
    abstained_count: int = Field(ge=0)
    escalated_count: int = Field(ge=0)
    repair_attempt_rate: float = Field(ge=0, le=1)
    repair_success_rate: float | None = Field(default=None, ge=0, le=1)
    semantic_damage_count: int = Field(ge=0)
    false_acceptance_count: int = Field(ge=0)
    false_rejection_count: int = Field(ge=0)
    coverage: float = Field(ge=0, le=1)
    notes: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_totals(self) -> "AdaptiveEvaluationSummary":
        if (
            self.accepted_count
            + self.checked_count
            + self.repaired_count
            + self.abstained_count
            + self.escalated_count
            != self.total_predictions
        ):
            raise AdaptiveValidationError("adaptive decision counts must sum to total_predictions")
        if self.repair_attempt_count < self.repaired_count:
            raise AdaptiveValidationError("repair attempts cannot be fewer than repairs")
        expected_attempt_rate = (
            self.repair_attempt_count / self.total_predictions if self.total_predictions else 0.0
        )
        if abs(self.repair_attempt_rate - expected_attempt_rate) > 1e-12:
            raise AdaptiveValidationError("repair_attempt_rate is inconsistent")
        return self


class RepairCounts(BaseModel):
    """Count triple used for before/after repair extraction summaries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    fn: int = Field(ge=0)

    @property
    def precision(self) -> float | None:
        denominator = self.tp + self.fp
        return self.tp / denominator if denominator else None

    @property
    def recall(self) -> float | None:
        denominator = self.tp + self.fn
        return self.tp / denominator if denominator else None

    @property
    def f1(self) -> float | None:
        denominator = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / denominator if denominator else None


class RepairEffectivenessSummary(BaseModel):
    """Transparent before/after repair evidence; labels are post-routing only."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric_id: Literal["r5_07_repair_effectiveness_v1"] = "r5_07_repair_effectiveness_v1"
    before_entity_counts: RepairCounts
    after_entity_counts: RepairCounts
    before_relation_counts: RepairCounts
    after_relation_counts: RepairCounts
    correct_to_correct: int = Field(ge=0)
    incorrect_to_correct: int = Field(ge=0)
    correct_to_incorrect: int = Field(ge=0)
    incorrect_to_incorrect: int = Field(ge=0)
    abstained_count: int = Field(ge=0)
    not_evaluable_count: int = Field(ge=0)
    notes: tuple[str, ...] = ()


def summarize_repair_effectiveness(
    *,
    before_entity_counts: RepairCounts,
    after_entity_counts: RepairCounts,
    before_relation_counts: RepairCounts,
    after_relation_counts: RepairCounts,
    correctness_transitions: tuple[tuple[bool | None, bool | None], ...] = (),
    abstained_count: int = 0,
    not_evaluable_count: int = 0,
) -> RepairEffectivenessSummary:
    """Build a deterministic repair summary without allowing Gold into routing.

    ``correctness_transitions`` are supplied only after routing and revalidation;
    ``None`` denotes an unavailable or out-of-scope target and is counted as not
    evaluable rather than being treated as incorrect.
    """

    if abstained_count < 0 or not_evaluable_count < 0:
        raise AdaptiveValidationError("abstained and not_evaluable counts cannot be negative")
    transitions = {
        "correct_to_correct": 0,
        "incorrect_to_correct": 0,
        "correct_to_incorrect": 0,
        "incorrect_to_incorrect": 0,
    }
    unavailable = not_evaluable_count
    for before, after in correctness_transitions:
        if before is None or after is None:
            unavailable += 1
        elif before and after:
            transitions["correct_to_correct"] += 1
        elif not before and after:
            transitions["incorrect_to_correct"] += 1
        elif before and not after:
            transitions["correct_to_incorrect"] += 1
        else:
            transitions["incorrect_to_incorrect"] += 1
    return RepairEffectivenessSummary(
        before_entity_counts=before_entity_counts,
        after_entity_counts=after_entity_counts,
        before_relation_counts=before_relation_counts,
        after_relation_counts=after_relation_counts,
        **transitions,
        abstained_count=abstained_count,
        not_evaluable_count=unavailable,
    )


def _graph_digest(graph: GraphIR) -> str:
    payload = graph.model_dump(mode="json")
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def route_prediction(
    prediction: AdaptivePrediction,
    policy: AdaptiveRoutingPolicy,
    *,
    calibration_compatible: bool = True,
) -> RoutingOutcome:
    """Route without Gold labels and with mandatory structural checks first."""

    failures = {
        AdaptivePredictionStatus.GENERATION_ERROR: (RoutingDecision.ABSTAIN, "GENERATION_FAILURE"),
        AdaptivePredictionStatus.PARSE_ERROR: (RoutingDecision.ABSTAIN, "PARSE_FAILURE"),
        AdaptivePredictionStatus.MISSING_PREDICTION: (
            RoutingDecision.ABSTAIN,
            "MISSING_PREDICTION",
        ),
    }
    if prediction.status in failures:
        decision, reason = failures[prediction.status]
        return RoutingOutcome(
            prediction_id=prediction.prediction_id,
            sample_id=prediction.sample_id,
            decision=decision,
            reason_codes=(reason,),
            policy_id=policy.policy_id,
            escalation_reason="operational failure cannot be accepted as a graph",
        )
    violations = tuple(
        error.code for error in (prediction.validation.errors if prediction.validation else ())
    )
    if (
        not prediction.structural_valid
        or prediction.validation is None
        or not prediction.validation.is_valid
    ):
        repair_eligible = policy.repair_enabled and policy.repair_budget > 0
        decision = policy.invalid_graph_decision if repair_eligible else RoutingDecision.ABSTAIN
        return RoutingOutcome(
            prediction_id=prediction.prediction_id,
            sample_id=prediction.sample_id,
            decision=decision,
            reason_codes=("ONTOLOGY_OR_STRUCTURE_INVALID",),
            policy_id=policy.policy_id,
            constraint_violation_codes=violations,
            repair_eligible=repair_eligible,
            escalation_reason=None if repair_eligible else "no safe repair budget available",
        )
    if policy.require_provenance and not prediction.provenance_verified:
        return RoutingOutcome(
            prediction_id=prediction.prediction_id,
            sample_id=prediction.sample_id,
            decision=RoutingDecision.ESCALATE,
            reason_codes=("PROVENANCE_UNVERIFIED",),
            policy_id=policy.policy_id,
            escalation_reason="provenance must be verified before acceptance",
        )
    if policy.require_evidence and not prediction.evidence_available:
        return RoutingOutcome(
            prediction_id=prediction.prediction_id,
            sample_id=prediction.sample_id,
            decision=RoutingDecision.CHECK,
            reason_codes=("EVIDENCE_UNAVAILABLE",),
            policy_id=policy.policy_id,
            calibrated_confidence_identity=prediction.calibration_artifact_id,
        )
    if prediction.calibrated_probability is None:
        return RoutingOutcome(
            prediction_id=prediction.prediction_id,
            sample_id=prediction.sample_id,
            decision=policy.missing_confidence_decision,
            reason_codes=("CONFIDENCE_UNAVAILABLE",),
            policy_id=policy.policy_id,
            escalation_reason="calibrated confidence is unavailable",
        )
    if not calibration_compatible:
        return RoutingOutcome(
            prediction_id=prediction.prediction_id,
            sample_id=prediction.sample_id,
            decision=policy.fallback_when_calibrator_incompatible,
            reason_codes=("CALIBRATOR_INCOMPATIBLE",),
            policy_id=policy.policy_id,
            escalation_reason="calibration artifact does not match the prediction condition",
        )
    if prediction.calibrated_probability >= policy.accept_threshold:
        decision = RoutingDecision.ACCEPT
    elif prediction.calibrated_probability >= policy.check_threshold:
        decision = RoutingDecision.CHECK
    else:
        decision = RoutingDecision.ABSTAIN
    return RoutingOutcome(
        prediction_id=prediction.prediction_id,
        sample_id=prediction.sample_id,
        decision=decision,
        reason_codes=("CONFIDENCE_THRESHOLD_APPLIED",),
        policy_id=policy.policy_id,
        calibrated_confidence_identity=prediction.calibration_artifact_id,
    )


def _deduplicate_graph(graph: GraphIR) -> tuple[GraphIR | None, tuple[str, ...], tuple[str, ...]]:
    """Remove only byte-identical duplicate records; never invent or rewrite facts."""

    entities: list[MedicalEntity] = []
    removed_entities: list[str] = []
    entity_by_id: dict[str, MedicalEntity] = {}
    for entity in graph.entities:
        previous = entity_by_id.get(entity.id)
        if previous is None:
            entity_by_id[entity.id] = entity
            entities.append(entity)
        elif previous.model_dump(mode="json") == entity.model_dump(mode="json"):
            removed_entities.append(entity.id)
        else:
            return None, (), ()
    relations: list[MedicalRelation] = []
    removed_relations: list[str] = []
    seen_relation_payloads: set[str] = set()
    for relation in graph.relations:
        payload = json.dumps(
            relation.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        )
        if payload in seen_relation_payloads:
            removed_relations.append(relation.id or payload[:12])
        else:
            seen_relation_payloads.add(payload)
            relations.append(relation)
    if not removed_entities and not removed_relations:
        return None, (), ()
    return (
        graph.model_copy(update={"entities": entities, "relations": relations}),
        tuple(sorted(removed_entities)),
        tuple(sorted(removed_relations)),
    )


def safe_deterministic_repair(
    prediction: AdaptivePrediction,
    *,
    validator: OntologyValidator | None = None,
    max_attempts: int = 1,
) -> RepairResult:
    """Attempt only exact duplicate elimination followed by mandatory validation."""

    if max_attempts < 0:
        raise AdaptiveValidationError("max_attempts cannot be negative")
    original_digest = _graph_digest(prediction.graph) if prediction.graph is not None else ""
    validator = validator or OntologyValidator()
    before = prediction.validation or (
        validator.validate(prediction.graph) if prediction.graph else None
    )
    if prediction.graph is None or max_attempts == 0:
        outcome = RepairOutcome.BUDGET_EXHAUSTED if max_attempts == 0 else RepairOutcome.UNRESOLVED
        trace = RepairTrace(
            trace_id=hashlib.sha256(f"{prediction.prediction_id}:none".encode()).hexdigest(),
            prediction_id=prediction.prediction_id,
            original_graph_sha256=original_digest,
            rule_id="duplicate_record_elimination_v1",
            rule_version="v1",
            before_validation=before,
            outcome=outcome,
            attempts=0,
            max_attempts=max_attempts,
        )
        return RepairResult(
            prediction_id=prediction.prediction_id,
            outcome=outcome,
            original_graph=prediction.graph,
            trace=trace,
        )
    derived, removed_entities, removed_relations = _deduplicate_graph(prediction.graph)
    if derived is None:
        trace = RepairTrace(
            trace_id=hashlib.sha256(f"{prediction.prediction_id}:unresolved".encode()).hexdigest(),
            prediction_id=prediction.prediction_id,
            original_graph_sha256=original_digest,
            rule_id="duplicate_record_elimination_v1",
            rule_version="v1",
            before_validation=before,
            outcome=RepairOutcome.UNRESOLVED,
            attempts=1,
            max_attempts=max_attempts,
        )
        return RepairResult(
            prediction_id=prediction.prediction_id,
            outcome=RepairOutcome.UNRESOLVED,
            original_graph=prediction.graph,
            trace=trace,
        )
    after = validator.validate(derived)
    derived_digest = _graph_digest(derived)
    success = after.is_valid
    outcome = RepairOutcome.REPAIRED if success else RepairOutcome.FAILED_REVALIDATION
    trace = RepairTrace(
        trace_id=hashlib.sha256(
            f"{prediction.prediction_id}:{derived_digest}".encode()
        ).hexdigest(),
        prediction_id=prediction.prediction_id,
        original_graph_sha256=original_digest,
        derived_graph_sha256=derived_digest,
        rule_id="duplicate_record_elimination_v1",
        rule_version="v1",
        before_validation=before,
        after_validation=after,
        removed_entity_ids=removed_entities,
        removed_relation_ids=removed_relations,
        semantic_content_changed=False,
        outcome=outcome,
        attempts=1,
        max_attempts=max_attempts,
    )
    return RepairResult(
        prediction_id=prediction.prediction_id,
        outcome=outcome,
        original_graph=prediction.graph,
        derived_graph=derived if success else None,
        trace=trace,
    )


def evaluate_adaptive_outcomes(
    results: list[AdaptiveValidationResult],
    correctness_by_prediction_id: Mapping[str, bool],
) -> AdaptiveEvaluationSummary:
    """Summarize after routing; labels are never accepted by ``route_prediction``."""

    total = len(results)
    accepted = sum(result.final_decision is RoutingDecision.ACCEPT for result in results)
    checked = sum(result.final_decision is RoutingDecision.CHECK for result in results)
    repaired = sum(result.final_decision is RoutingDecision.REPAIR for result in results)
    abstained = sum(result.final_decision is RoutingDecision.ABSTAIN for result in results)
    escalated = sum(result.final_decision is RoutingDecision.ESCALATE for result in results)
    repaired_successes = sum(
        bool(result.repair and result.repair.outcome is RepairOutcome.REPAIRED)
        for result in results
    )
    repair_attempts = sum(result.repair is not None for result in results)
    semantic_damage = sum(
        bool(result.repair and result.repair.trace.semantic_content_changed) for result in results
    )
    false_acceptance = sum(
        result.final_decision is RoutingDecision.ACCEPT
        and prediction_id in correctness_by_prediction_id
        and not correctness_by_prediction_id[prediction_id]
        for prediction_id, result in ((result.prediction_id, result) for result in results)
    )
    false_rejection = sum(
        result.final_decision in {RoutingDecision.ABSTAIN, RoutingDecision.ESCALATE}
        and prediction_id in correctness_by_prediction_id
        and correctness_by_prediction_id[prediction_id]
        for prediction_id, result in ((result.prediction_id, result) for result in results)
    )
    return AdaptiveEvaluationSummary(
        total_predictions=total,
        accepted_count=accepted,
        checked_count=checked,
        repaired_count=repaired,
        repair_attempt_count=repair_attempts,
        abstained_count=abstained,
        escalated_count=escalated,
        repair_attempt_rate=repair_attempts / total if total else 0.0,
        repair_success_rate=repaired_successes / repaired if repaired else None,
        semantic_damage_count=semantic_damage,
        false_acceptance_count=false_acceptance,
        false_rejection_count=false_rejection,
        coverage=(accepted + checked + repaired) / total if total else 0.0,
    )


def evaluate_prediction(
    prediction: AdaptivePrediction,
    policy: AdaptiveRoutingPolicy,
    *,
    calibration_compatible: bool = True,
    validator: OntologyValidator | None = None,
) -> AdaptiveValidationResult:
    routing = route_prediction(prediction, policy, calibration_compatible=calibration_compatible)
    repair = None
    final_decision = routing.decision
    if routing.decision is RoutingDecision.REPAIR:
        repair = safe_deterministic_repair(
            prediction,
            validator=validator,
            max_attempts=min(policy.max_repair_attempts, policy.repair_budget),
        )
        if repair.outcome is not RepairOutcome.REPAIRED:
            final_decision = RoutingDecision.ABSTAIN
        else:
            final_decision = RoutingDecision.REPAIR
    return AdaptiveValidationResult(
        prediction_id=prediction.prediction_id,
        original_status=prediction.status,
        routing=routing,
        repair=repair,
        final_decision=final_decision,
    )


def standard_policy_configurations() -> tuple[AdaptiveRoutingPolicy, ...]:
    """Return predeclared offline baselines; none changes production defaults."""

    return (
        AdaptiveRoutingPolicy(
            policy_id="mandatory_validation_v1",
            accept_threshold=0.85,
            check_threshold=0.65,
            repair_enabled=False,
            invalid_graph_decision=RoutingDecision.ABSTAIN,
        ),
        AdaptiveRoutingPolicy(
            policy_id="fixed_validation_repair_v1",
            accept_threshold=0.85,
            check_threshold=0.65,
            repair_enabled=True,
            max_repair_attempts=1,
            repair_budget=1,
        ),
        AdaptiveRoutingPolicy(
            policy_id="confidence_aware_adaptive_v1",
            accept_threshold=0.85,
            check_threshold=0.65,
            repair_enabled=True,
            max_repair_attempts=1,
            repair_budget=1,
        ),
        AdaptiveRoutingPolicy(
            policy_id="abstention_enabled_v1",
            accept_threshold=0.90,
            check_threshold=0.70,
            missing_confidence_decision=RoutingDecision.ABSTAIN,
            repair_enabled=True,
            max_repair_attempts=1,
            repair_budget=1,
        ),
    )


__all__ = [
    "ADAPTIVE_VALIDATION_CONTRACT_VERSION",
    "AdaptiveEvaluationSummary",
    "AdaptivePrediction",
    "AdaptivePredictionStatus",
    "AdaptiveRoutingPolicy",
    "AdaptiveValidationError",
    "AdaptiveValidationResult",
    "RepairCounts",
    "RepairEffectivenessSummary",
    "RepairOutcome",
    "RepairResult",
    "RepairTrace",
    "RoutingDecision",
    "RoutingOutcome",
    "evaluate_adaptive_outcomes",
    "evaluate_prediction",
    "route_prediction",
    "safe_deterministic_repair",
    "standard_policy_configurations",
    "summarize_repair_effectiveness",
]
