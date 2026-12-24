"""Scientific R5-05 scoring with explicit failure and partial-Gold semantics.

This module is intentionally separate from the frozen historical/R5-05-04
metric identities.  It reuses the accepted GraphIR alignment and Gold validator,
but gives the scientific run two explicit families: conditional extraction (only
parsed predictions) and end-to-end extraction (failed predictions contribute Gold
false negatives).  Scope metadata, not prediction content, decides applicability.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from medtext2kg.evaluation.gold_contract import (
    GOLD_CONTRACT_ID,
    GOLD_CONTRACT_VERSION,
    GoldDataset,
    GoldRecord,
)
from medtext2kg.evaluation.gold_validator import validate_gold_dataset
from medtext2kg.evaluation.scoring import (
    MetricCounts,
    MetricScore,
    MetricStatus,
    PredictionOutcome,
    ScoringError,
    _coerce_prediction,
    _is_gold_record_available,
    score_graph_pair,
)
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.student.models import StudentPrediction

SCIENTIFIC_SCORING_IMPLEMENTATION_VERSION = "r5_05_07_scientific_scoring_v1"
SCIENTIFIC_SCOPE_VERSION = "r5_05_07_gold_scope_v1"
SCIENTIFIC_ENTITY_MATCHING_POLICY = (
    "type_sensitive_span_or_normalized_surface_or_canonical_or_concept_one_to_one_v1"
)
SCIENTIFIC_RELATION_MATCHING_POLICY = "directed_type_and_aligned_endpoint_v1"
SCIENTIFIC_STATISTICAL_POLICY = (
    "parent_cluster_bootstrap_micro_f1_v1;confidence=0.95;resamples=10000;seed=42;"
    "p_values=not_applicable_without_preapproved_exchangeability;holm=predeclared_families_only"
)
ENTITY_TYPES = ("Patient", "Disease", "Drug", "Symptom")
RELATION_TYPES = ("HAS_DISEASE", "HAS_SYMPTOM", "TAKES", "TREATS")


class ScientificScopeError(ValueError):
    """Scope metadata cannot define a deterministic scientific population."""


class ScopeStatus(StrEnum):
    READY = "READY"
    NOT_EVALUABLE = "NOT_EVALUABLE"


class ScientificEvaluationScope(BaseModel):
    """Predeclared annotation scope; it is never inferred from predictions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scope_id: str = Field(min_length=1)
    scope_version: str = SCIENTIFIC_SCOPE_VERSION
    applicable_entity_types: tuple[str, ...] = ()
    exhaustive_entity_types: tuple[str, ...] = ()
    partial_entity_types: tuple[str, ...] = ()
    unsupported_entity_types: tuple[str, ...] = ()
    applicable_relation_types: tuple[str, ...] = ()
    exhaustive_relation_types: tuple[str, ...] = ()
    partial_relation_types: tuple[str, ...] = ()
    unsupported_relation_types: tuple[str, ...] = ()
    eligible_sample_ids: tuple[str, ...] | None = None
    provenance_reference: str = Field(min_length=1)
    status: ScopeStatus = ScopeStatus.READY

    @model_validator(mode="after")
    def validate_scope(self) -> "ScientificEvaluationScope":
        def check(values: tuple[str, ...], allowed: tuple[str, ...], label: str) -> None:
            if len(values) != len(set(values)):
                raise ScientificScopeError(f"{label} contains duplicate categories")
            unknown = set(values) - set(allowed)
            if unknown:
                raise ScientificScopeError(
                    f"{label} contains unsupported categories: {sorted(unknown)}"
                )

        check(self.applicable_entity_types, ENTITY_TYPES, "applicable_entity_types")
        check(self.exhaustive_entity_types, ENTITY_TYPES, "exhaustive_entity_types")
        check(self.partial_entity_types, ENTITY_TYPES, "partial_entity_types")
        check(self.unsupported_entity_types, ENTITY_TYPES, "unsupported_entity_types")
        check(self.applicable_relation_types, RELATION_TYPES, "applicable_relation_types")
        check(self.exhaustive_relation_types, RELATION_TYPES, "exhaustive_relation_types")
        check(self.partial_relation_types, RELATION_TYPES, "partial_relation_types")
        check(self.unsupported_relation_types, RELATION_TYPES, "unsupported_relation_types")
        entity_groups = (
            set(self.exhaustive_entity_types),
            set(self.partial_entity_types),
            set(self.unsupported_entity_types),
        )
        relation_groups = (
            set(self.exhaustive_relation_types),
            set(self.partial_relation_types),
            set(self.unsupported_relation_types),
        )
        if any(a & b for i, a in enumerate(entity_groups) for b in entity_groups[i + 1 :]):
            raise ScientificScopeError("entity scope categories must be disjoint")
        if any(a & b for i, a in enumerate(relation_groups) for b in relation_groups[i + 1 :]):
            raise ScientificScopeError("relation scope categories must be disjoint")
        if not set(self.exhaustive_entity_types) <= set(self.applicable_entity_types):
            raise ScientificScopeError("exhaustive entity types must be applicable")
        if not set(self.partial_entity_types) <= set(self.applicable_entity_types):
            raise ScientificScopeError("partial entity types must be applicable")
        if not set(self.exhaustive_relation_types) <= set(self.applicable_relation_types):
            raise ScientificScopeError("exhaustive relation types must be applicable")
        if not set(self.partial_relation_types) <= set(self.applicable_relation_types):
            raise ScientificScopeError("partial relation types must be applicable")
        if self.eligible_sample_ids is not None and (
            not self.eligible_sample_ids
            or len(self.eligible_sample_ids) != len(set(self.eligible_sample_ids))
        ):
            raise ScientificScopeError("eligible_sample_ids must be unique and non-empty")
        return self

    @property
    def identity(self) -> str:
        payload = self.model_dump(mode="json")
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    @property
    def primary_entity_ready(self) -> bool:
        return self.status is ScopeStatus.READY and bool(self.exhaustive_entity_types)

    @property
    def primary_relation_ready(self) -> bool:
        return self.status is ScopeStatus.READY and bool(self.exhaustive_relation_types)


class ScientificMethodology(BaseModel):
    """Immutable, pre-execution scientific configuration bound into a plan."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    methodology_id: str = Field(min_length=1)
    methodology_version: str = Field(min_length=1)
    evaluation_scope: ScientificEvaluationScope
    scope_provenance: str = Field(min_length=1)
    eligible_sample_set_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    scoring_version: str = SCIENTIFIC_SCORING_IMPLEMENTATION_VERSION
    metric_identities: tuple[str, ...] = (
        "scientific_entity_end_to_end_micro_f1_v1",
        "scientific_relation_end_to_end_micro_f1_v1",
        "scientific_entity_conditional_micro_f1_v1",
        "scientific_relation_conditional_micro_f1_v1",
    )
    entity_matching_policy: str = SCIENTIFIC_ENTITY_MATCHING_POLICY
    relation_matching_policy: str = SCIENTIFIC_RELATION_MATCHING_POLICY
    partial_annotation_policy: str = "predeclared_exhaustive_categories_only_v1"
    inference_failure_policy: str = "end_to_end_gold_fn_conditional_exclusion_v1"
    statistical_procedure: str = "parent_cluster_bootstrap_micro_f1_v1"
    bootstrap_resamples: int = Field(default=10_000, ge=1, le=1_000_000)
    bootstrap_seed: int = 42
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    undefined_replicate_policy: str = (
        "exclude_and_count;not_applicable_below_minimum_usable_threshold"
    )
    minimum_usable_replicates: int = Field(default=1_000, ge=1, le=1_000_000)
    minimum_usable_replicate_proportion: float = Field(default=0.95, gt=0.0, le=1.0)
    parent_cluster_mapping_identity: str = Field(min_length=1)
    comparison_family_identity: str = Field(min_length=1)
    participating_conditions: tuple[str, ...] = ("A",)

    @model_validator(mode="after")
    def validate_configuration(self) -> "ScientificMethodology":
        if not self.metric_identities:
            raise ScientificScopeError("scientific methodology requires metric identities")
        if self.minimum_usable_replicates > self.bootstrap_resamples:
            raise ScientificScopeError(
                "minimum usable replicates cannot exceed bootstrap resamples"
            )
        if self.minimum_usable_replicate_proportion < 0.95:
            raise ScientificScopeError(
                "scientific methodology requires at least 95% usable bootstrap replicates"
            )
        if len(self.participating_conditions) != len(set(self.participating_conditions)):
            raise ScientificScopeError("participating conditions must be unique")
        return self

    @property
    def identity(self) -> str:
        payload = self.model_dump(mode="json")
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


class ScientificSampleScore(BaseModel):
    """Per-sample result retained for both scientific metric families."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1)
    parent_id: str | None = None
    outcome: PredictionOutcome
    gold_applicable: bool
    conditional_applicable: bool
    entity_end_to_end_counts: MetricCounts
    relation_end_to_end_counts: MetricCounts
    entity_conditional_counts: MetricCounts | None = None
    relation_conditional_counts: MetricCounts | None = None
    excluded_entity_predictions: int = Field(default=0, ge=0)
    excluded_relation_predictions: int = Field(default=0, ge=0)
    gold_entities_excluded_by_scope: int = Field(default=0, ge=0)
    gold_relations_excluded_by_scope: int = Field(default=0, ge=0)
    details: dict[str, Any] = Field(default_factory=dict)


class ScientificEvaluationReport(BaseModel):
    """Scientific report with versioned scope and end-to-end/conditional metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scoring_version: str = SCIENTIFIC_SCORING_IMPLEMENTATION_VERSION
    scope_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    scope_id: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    split: str = Field(min_length=1)
    total_expected: int = Field(ge=0)
    applicable_sample_count: int = Field(ge=0)
    gold_unavailable_count: int = Field(ge=0)
    inference_failure_count: int = Field(ge=0)
    conditional_sample_count: int = Field(ge=0)
    status_counts: dict[str, int]
    end_to_end_metrics: dict[str, MetricScore]
    conditional_metrics: dict[str, MetricScore]
    samples: list[ScientificSampleScore]
    coverage: dict[str, float | None]
    scope_details: dict[str, Any]
    statistical_policy: str = SCIENTIFIC_STATISTICAL_POLICY
    metric_identities: tuple[str, ...] = (
        "scientific_entity_end_to_end_micro_f1_v1",
        "scientific_relation_end_to_end_micro_f1_v1",
        "scientific_entity_conditional_micro_f1_v1",
        "scientific_relation_conditional_micro_f1_v1",
    )
    scientific_acceptance: Literal["BLOCKED"] = "BLOCKED"


def _filtered_graph(graph: GraphIR, scope: ScientificEvaluationScope) -> tuple[GraphIR, int, int]:
    allowed_entities = set(scope.exhaustive_entity_types)
    entities = [entity for entity in graph.entities if entity.type in allowed_entities]
    all_ids = {entity.id for entity in graph.entities}
    ids = {entity.id for entity in entities}
    allowed_relations = set(scope.exhaustive_relation_types)
    kept_relations = []
    excluded_relations = 0
    for relation in graph.relations:
        if relation.relation not in allowed_relations:
            excluded_relations += 1
            continue
        # A relation whose endpoints are known but out of scope is excluded.
        # A relation with a missing endpoint remains in the scored graph so an
        # applicable malformed prediction is penalized as a false positive.
        endpoint_ids = (relation.source, relation.target)
        if all(endpoint in all_ids for endpoint in endpoint_ids) and not all(
            endpoint in ids for endpoint in endpoint_ids
        ):
            excluded_relations += 1
            continue
        kept_relations.append(relation)
    relations = kept_relations
    return (
        graph.model_copy(update={"entities": entities, "relations": relations}),
        len(graph.entities) - len(entities),
        excluded_relations,
    )


def _filtered_gold(
    record: GoldRecord, scope: ScientificEvaluationScope
) -> tuple[GoldRecord, int, int]:
    entity_types = set(scope.exhaustive_entity_types)
    entities = [
        entity
        for entity in record.entities
        if entity.entity_type in entity_types
        and entity.annotation_status not in {"unavailable", "not_applicable", "pending", "disputed"}
    ]
    ids = {entity.annotation_id for entity in entities}
    relation_types = set(scope.exhaustive_relation_types)
    relations = [
        relation
        for relation in record.relations
        if relation.relation_type in relation_types
        and relation.source_entity_id in ids
        and relation.target_entity_id in ids
        and relation.annotation_status
        not in {"unavailable", "not_applicable", "pending", "disputed"}
    ]
    return (
        record.model_copy(update={"entities": entities, "relations": relations}),
        len(record.entities) - len(entities),
        len(record.relations) - len(relations),
    )


def _counts_metric(
    metric: str,
    counts: MetricCounts,
    *,
    status: MetricStatus,
    denominator: int,
    successful: int,
    failed: int,
    coverage: float | None,
    details: dict[str, Any],
) -> MetricScore:
    if status is not MetricStatus.APPLICABLE:
        return MetricScore(
            metric=metric,
            status=status,
            counts=counts,
            gold_support=counts.gold_support,
            prediction_support=counts.prediction_support,
            denominator=denominator,
            successful_count=successful,
            failed_count=failed,
            coverage=coverage,
            details=details,
        )
    gold = counts.gold_support
    pred = counts.prediction_support
    if gold == 0 and pred == 0:
        return MetricScore(
            metric=metric,
            status=MetricStatus.NOT_APPLICABLE,
            counts=counts,
            gold_support=0,
            prediction_support=0,
            denominator=denominator,
            successful_count=successful,
            failed_count=failed,
            coverage=coverage,
            details=details,
        )
    precision = counts.tp / pred if pred else None
    recall = counts.tp / gold if gold else None
    f1 = (
        0.0
        if (gold or pred) and (precision is None or recall is None or precision + recall == 0)
        else 2 * precision * recall / (precision + recall)
    )
    return MetricScore(
        metric=metric,
        status=MetricStatus.APPLICABLE,
        precision=precision,
        recall=recall,
        f1=f1,
        counts=counts,
        gold_support=gold,
        prediction_support=pred,
        denominator=denominator,
        successful_count=successful,
        failed_count=failed,
        coverage=coverage,
        details=details,
    )


def _sum_counts(rows: Iterable[MetricCounts]) -> MetricCounts:
    total = MetricCounts(tp=0, fp=0, fn=0)
    for row in rows:
        total = MetricCounts(tp=total.tp + row.tp, fp=total.fp + row.fp, fn=total.fn + row.fn)
    return total


def score_scientific_dataset(
    gold_dataset: GoldDataset,
    predictions: Mapping[str, StudentPrediction | GraphIR | None]
    | Iterable[StudentPrediction | GraphIR | None],
    *,
    scope: ScientificEvaluationScope,
) -> ScientificEvaluationReport:
    """Score a predeclared scope with conditional and end-to-end extraction metrics."""
    if (
        gold_dataset.contract_id != GOLD_CONTRACT_ID
        or gold_dataset.contract_version != GOLD_CONTRACT_VERSION
    ):
        raise ScoringError(
            "R5 scientific scoring requires Gold contract v1; contract v2 concept mapping "
            "is deferred and is not scored by this evaluator."
        )
    if gold_dataset.eligibility not in {"ELIGIBLE_VALIDATION", "ELIGIBLE_DEVELOPMENT_ONLY"}:
        raise ScoringError(
            f"scientific scoring requires eligible Gold, got {gold_dataset.eligibility}"
        )
    validation = validate_gold_dataset(gold_dataset)
    if not validation.is_valid:
        raise ScoringError(
            "Gold dataset contract validation failed: "
            + "; ".join(error.code for error in validation.errors)
        )
    entity_scope_status = (
        ScopeStatus.READY if scope.primary_entity_ready else ScopeStatus.NOT_EVALUABLE
    )
    relation_scope_status = (
        ScopeStatus.READY if scope.primary_relation_ready else ScopeStatus.NOT_EVALUABLE
    )
    if scope.status is ScopeStatus.NOT_EVALUABLE:
        entity_scope_status = relation_scope_status = ScopeStatus.NOT_EVALUABLE
    if isinstance(predictions, Mapping):
        prediction_by_id = dict(predictions)
    else:
        prediction_by_id = {}
        for prediction in predictions:
            if prediction is None:
                raise ScoringError(
                    "iterable predictions require explicit sample IDs; "
                    "use a mapping for missing outcomes"
                )
            sample_id = (
                prediction.sample_id
                if isinstance(prediction, StudentPrediction)
                else prediction.document_id
            )
            if not sample_id or sample_id in prediction_by_id:
                raise ScoringError("prediction IDs must be unique and non-empty")
            prediction_by_id[sample_id] = prediction
    expected = {record.sample_id for record in gold_dataset.records}
    unknown = set(prediction_by_id) - expected
    if unknown:
        raise ScoringError(f"prediction IDs are not present in Gold: {sorted(unknown)}")
    if scope.eligible_sample_ids is not None and not set(scope.eligible_sample_ids) <= expected:
        raise ScientificScopeError("scope eligible_sample_ids must belong to Gold population")

    samples: list[ScientificSampleScore] = []
    status_counts: Counter[str] = Counter()
    end_entity: list[MetricCounts] = []
    end_relation: list[MetricCounts] = []
    cond_entity: list[MetricCounts] = []
    cond_relation: list[MetricCounts] = []
    applicable = unavailable = failures = conditional_count = 0
    for record in gold_dataset.records:
        in_scope_sample = scope.eligible_sample_ids is None or record.sample_id in set(
            scope.eligible_sample_ids
        )
        prediction = prediction_by_id.get(record.sample_id)
        outcome, graph, generation_success, parse_success, _ = (
            _coerce_prediction(prediction, sample_id=record.sample_id)
            if prediction is not None
            else _coerce_prediction(None, sample_id=record.sample_id)
        )
        status_counts[outcome.value] += 1
        gold_available = in_scope_sample and _is_gold_record_available(record)
        if not gold_available:
            unavailable += 1
        if not generation_success or not parse_success:
            failures += 1
        if not gold_available or (
            entity_scope_status is ScopeStatus.NOT_EVALUABLE
            and relation_scope_status is ScopeStatus.NOT_EVALUABLE
        ):
            samples.append(
                ScientificSampleScore(
                    sample_id=record.sample_id,
                    parent_id=record.lineage_parent_id,
                    outcome=outcome,
                    gold_applicable=False,
                    conditional_applicable=False,
                    entity_end_to_end_counts=MetricCounts(tp=0, fp=0, fn=0),
                    relation_end_to_end_counts=MetricCounts(tp=0, fp=0, fn=0),
                    details={"reason": "gold_unavailable_or_scope_not_evaluable"},
                )
            )
            continue
        filtered_gold, excluded_gold_entities, excluded_gold_relations = _filtered_gold(
            record, scope
        )
        if graph is None:
            entity_counts = (
                MetricCounts(tp=0, fp=0, fn=len(filtered_gold.entities))
                if entity_scope_status is ScopeStatus.READY
                else MetricCounts(tp=0, fp=0, fn=0)
            )
            relation_counts = (
                MetricCounts(tp=0, fp=0, fn=len(filtered_gold.relations))
                if relation_scope_status is ScopeStatus.READY
                else MetricCounts(tp=0, fp=0, fn=0)
            )
            end_entity.append(entity_counts)
            end_relation.append(relation_counts)
            applicable += 1
            samples.append(
                ScientificSampleScore(
                    sample_id=record.sample_id,
                    parent_id=record.lineage_parent_id,
                    outcome=outcome,
                    gold_applicable=True,
                    conditional_applicable=False,
                    entity_end_to_end_counts=entity_counts,
                    relation_end_to_end_counts=relation_counts,
                    gold_entities_excluded_by_scope=excluded_gold_entities,
                    gold_relations_excluded_by_scope=excluded_gold_relations,
                )
            )
            continue
        filtered_graph, excluded_pred_entities, excluded_pred_relations = _filtered_graph(
            graph, scope
        )
        pair = score_graph_pair(
            filtered_gold,
            prediction
            if filtered_graph is graph
            else prediction.model_copy(update={"graph": filtered_graph})
            if isinstance(prediction, StudentPrediction)
            else filtered_graph,
            sample_id=record.sample_id,
        )
        entity_counts = (
            pair.entity_metrics["entity_full_f1_v1"].counts
            if entity_scope_status is ScopeStatus.READY
            else MetricCounts(tp=0, fp=0, fn=0)
        )
        relation_counts = (
            pair.relation_metrics["relation_full_f1_v1"].counts
            if relation_scope_status is ScopeStatus.READY
            else MetricCounts(tp=0, fp=0, fn=0)
        )
        end_entity.append(entity_counts)
        end_relation.append(relation_counts)
        applicable += 1
        conditional_count += 1
        cond_entity.append(entity_counts)
        cond_relation.append(relation_counts)
        samples.append(
            ScientificSampleScore(
                sample_id=record.sample_id,
                parent_id=record.lineage_parent_id,
                outcome=outcome,
                gold_applicable=True,
                conditional_applicable=True,
                entity_end_to_end_counts=entity_counts,
                relation_end_to_end_counts=relation_counts,
                entity_conditional_counts=entity_counts,
                relation_conditional_counts=relation_counts,
                excluded_entity_predictions=excluded_pred_entities,
                excluded_relation_predictions=excluded_pred_relations,
                gold_entities_excluded_by_scope=excluded_gold_entities,
                gold_relations_excluded_by_scope=excluded_gold_relations,
            )
        )

    end_entity_counts = _sum_counts(end_entity)
    end_relation_counts = _sum_counts(end_relation)
    cond_entity_counts = _sum_counts(cond_entity)
    cond_relation_counts = _sum_counts(cond_relation)
    common_details = {
        "scope_identity": scope.identity,
        "entity_scope_status": entity_scope_status.value,
        "relation_scope_status": relation_scope_status.value,
        "failed_predictions_counted_as_gold_fn": True,
        "entity_matching_policy": SCIENTIFIC_ENTITY_MATCHING_POLICY,
        "relation_matching_policy": SCIENTIFIC_RELATION_MATCHING_POLICY,
        "partial_annotation_policy": "predeclared_exhaustive_categories_only_v1",
    }
    end_entity_status = (
        MetricStatus.APPLICABLE
        if entity_scope_status is ScopeStatus.READY and applicable
        else MetricStatus.NOT_EVALUABLE
    )
    end_relation_status = (
        MetricStatus.APPLICABLE
        if relation_scope_status is ScopeStatus.READY and applicable
        else MetricStatus.NOT_EVALUABLE
    )
    conditional_entity_status = (
        MetricStatus.APPLICABLE
        if entity_scope_status is ScopeStatus.READY and conditional_count
        else MetricStatus.NOT_EVALUABLE_DUE_TO_INFERENCE_FAILURE
    )
    conditional_relation_status = (
        MetricStatus.APPLICABLE
        if relation_scope_status is ScopeStatus.READY and conditional_count
        else MetricStatus.NOT_EVALUABLE_DUE_TO_INFERENCE_FAILURE
    )
    end_metrics = {
        "scientific_entity_end_to_end_micro_f1_v1": _counts_metric(
            "scientific_entity_end_to_end_micro_f1_v1",
            end_entity_counts,
            status=end_entity_status,
            denominator=applicable,
            successful=conditional_count,
            failed=applicable - conditional_count,
            coverage=applicable / len(gold_dataset.records) if gold_dataset.records else None,
            details=common_details,
        ),
        "scientific_relation_end_to_end_micro_f1_v1": _counts_metric(
            "scientific_relation_end_to_end_micro_f1_v1",
            end_relation_counts,
            status=end_relation_status,
            denominator=applicable,
            successful=conditional_count,
            failed=applicable - conditional_count,
            coverage=applicable / len(gold_dataset.records) if gold_dataset.records else None,
            details=common_details,
        ),
    }
    cond_metrics = {
        "scientific_entity_conditional_micro_f1_v1": _counts_metric(
            "scientific_entity_conditional_micro_f1_v1",
            cond_entity_counts,
            status=conditional_entity_status,
            denominator=conditional_count,
            successful=conditional_count,
            failed=applicable - conditional_count,
            coverage=conditional_count / applicable if applicable else None,
            details={**common_details, "failed_predictions_excluded": True},
        ),
        "scientific_relation_conditional_micro_f1_v1": _counts_metric(
            "scientific_relation_conditional_micro_f1_v1",
            cond_relation_counts,
            status=conditional_relation_status,
            denominator=conditional_count,
            successful=conditional_count,
            failed=applicable - conditional_count,
            coverage=conditional_count / applicable if applicable else None,
            details={**common_details, "failed_predictions_excluded": True},
        ),
    }
    return ScientificEvaluationReport(
        scope_identity=scope.identity,
        scope_id=scope.scope_id,
        dataset_id=gold_dataset.dataset_id,
        dataset_version=gold_dataset.dataset_version,
        split=gold_dataset.split,
        total_expected=len(gold_dataset.records),
        applicable_sample_count=applicable,
        gold_unavailable_count=unavailable,
        inference_failure_count=failures,
        conditional_sample_count=conditional_count,
        status_counts=dict(sorted(status_counts.items())),
        end_to_end_metrics=end_metrics,
        conditional_metrics=cond_metrics,
        samples=samples,
        coverage={
            "end_to_end": applicable / len(gold_dataset.records) if gold_dataset.records else None,
            "conditional": conditional_count / applicable if applicable else None,
        },
        scope_details={
            "applicable_entity_types": scope.applicable_entity_types,
            "exhaustive_entity_types": scope.exhaustive_entity_types,
            "partial_entity_types": scope.partial_entity_types,
            "unsupported_entity_types": scope.unsupported_entity_types,
            "applicable_relation_types": scope.applicable_relation_types,
            "exhaustive_relation_types": scope.exhaustive_relation_types,
            "partial_relation_types": scope.partial_relation_types,
            "unsupported_relation_types": scope.unsupported_relation_types,
            "provenance_reference": scope.provenance_reference,
        },
    )


__all__ = [
    "ENTITY_TYPES",
    "RELATION_TYPES",
    "SCIENTIFIC_ENTITY_MATCHING_POLICY",
    "SCIENTIFIC_RELATION_MATCHING_POLICY",
    "SCIENTIFIC_SCOPE_VERSION",
    "SCIENTIFIC_SCORING_IMPLEMENTATION_VERSION",
    "SCIENTIFIC_STATISTICAL_POLICY",
    "ScopeStatus",
    "ScientificEvaluationReport",
    "ScientificEvaluationScope",
    "ScientificMethodology",
    "ScientificSampleScore",
    "ScientificScopeError",
    "score_scientific_dataset",
]
