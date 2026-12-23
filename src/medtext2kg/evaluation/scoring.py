"""Deterministic R5-05-04 evaluation and scoring primitives.

This module implements only the new R5 metrics defined by the local
``r5_05_scientific_evaluation_protocol_v1`` v1.0.1 document.  The historical
R2/R3 exact comparator remains in :mod:`medtext2kg.evaluation.comparison` and is
not changed or reinterpreted here.

The scorer is deliberately offline.  It accepts already parsed GraphIR and the
R5-05-03 Gold models, performs deterministic global alignment, and emits typed
results.  It never calls a model, a database, an ontology service, or an LLM.
"""

from __future__ import annotations

import math
import random
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from enum import Enum, IntEnum
from functools import lru_cache
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from medtext2kg.distillation.semantic import SemanticNormalizationError, compare_graphs
from medtext2kg.evaluation.full_schema import (
    FULL_SCHEMA_ENTITY_TYPES,
    FULL_SCHEMA_RELATION_TYPES,
    validate_full_schema_graph,
    validation_summary,
)
from medtext2kg.evaluation.gold_contract import (
    GOLD_CONTRACT_ID,
    GOLD_CONTRACT_VERSION,
    GoldDataset,
    GoldEntity,
    GoldRecord,
    GoldRelation,
)
from medtext2kg.evaluation.gold_validator import validate_gold_dataset
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from medtext2kg.student.models import StudentPrediction, StudentPredictionStatus
from medtext2kg.validation.ontology_validator import OntologyValidator

R5_EVALUATION_PROTOCOL_ID = "r5_05_scientific_evaluation_protocol_v1"
R5_EVALUATION_PROTOCOL_VERSION = "1.0.1"
R5_SCORING_IMPLEMENTATION_VERSION = "r5_05_04_scoring_v1"
R6_FULL_SCHEMA_SCORING_VERSION = "r6_full_schema_scoring_v1"
# These constants and the default public scorer retain the frozen R5 schema.
ENTITY_CATEGORIES: tuple[str, ...] = ("Patient", "Disease", "Drug", "Symptom")
RELATION_CATEGORIES: tuple[str, ...] = ("HAS_DISEASE", "HAS_SYMPTOM", "TAKES", "TREATS")
UNAVAILABLE_GOLD_STATUSES: frozenset[str] = frozenset(
    {"unavailable", "not_applicable", "pending", "disputed"}
)
_ALLOWED_EVALUATION_ELIGIBILITIES: frozenset[str] = frozenset(
    {"ELIGIBLE_VALIDATION", "ELIGIBLE_DEVELOPMENT_ONLY"}
)


def _is_gold_record_available(gold: GoldRecord | GraphIR) -> bool:
    if isinstance(gold, GoldRecord):
        return gold.annotation_status not in UNAVAILABLE_GOLD_STATUSES
    return True


class ScoringError(ValueError):
    """The supplied Gold/prediction population cannot be scored safely."""


class MetricStatus(str, Enum):
    """Applicability states are explicit instead of silently converted to zero."""

    APPLICABLE = "APPLICABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    NOT_EVALUABLE = "NOT_EVALUABLE"
    NOT_EVALUABLE_WITH_CURRENT_ANNOTATIONS = "NOT_EVALUABLE"
    NOT_EVALUABLE_DUE_TO_INFERENCE_FAILURE = "NOT_EVALUABLE_DUE_TO_INFERENCE_FAILURE"


class PredictionOutcome(str, Enum):
    """Terminal prediction states used by the strict/conditional policy."""

    SUCCESS = "valid"
    SUCCESSFUL_EMPTY_GRAPH = "successful_empty_graph"
    GENERATION_ERROR = "generation_error"
    MALFORMED_JSON = "malformed_json"
    SCHEMA_FAILURE = "schema_failure"
    ONTOLOGY_INVALID = "ontology_invalid"
    MISSING_PREDICTION = "missing_prediction"


class AnchorTier(IntEnum):
    """Global matching precedence from strongest (4) to weakest (1)."""

    CONCEPT_ID = 1
    CANONICAL_NAME = 2
    SURFACE_FORM = 3
    SPAN = 4


class MetricCounts(BaseModel):
    """Deterministic TP/FP/FN counts for one metric and population."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    fn: int = Field(ge=0)

    @property
    def gold_support(self) -> int:
        return self.tp + self.fn

    @property
    def prediction_support(self) -> int:
        return self.tp + self.fp


class MetricScore(BaseModel):
    """A metric value plus its applicability and denominator evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: str = Field(min_length=1)
    status: MetricStatus
    precision: float | None = Field(default=None, ge=0, le=1)
    recall: float | None = Field(default=None, ge=0, le=1)
    f1: float | None = Field(default=None, ge=0, le=1)
    accuracy: float | None = Field(default=None, ge=0, le=1)
    counts: MetricCounts
    gold_support: int = Field(ge=0)
    prediction_support: int = Field(ge=0)
    denominator: int = Field(ge=0)
    successful_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)
    coverage: float | None = Field(default=None, ge=0, le=1)
    details: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_support(self) -> "MetricScore":
        if self.counts.gold_support != self.gold_support:
            raise ValueError("gold_support must equal TP + FN")
        if self.counts.prediction_support != self.prediction_support:
            raise ValueError("prediction_support must equal TP + FP")
        if self.status is MetricStatus.APPLICABLE and self.f1 is None and self.accuracy is None:
            raise ValueError("applicable metrics require a score")
        return self

    @property
    def value(self) -> float | None:
        """Primary scalar (accuracy when defined, otherwise F1)."""

        return self.accuracy if self.accuracy is not None else self.f1


class AlignmentPair(BaseModel):
    """One selected Gold↔prediction entity assignment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gold_id: str = Field(min_length=1)
    prediction_id: str = Field(min_length=1)
    anchor_tier: AnchorTier
    type_match: bool


class EntityAlignment(BaseModel):
    """Deterministic global one-to-one entity alignment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pairs: list[AlignmentPair] = Field(default_factory=list)
    unmatched_gold_ids: list[str] = Field(default_factory=list)
    unmatched_prediction_ids: list[str] = Field(default_factory=list)
    type_sensitive: bool
    concept_tier_enabled: bool

    @property
    def gold_to_prediction(self) -> dict[str, str]:
        return {pair.gold_id: pair.prediction_id for pair in self.pairs}

    @property
    def prediction_to_gold(self) -> dict[str, str]:
        return {pair.prediction_id: pair.gold_id for pair in self.pairs}


class RelationAlignment(BaseModel):
    """One-to-one relation assignments after entity alignment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pairs: list[tuple[str, str]] = Field(default_factory=list)
    unmatched_gold_ids: list[str] = Field(default_factory=list)
    unmatched_prediction_ids: list[str] = Field(default_factory=list)


class GraphPairScore(BaseModel):
    """All deterministic scores for one Gold/prediction pair."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1)
    outcome: PredictionOutcome
    entity_alignment: EntityAlignment
    concept_alignment: EntityAlignment | None = None
    type_alignment: EntityAlignment
    relation_alignment: RelationAlignment
    entity_metrics: dict[str, MetricScore]
    relation_metrics: dict[str, MetricScore]
    context_metrics: dict[str, MetricScore]
    grounding_metrics: dict[str, MetricScore]
    entity_category_metrics: dict[str, MetricScore] = Field(default_factory=dict)
    relation_category_metrics: dict[str, MetricScore] = Field(default_factory=dict)
    graph_metrics: dict[str, MetricScore] = Field(default_factory=dict)
    historical_metrics: dict[str, MetricScore] = Field(default_factory=dict)
    graph_exact_match: bool | None


class SampleEvaluation(BaseModel):
    """Per-sample output retained for strict and conditional aggregation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1)
    parent_id: str | None = None
    outcome: PredictionOutcome
    generation_success: bool
    parse_success: bool
    ontology_valid: bool
    score: GraphPairScore | None = None
    strict_entity_f1: float | None = Field(default=None, ge=0, le=1)
    conditional_entity_f1: float | None = Field(default=None, ge=0, le=1)
    strict_relation_f1: float | None = Field(default=None, ge=0, le=1)
    conditional_relation_f1: float | None = Field(default=None, ge=0, le=1)


class EvaluationReport(BaseModel):
    """Dataset-level report with operational, micro, macro and lineage evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    protocol_id: Literal["r5_05_scientific_evaluation_protocol_v1"] = R5_EVALUATION_PROTOCOL_ID
    protocol_version: Literal["1.0.1"] = R5_EVALUATION_PROTOCOL_VERSION
    scoring_version: str = R5_SCORING_IMPLEMENTATION_VERSION
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    split: Literal["train", "validation", "test"]
    total_expected: int = Field(ge=0)
    status_counts: dict[str, int]
    generation_success_count: int = Field(ge=0)
    parse_success_count: int = Field(ge=0)
    ontology_valid_count: int = Field(ge=0)
    generation_success_rate: float = Field(ge=0, le=1)
    parse_success_rate: float = Field(ge=0, le=1)
    ontology_valid_rate: float = Field(ge=0, le=1)
    ontology_valid_given_parse: float | None = Field(default=None, ge=0, le=1)
    incomplete_run: bool
    failed_inference_count: int = Field(ge=0)
    successful_coverage: float = Field(ge=0, le=1)
    micro_metrics: dict[str, MetricScore]
    operational_metrics: dict[str, MetricScore] = Field(default_factory=dict)
    category_metrics: dict[str, MetricScore] = Field(default_factory=dict)
    macro_f1_strict_v1: MetricScore
    macro_f1_conditional_success_v1: MetricScore
    samples: list[SampleEvaluation]
    parent_cluster_count: int = Field(ge=0)


class PairedInferenceResult(BaseModel):
    """Exact McNemar or cluster-aware paired inference decision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["exact_mcnemar", "cluster_bootstrap", "descriptive_unknown"]
    left_model: str = Field(min_length=1)
    right_model: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    delta_right_minus_left: float = Field(ge=-1, le=1)
    interval95: tuple[float, float] | None = None
    exact_two_sided_p_value: float | None = Field(default=None, ge=0, le=1)
    cluster_count: int = Field(ge=0)
    discordant_left_only: int = Field(ge=0)
    discordant_right_only: int = Field(ge=0)
    ceiling_effect: bool
    interpretation: str = Field(min_length=1)


def normalize_text(value: str | None) -> str | None:
    """Apply only the protocol's NFC, casefold and whitespace normalization."""

    if value is None:
        return None
    normalized = " ".join(unicodedata.normalize("NFC", value).split()).casefold()
    return normalized or None


def _entity_id(entity: GoldEntity | MedicalEntity) -> str:
    return entity.annotation_id if isinstance(entity, GoldEntity) else entity.id


def _entity_type(entity: GoldEntity | MedicalEntity) -> str:
    return entity.entity_type if isinstance(entity, GoldEntity) else entity.type


def _entity_surface(entity: GoldEntity | MedicalEntity) -> str | None:
    return entity.mention if isinstance(entity, GoldEntity) else entity.surface_form


def _entity_canonical(entity: GoldEntity | MedicalEntity) -> str | None:
    return entity.canonical_name


def _entity_concept(entity: GoldEntity | MedicalEntity) -> str | None:
    """Extract exact concept identity without normalization or case-folding.

    Under the protocol, only verified/mapped Gold targets (statuses 'mapped' or
    'adjudicated') on available entities are scored; unmapped/uncertain/disputed/
    unavailable mappings return None.
    """
    if isinstance(entity, GoldEntity):
        if entity.annotation_status in UNAVAILABLE_GOLD_STATUSES:
            return None
        if entity.concept_mapping is None:
            return None
        if (
            entity.concept_mapping.status in {"mapped", "adjudicated"}
            and entity.concept_mapping.concept_id
        ):
            return entity.concept_mapping.concept_id
        return None
    return entity.concept_id if entity.concept_id else None


def _entity_span(entity: GoldEntity | MedicalEntity) -> tuple[int, int] | None:
    if isinstance(entity, GoldEntity):
        return entity.span.start, entity.span.end
    if entity.provenance and entity.provenance.text_span:
        return tuple(entity.provenance.text_span)
    return None


def _entity_document(entity: GoldEntity | MedicalEntity) -> str | None:
    if isinstance(entity, GoldEntity):
        return entity.source_document_id
    return entity.provenance.document_id if entity.provenance else None


def _entity_sort_key(
    entity: GoldEntity | MedicalEntity,
    *,
    concept_tier_enabled: bool = True,
) -> tuple[Any, ...]:
    span = _entity_span(entity) or (math.inf, math.inf)
    concept_val = _entity_concept(entity) if concept_tier_enabled else None
    return (
        span[0],
        span[1],
        normalize_text(_entity_canonical(entity)) or "~",
        normalize_text(_entity_surface(entity)) or "~",
        concept_val or "~",
        _entity_id(entity),
    )


def _anchor_tier(
    gold: GoldEntity | MedicalEntity,
    prediction: GoldEntity | MedicalEntity,
    *,
    concept_tier_enabled: bool,
) -> AnchorTier | None:
    gold_span = _entity_span(gold)
    prediction_span = _entity_span(prediction)
    if (
        gold_span is not None
        and prediction_span is not None
        and gold_span == prediction_span
        and (
            _entity_document(gold) is None
            or _entity_document(prediction) is None
            or _entity_document(gold) == _entity_document(prediction)
        )
    ):
        return AnchorTier.SPAN

    gold_surface = normalize_text(_entity_surface(gold))
    prediction_surface = normalize_text(_entity_surface(prediction))
    if gold_surface is not None and prediction_surface is not None:
        if gold_surface == prediction_surface:
            return AnchorTier.SURFACE_FORM
        surface_comparable = True
    else:
        surface_comparable = False

    gold_canonical = normalize_text(_entity_canonical(gold))
    prediction_canonical = normalize_text(_entity_canonical(prediction))
    if gold_canonical is not None and prediction_canonical is not None:
        if gold_canonical == prediction_canonical:
            return AnchorTier.CANONICAL_NAME
        canonical_comparable = True
    else:
        canonical_comparable = False

    if concept_tier_enabled:
        gold_concept = _entity_concept(gold)
        prediction_concept = _entity_concept(prediction)
        # Concept fallback is allowed only when text does not provide a
        # comparable anchor on both sides. Exact concept comparison (no casefold).
        if (
            gold_concept is not None
            and prediction_concept is not None
            and gold_concept == prediction_concept
            and not (surface_comparable or canonical_comparable)
        ):
            return AnchorTier.CONCEPT_ID
    return None


def _edge_weight(tier: AnchorTier, *, base: int) -> int:
    return (base ** int(tier)) * base + 1


def _better_solution(
    left: tuple[int, tuple[tuple[str, str], ...]],
    right: tuple[int, tuple[tuple[str, str], ...]],
) -> tuple[int, tuple[tuple[str, str], ...]]:
    if left[0] != right[0]:
        return left if left[0] > right[0] else right
    return left if left[1] < right[1] else right


def _hungarian_assignment(
    gold_indices: Sequence[int],
    pred_indices: Sequence[int],
    candidates: Mapping[tuple[int, int], AnchorTier],
    base: int,
) -> tuple[int, list[tuple[int, int, AnchorTier]]]:
    n = len(gold_indices)
    p_len = len(pred_indices)
    if n == 0 or p_len == 0:
        return 0, []

    gold_map = {idx: pos for pos, idx in enumerate(gold_indices)}
    pred_map = {idx: pos for pos, idx in enumerate(pred_indices)}

    sub_cands: dict[tuple[int, int], AnchorTier] = {}
    for (gi, pi), tier in candidates.items():
        if gi in gold_map and pi in pred_map:
            sub_cands[(gold_map[gi], pred_map[pi])] = tier

    if not sub_cands:
        return 0, []

    m = p_len + n
    max_weight = max((_edge_weight(tier, base=base) for tier in sub_cands.values()), default=0)
    matrix = [[max_weight + 1] * m for _ in range(n)]
    for row in range(n):
        for col in range(p_len, m):
            matrix[row][col] = max_weight
    for (row, col), tier in sub_cands.items():
        matrix[row][col] = max_weight - _edge_weight(tier, base=base)

    u = [0] * (n + 1)
    v = [0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                current = matrix[i0 - 1][j - 1] - u[i0] - v[j]
                if current < minv[j]:
                    minv[j] = current
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assignment = [0] * n
    for j in range(1, m + 1):
        if p[j] != 0:
            assignment[p[j] - 1] = j - 1

    total_weight = 0
    assigned_edges: list[tuple[int, int, AnchorTier]] = []
    inv_gold = {pos: idx for idx, pos in gold_map.items()}
    inv_pred = {pos: idx for idx, pos in pred_map.items()}
    for row, col in enumerate(assignment):
        if col < p_len:
            tier = sub_cands.get((row, col))
            if tier is not None:
                w = _edge_weight(tier, base=base)
                total_weight += w
                assigned_edges.append((inv_gold[row], inv_pred[col], tier))
    return total_weight, assigned_edges


def _hungarian_maximum(
    gold: Sequence[GoldEntity | MedicalEntity],
    prediction: Sequence[GoldEntity | MedicalEntity],
    candidates: Mapping[tuple[int, int], AnchorTier],
) -> list[tuple[int, int, AnchorTier]]:
    """Constrained optimal-assignment refinement for large graphs.

    Computes the maximum primary tier objective and refines the assignment to
    strictly preserve the protocol's lexicographic tie-break on candidate pairs.
    """
    n = len(gold)
    m = len(prediction)
    base = n + m + 1
    if not candidates:
        return []

    # 1. Compute global maximum primary weight
    all_gold = list(range(n))
    all_pred = list(range(m))
    target_weight, _ = _hungarian_assignment(all_gold, all_pred, candidates, base)
    if target_weight == 0:
        return []

    # 2. Constrained optimal-assignment refinement:
    # Iterate over Gold entities ordered by _entity_id(gold[i]).
    # For each Gold entity, try candidate predictions ordered by _entity_id(prediction[j]).
    # Commit the first candidate that can achieve the target weight on the remainder.
    sorted_gold_indices = sorted(all_gold, key=lambda i: _entity_id(gold[i]))
    rem_gold = set(all_gold)
    rem_pred = set(all_pred)
    current_target = target_weight
    refined: list[tuple[int, int, AnchorTier]] = []

    for g_idx in sorted_gold_indices:
        if current_target <= 0 or not rem_pred:
            break
        cand_p = [p_idx for (gi, p_idx) in candidates if gi == g_idx and p_idx in rem_pred]
        if not cand_p:
            rem_gold.remove(g_idx)
            continue
        cand_p.sort(key=lambda j: _entity_id(prediction[j]))

        matched_p = None
        for p_idx in cand_p:
            tier = candidates[(g_idx, p_idx)]
            w = _edge_weight(tier, base=base)
            if w > current_target:
                continue
            next_rem_gold = [gi for gi in rem_gold if gi != g_idx]
            next_rem_pred = [pi for pi in rem_pred if pi != p_idx]
            rem_sub_cands = {
                (gi, pi): tier_val
                for (gi, pi), tier_val in candidates.items()
                if gi in next_rem_gold and pi in next_rem_pred
            }
            sub_w, _ = _hungarian_assignment(next_rem_gold, next_rem_pred, rem_sub_cands, base)
            if w + sub_w == current_target:
                matched_p = p_idx
                refined.append((g_idx, p_idx, tier))
                rem_gold.remove(g_idx)
                rem_pred.remove(p_idx)
                current_target -= w
                break

        if matched_p is None:
            rem_gold.remove(g_idx)

    refined.sort(key=lambda item: (_entity_id(gold[item[0]]), _entity_id(prediction[item[1]])))
    return refined


def align_entities(
    gold_entities: Sequence[GoldEntity | MedicalEntity],
    prediction_entities: Sequence[GoldEntity | MedicalEntity],
    *,
    type_sensitive: bool = True,
    concept_tier_enabled: bool = True,
) -> EntityAlignment:
    """Build the protocol's deterministic global one-to-one assignment.

    ``type_sensitive=True`` is used by structural/full-entity metrics.  The
    type-independent ``entity_type_accuracy_v1`` path sets it to ``False`` and
    otherwise uses the exact same anchors, objective and tie-breaking.
    When ``concept_tier_enabled=False``, concept IDs are completely removed from
    candidate generation and sorting.
    """

    gold_ids = [_entity_id(entity) for entity in gold_entities]
    prediction_ids = [_entity_id(entity) for entity in prediction_entities]
    if len(gold_ids) != len(set(gold_ids)):
        raise ScoringError("Gold entity IDs must be unique for global alignment")
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ScoringError("prediction entity IDs must be unique for global alignment")

    gold = sorted(
        gold_entities,
        key=lambda e: _entity_sort_key(e, concept_tier_enabled=concept_tier_enabled),
    )
    prediction = sorted(
        prediction_entities,
        key=lambda e: _entity_sort_key(e, concept_tier_enabled=concept_tier_enabled),
    )
    candidates: dict[tuple[int, int], AnchorTier] = {}
    for gold_index, gold_entity in enumerate(gold):
        for prediction_index, prediction_entity in enumerate(prediction):
            if type_sensitive and _entity_type(gold_entity) != _entity_type(prediction_entity):
                continue
            tier = _anchor_tier(
                gold_entity,
                prediction_entity,
                concept_tier_enabled=concept_tier_enabled,
            )
            if tier is not None:
                candidates[(gold_index, prediction_index)] = tier

    base = len(gold) + len(prediction) + 1
    # Bounded DP threshold (<= 12) prevents exponential bitmask state explosion
    if len(prediction) <= 12:

        @lru_cache(maxsize=None)
        def solve(index: int, used_mask: int) -> tuple[int, tuple[tuple[str, str], ...]]:
            if index == len(gold):
                return 0, ()
            best = solve(index + 1, used_mask)
            for prediction_index in range(len(prediction)):
                if used_mask & (1 << prediction_index):
                    continue
                tier = candidates.get((index, prediction_index))
                if tier is None:
                    continue
                sub_score, sub_pairs = solve(index + 1, used_mask | (1 << prediction_index))
                pair = (_entity_id(gold[index]), _entity_id(prediction[prediction_index]))
                candidate = (
                    sub_score + _edge_weight(tier, base=base),
                    tuple(sorted((pair, *sub_pairs))),
                )
                best = _better_solution(best, candidate)
            return best

        _, selected_pairs = solve(0, 0)
        pair_keys = set(selected_pairs)
        selected: list[tuple[int, int, AnchorTier]] = [
            (gold_index, prediction_index, tier)
            for (gold_index, prediction_index), tier in candidates.items()
            if (_entity_id(gold[gold_index]), _entity_id(prediction[prediction_index])) in pair_keys
        ]
    else:
        selected = _hungarian_maximum(gold, prediction, candidates)

    selected.sort(key=lambda item: (_entity_id(gold[item[0]]), _entity_id(prediction[item[1]])))
    pairs = [
        AlignmentPair(
            gold_id=_entity_id(gold[gold_index]),
            prediction_id=_entity_id(prediction[prediction_index]),
            anchor_tier=tier,
            type_match=_entity_type(gold[gold_index]) == _entity_type(prediction[prediction_index]),
        )
        for gold_index, prediction_index, tier in selected
    ]
    selected_gold = {pair.gold_id for pair in pairs}
    selected_prediction = {pair.prediction_id for pair in pairs}
    return EntityAlignment(
        pairs=pairs,
        unmatched_gold_ids=sorted(
            (_entity_id(entity) for entity in gold if _entity_id(entity) not in selected_gold)
        ),
        unmatched_prediction_ids=sorted(
            (
                _entity_id(entity)
                for entity in prediction
                if _entity_id(entity) not in selected_prediction
            )
        ),
        type_sensitive=type_sensitive,
        concept_tier_enabled=concept_tier_enabled,
    )


def _score_counts(
    metric: str,
    counts: MetricCounts,
    *,
    gold_support: int,
    prediction_support: int,
    status: MetricStatus = MetricStatus.APPLICABLE,
    empty_is_perfect: bool = False,
    denominator: int | None = None,
    successful_count: int = 0,
    failed_count: int = 0,
    coverage: float | None = None,
    details: dict[str, Any] | None = None,
) -> MetricScore:
    if status is not MetricStatus.APPLICABLE:
        return MetricScore(
            metric=metric,
            status=status,
            counts=counts,
            gold_support=gold_support,
            prediction_support=prediction_support,
            denominator=denominator if denominator is not None else gold_support,
            successful_count=successful_count,
            failed_count=failed_count,
            coverage=coverage,
            details=details or {},
        )
    if gold_support == 0 and prediction_support == 0:
        if not empty_is_perfect:
            return MetricScore(
                metric=metric,
                status=MetricStatus.NOT_APPLICABLE,
                counts=counts,
                gold_support=0,
                prediction_support=0,
                denominator=denominator if denominator is not None else 0,
                successful_count=successful_count,
                failed_count=failed_count,
                coverage=coverage,
                details=details or {},
            )
        precision = recall = f1 = 1.0
    else:
        precision = (
            None
            if gold_support == 0
            else counts.tp / prediction_support
            if prediction_support
            else None
        )
        recall = None if gold_support == 0 else counts.tp / gold_support
        if prediction_support == 0 and gold_support > 0:
            precision = None
        if precision is None or recall is None or precision + recall == 0:
            f1 = 0.0 if gold_support > 0 or prediction_support > 0 else None
        else:
            f1 = 2 * precision * recall / (precision + recall)
        if gold_support == 0 and prediction_support > 0:
            precision = 0.0
            recall = None
            f1 = 0.0
    return MetricScore(
        metric=metric,
        status=MetricStatus.APPLICABLE,
        precision=precision,
        recall=recall,
        f1=f1,
        counts=counts,
        gold_support=gold_support,
        prediction_support=prediction_support,
        denominator=denominator if denominator is not None else gold_support,
        successful_count=successful_count,
        failed_count=failed_count,
        coverage=coverage,
        details=details or {},
    )


def _counts_for_entities(
    gold_entities: Sequence[GoldEntity | MedicalEntity],
    prediction_entities: Sequence[GoldEntity | MedicalEntity],
    alignment: EntityAlignment,
    key: str,
) -> MetricCounts:
    gold_by_id = {_entity_id(entity): entity for entity in gold_entities}
    prediction_by_id = {_entity_id(entity): entity for entity in prediction_entities}
    tp = 0
    fp = len(alignment.unmatched_prediction_ids)
    fn = len(alignment.unmatched_gold_ids)
    for pair in alignment.pairs:
        gold = gold_by_id[pair.gold_id]
        prediction = prediction_by_id[pair.prediction_id]
        if key == "span":
            equal = (
                _entity_type(gold) == _entity_type(prediction)
                and _entity_span(gold) is not None
                and _entity_span(gold) == _entity_span(prediction)
            )
        elif key == "mention":
            equal = (
                _entity_type(gold) == _entity_type(prediction)
                and normalize_text(_entity_surface(gold)) is not None
                and normalize_text(_entity_surface(gold))
                == normalize_text(_entity_surface(prediction))
            )
        elif key == "concept":
            gold_concept = _entity_concept(gold)
            prediction_concept = _entity_concept(prediction)
            equal = (
                _entity_type(gold) == _entity_type(prediction)
                and gold_concept is not None
                and prediction_concept is not None
                and gold_concept == prediction_concept
            )
        elif key == "full":
            equal = _full_entity_equal(gold, prediction)
        else:
            raise ScoringError(f"Unknown entity metric key: {key}")
        if equal:
            tp += 1
        else:
            fp += 1
            fn += 1
    return MetricCounts(tp=tp, fp=fp, fn=fn)


def _full_entity_equal(
    gold: GoldEntity | MedicalEntity, prediction: GoldEntity | MedicalEntity
) -> bool:
    if _entity_type(gold) != _entity_type(prediction):
        return False
    gold_concept = _entity_concept(gold)
    prediction_concept = _entity_concept(prediction)
    if gold_concept is not None and prediction_concept is not None:
        # Exact string equality; no lowercasing or case-folding
        return gold_concept == prediction_concept
    gold_canonical = normalize_text(_entity_canonical(gold))
    prediction_canonical = normalize_text(_entity_canonical(prediction))
    if gold_canonical is not None and prediction_canonical is not None:
        return gold_canonical == prediction_canonical
    gold_surface = normalize_text(_entity_surface(gold))
    prediction_surface = normalize_text(_entity_surface(prediction))
    return gold_surface is not None and gold_surface == prediction_surface


def _concept_mapping_counts(
    gold_entities: Sequence[GoldEntity | MedicalEntity],
    prediction_entities: Sequence[GoldEntity | MedicalEntity],
    alignment: EntityAlignment,
    *,
    is_partial_scope: bool = False,
) -> tuple[MetricCounts, dict[str, int]]:
    """Count concept IDs after text/type alignment, never using IDs to align.

    The protocol deliberately keeps a prediction with the correct mention but
    a wrong concept ID judgeable.  A prediction aligned to Gold without a Gold
    ID is reported as unverifiable, while unmatched predicted IDs are false
    positives whenever the sample has at least one available Gold mapping.
    """

    gold_by_id = {_entity_id(entity): entity for entity in gold_entities}
    prediction_by_id = {_entity_id(entity): entity for entity in prediction_entities}
    gold_concept_ids = {
        entity_id for entity_id, entity in gold_by_id.items() if _entity_concept(entity) is not None
    }
    prediction_concept_ids = {
        entity_id
        for entity_id, entity in prediction_by_id.items()
        if _entity_concept(entity) is not None
    }
    tp = fp = fn = 0
    unverifiable = 0
    unverifiable_prediction_ids: set[str] = set()
    matched_gold = set()
    matched_prediction = set()
    for pair in alignment.pairs:
        gold = gold_by_id[pair.gold_id]
        prediction = prediction_by_id[pair.prediction_id]
        gold_concept = _entity_concept(gold)
        prediction_concept = _entity_concept(prediction)
        if gold_concept is None:
            if prediction_concept is not None:
                unverifiable += 1
                unverifiable_prediction_ids.add(pair.prediction_id)
            continue
        matched_gold.add(pair.gold_id)
        if prediction_concept is None:
            fn += 1
            continue
        matched_prediction.add(pair.prediction_id)
        if gold_concept == prediction_concept:
            tp += 1
        else:
            fp += 1
            fn += 1

    unmatched_gold = gold_concept_ids - matched_gold
    unmatched_prediction = prediction_concept_ids - matched_prediction
    fn += len(unmatched_gold)
    if is_partial_scope:
        # Unmatched predictions outside annotated scope are unverifiable
        unmatched_outside = len(unmatched_prediction - unverifiable_prediction_ids)
        unverifiable += unmatched_outside
        unverifiable_prediction_ids.update(unmatched_prediction)
    else:
        fp += len(unmatched_prediction - unverifiable_prediction_ids) if gold_concept_ids else 0

    judged_prediction_count = (
        len(prediction_concept_ids - unverifiable_prediction_ids) if gold_concept_ids else 0
    )
    return MetricCounts(tp=tp, fp=fp, fn=fn), {
        "gold_concept_unavailable_count": len(gold_entities) - len(gold_concept_ids),
        "unmatched_gold_concept_count": len(unmatched_gold),
        "predicted_concept_unverifiable_count": unverifiable,
        "judgeable_predicted_concept_count": judged_prediction_count,
    }


def score_entity_metrics(
    gold_entities: Sequence[GoldEntity | MedicalEntity],
    prediction_entities: Sequence[GoldEntity | MedicalEntity],
    *,
    is_partial_scope: bool = False,
) -> tuple[EntityAlignment, EntityAlignment, dict[str, MetricScore]]:
    """Score all entity metrics using protocol-prescribed alignments."""

    structural_alignment = align_entities(
        gold_entities,
        prediction_entities,
        type_sensitive=True,
        concept_tier_enabled=True,
    )
    type_alignment = align_entities(
        gold_entities,
        prediction_entities,
        type_sensitive=False,
        concept_tier_enabled=True,
    )
    metrics: dict[str, MetricScore] = {}
    for metric_name, key in (
        ("entity_span_exact_f1_v1", "span"),
        ("entity_mention_normalized_f1_v1", "mention"),
        ("entity_full_f1_v1", "full"),
    ):
        counts = _counts_for_entities(gold_entities, prediction_entities, structural_alignment, key)
        metrics[metric_name] = _score_counts(
            metric_name,
            counts,
            gold_support=len(gold_entities),
            prediction_support=len(prediction_entities),
            empty_is_perfect=True,
        )

    gold_concept_count = sum(_entity_concept(entity) is not None for entity in gold_entities)
    concept_alignment = align_entities(
        gold_entities,
        prediction_entities,
        type_sensitive=True,
        concept_tier_enabled=False,
    )
    concept_counts, concept_details = _concept_mapping_counts(
        gold_entities,
        prediction_entities,
        concept_alignment,
        is_partial_scope=is_partial_scope,
    )
    if gold_concept_count == 0:
        concept_counts = MetricCounts(tp=0, fp=0, fn=0)
        concept_details["judgeable_predicted_concept_count"] = 0
        concept_status = MetricStatus.NOT_EVALUABLE
    else:
        concept_status = MetricStatus.APPLICABLE
    metrics["entity_concept_id_f1_v1"] = _score_counts(
        "entity_concept_id_f1_v1",
        concept_counts,
        gold_support=gold_concept_count,
        prediction_support=concept_counts.prediction_support,
        empty_is_perfect=True,
        status=concept_status,
        details=concept_details,
    )
    concept_accuracy = _score_counts(
        "concept_id_exact_accuracy_v1",
        concept_counts,
        gold_support=gold_concept_count,
        prediction_support=concept_counts.prediction_support,
        denominator=gold_concept_count,
        empty_is_perfect=False,
        status=concept_status,
        details=concept_details,
    )
    if concept_status is MetricStatus.APPLICABLE and gold_concept_count:
        concept_accuracy = concept_accuracy.model_copy(
            update={"accuracy": concept_counts.tp / gold_concept_count}
        )
    metrics["concept_id_exact_accuracy_v1"] = concept_accuracy
    metrics["concept_mapping_recall_v1"] = _score_counts(
        "concept_mapping_recall_v1",
        concept_counts,
        gold_support=gold_concept_count,
        prediction_support=concept_counts.prediction_support,
        denominator=gold_concept_count,
        empty_is_perfect=False,
        status=concept_status,
        details=concept_details,
    )
    judged_prediction_count = concept_details["judgeable_predicted_concept_count"]
    if concept_status is MetricStatus.NOT_EVALUABLE:
        precision_counts = MetricCounts(tp=0, fp=0, fn=0)
        precision_status = MetricStatus.NOT_EVALUABLE
        precision_support = 0
    else:
        precision_counts = MetricCounts(
            tp=concept_counts.tp,
            fp=concept_counts.fp,
            fn=0,
        )
        precision_status = (
            MetricStatus.APPLICABLE if judged_prediction_count else MetricStatus.NOT_APPLICABLE
        )
        precision_support = judged_prediction_count
    metrics["concept_mapping_precision_v1"] = _score_counts(
        "concept_mapping_precision_v1",
        precision_counts,
        gold_support=precision_counts.gold_support,
        prediction_support=precision_support,
        denominator=judged_prediction_count,
        empty_is_perfect=False,
        status=precision_status,
        details=concept_details,
    )

    type_correct = sum(pair.type_match for pair in type_alignment.pairs)
    type_pairs = len(type_alignment.pairs)
    metrics["entity_type_accuracy_v1"] = MetricScore(
        metric="entity_type_accuracy_v1",
        status=MetricStatus.APPLICABLE if type_pairs else MetricStatus.NOT_APPLICABLE,
        accuracy=type_correct / type_pairs if type_pairs else None,
        counts=MetricCounts(
            tp=type_correct,
            fp=type_pairs - type_correct,
            fn=type_pairs - type_correct,
        ),
        gold_support=type_pairs,
        prediction_support=type_pairs,
        denominator=type_pairs,
        details={
            "aligned_pair_count": type_pairs,
            "unmatched_gold_count": len(type_alignment.unmatched_gold_ids),
            "unmatched_prediction_count": len(type_alignment.unmatched_prediction_ids),
        },
    )
    duplicate_count = _duplicate_prediction_count(prediction_entities)
    metrics["entity_duplicate_rate_v1"] = _diagnostic_rate(
        "entity_duplicate_rate_v1",
        duplicate_count,
        len(prediction_entities),
    )
    return structural_alignment, type_alignment, metrics


def _duplicate_prediction_count(entities: Sequence[GoldEntity | MedicalEntity]) -> int:
    keys = Counter(
        (
            _entity_type(entity),
            normalize_text(_entity_canonical(entity)),
            normalize_text(_entity_surface(entity)),
            _entity_span(entity),
            _entity_concept(entity),
        )
        for entity in entities
    )
    return sum(count - 1 for count in keys.values() if count > 1)


def _diagnostic_rate(metric: str, numerator: int, denominator: int) -> MetricScore:
    if denominator == 0:
        return _score_counts(
            metric,
            MetricCounts(tp=0, fp=0, fn=0),
            gold_support=0,
            prediction_support=0,
            status=MetricStatus.NOT_APPLICABLE,
            denominator=0,
        )
    rate = numerator / denominator
    return MetricScore(
        metric=metric,
        status=MetricStatus.APPLICABLE,
        accuracy=rate,
        counts=MetricCounts(tp=numerator, fp=0, fn=denominator - numerator),
        gold_support=denominator,
        prediction_support=numerator,
        denominator=denominator,
    )


def _gold_relation_key(relation: GoldRelation) -> tuple[str, str, str]:
    return relation.source_entity_id, relation.relation_type, relation.target_entity_id


def _prediction_relation_id(relation: MedicalRelation, index: int) -> str:
    return relation.id or f"relation_{index}"


def _relation_id(relation: GoldRelation | MedicalRelation, index: int) -> str:
    if isinstance(relation, GoldRelation):
        return relation.annotation_id
    return _prediction_relation_id(relation, index)


def _relation_source(relation: GoldRelation | MedicalRelation) -> str:
    return relation.source_entity_id if isinstance(relation, GoldRelation) else relation.source


def _relation_target(relation: GoldRelation | MedicalRelation) -> str:
    return relation.target_entity_id if isinstance(relation, GoldRelation) else relation.target


def _relation_label(relation: GoldRelation | MedicalRelation) -> str:
    return relation.relation_type if isinstance(relation, GoldRelation) else relation.relation


def _relation_alignment(
    gold_relations: Sequence[GoldRelation | MedicalRelation],
    prediction_relations: Sequence[GoldRelation | MedicalRelation],
    entity_alignment: EntityAlignment,
    *,
    endpoint_only: bool = False,
) -> RelationAlignment:
    gold_by_key: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    prediction_by_key: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    gold_ids: dict[str, GoldRelation | MedicalRelation] = {}
    pred_ids: dict[str, MedicalRelation | GoldRelation] = {}
    inverse = entity_alignment.prediction_to_gold
    for index, relation in enumerate(gold_relations):
        relation_id = _relation_id(relation, index)
        if relation_id in gold_ids:
            raise ScoringError(f"duplicate Gold relation ID: {relation_id!r}")
        gold_ids[relation_id] = relation
        gold_by_key[
            (_relation_source(relation), _relation_label(relation), _relation_target(relation))
        ].append(relation_id)
    for index, relation in enumerate(prediction_relations):
        relation_id = _relation_id(relation, index)
        if relation_id in pred_ids:
            raise ScoringError(f"duplicate prediction relation ID: {relation_id!r}")
        pred_ids[relation_id] = relation
        mapped_source = inverse.get(_relation_source(relation))
        mapped_target = inverse.get(_relation_target(relation))
        label = _relation_label(relation)
        if mapped_source is not None and mapped_target is not None:
            key = (mapped_source, "*" if endpoint_only else label, mapped_target)
            prediction_by_key[key].append(relation_id)

    pairs: list[tuple[str, str]] = []
    used_gold: set[str] = set()
    used_prediction: set[str] = set()
    for key in sorted(prediction_by_key):
        if endpoint_only:
            candidates = [
                gold_key
                for gold_key in sorted(gold_by_key)
                if gold_key[0] == key[0] and gold_key[2] == key[2]
            ]
            gold_ids_for_key = [item for candidate in candidates for item in gold_by_key[candidate]]
        else:
            gold_ids_for_key = gold_by_key.get(key, [])
        for gold_id, prediction_id in zip(sorted(gold_ids_for_key), sorted(prediction_by_key[key])):
            if gold_id in used_gold or prediction_id in used_prediction:
                continue
            pairs.append((gold_id, prediction_id))
            used_gold.add(gold_id)
            used_prediction.add(prediction_id)
    return RelationAlignment(
        pairs=sorted(pairs),
        unmatched_gold_ids=sorted(set(gold_ids) - used_gold),
        unmatched_prediction_ids=sorted(set(pred_ids) - used_prediction),
    )


def _relation_counts(
    alignment: RelationAlignment,
    gold_relations: Sequence[GoldRelation | MedicalRelation],
    prediction_relations: Sequence[GoldRelation | MedicalRelation],
    *,
    compare_type: bool,
) -> MetricCounts:
    gold_by_id = {
        _relation_id(relation, index): relation for index, relation in enumerate(gold_relations)
    }
    prediction_by_id = {
        _relation_id(relation, index): relation
        for index, relation in enumerate(prediction_relations)
    }
    tp = len(alignment.pairs)
    if compare_type:
        tp = 0
        for gold_id, prediction_id in alignment.pairs:
            gold = gold_by_id[gold_id]
            prediction = prediction_by_id[prediction_id]
            gold_type = _relation_label(gold)
            prediction_type = _relation_label(prediction)
            if gold_type == prediction_type:
                tp += 1
    return MetricCounts(
        tp=tp,
        fp=len(alignment.unmatched_prediction_ids) + (len(alignment.pairs) - tp),
        fn=len(alignment.unmatched_gold_ids) + (len(alignment.pairs) - tp),
    )


def score_relation_metrics(
    gold_relations: Sequence[GoldRelation | MedicalRelation],
    prediction_relations: Sequence[MedicalRelation | GoldRelation],
    entity_alignment: EntityAlignment,
) -> tuple[RelationAlignment, dict[str, MetricScore]]:
    exact_alignment = _relation_alignment(
        gold_relations,
        prediction_relations,
        entity_alignment,
        endpoint_only=False,
    )
    endpoint_alignment = _relation_alignment(
        gold_relations,
        prediction_relations,
        entity_alignment,
        endpoint_only=True,
    )
    metrics: dict[str, MetricScore] = {}
    full_counts = _relation_counts(
        exact_alignment,
        gold_relations,
        prediction_relations,
        compare_type=True,
    )
    metrics["relation_full_f1_v1"] = _score_counts(
        "relation_full_f1_v1",
        full_counts,
        gold_support=len(gold_relations),
        prediction_support=len(prediction_relations),
        empty_is_perfect=True,
    )
    type_counts = _relation_counts(
        endpoint_alignment,
        gold_relations,
        prediction_relations,
        compare_type=True,
    )
    metrics["relation_type_f1_v1"] = _score_counts(
        "relation_type_f1_v1",
        type_counts,
        gold_support=len(gold_relations),
        prediction_support=len(prediction_relations),
        empty_is_perfect=True,
    )
    endpoint_counts = _relation_counts(
        endpoint_alignment,
        gold_relations,
        prediction_relations,
        compare_type=False,
    )
    metrics["relation_endpoint_f1_v1"] = _score_counts(
        "relation_endpoint_f1_v1",
        endpoint_counts,
        gold_support=len(gold_relations),
        prediction_support=len(prediction_relations),
        empty_is_perfect=True,
    )
    duplicate_count = _duplicate_relation_count(prediction_relations)
    metrics["relation_duplicate_rate_v1"] = _diagnostic_rate(
        "relation_duplicate_rate_v1",
        duplicate_count,
        len(prediction_relations),
    )
    metrics["relation_direction_error_rate_v1"] = _direction_error_score(
        gold_relations,
        prediction_relations,
        entity_alignment,
    )
    return exact_alignment, metrics


def _duplicate_relation_count(relations: Sequence[GoldRelation | MedicalRelation]) -> int:
    keys: Counter[tuple[str, str, str]] = Counter()
    for index, relation in enumerate(relations):
        keys[
            (_relation_source(relation), _relation_label(relation), _relation_target(relation))
        ] += 1
    return sum(count - 1 for count in keys.values() if count > 1)


def _direction_error_score(
    gold_relations: Sequence[GoldRelation | MedicalRelation],
    prediction_relations: Sequence[MedicalRelation | GoldRelation],
    entity_alignment: EntityAlignment,
) -> MetricScore:
    if not gold_relations and not prediction_relations:
        return _score_counts(
            "relation_direction_error_rate_v1",
            MetricCounts(tp=0, fp=0, fn=0),
            gold_support=0,
            prediction_support=0,
            status=MetricStatus.NOT_APPLICABLE,
        )
    gold_keys = {
        (_relation_source(relation), _relation_label(relation), _relation_target(relation))
        for relation in gold_relations
    }
    inverse = entity_alignment.prediction_to_gold
    errors = 0
    for relation in prediction_relations:
        source = _relation_source(relation)
        target = _relation_target(relation)
        label = _relation_label(relation)
        mapped = (inverse.get(source), label, inverse.get(target))
        reverse = (mapped[2], label, mapped[0])
        if reverse in gold_keys and mapped not in gold_keys:
            errors += 1
    return _diagnostic_rate("relation_direction_error_rate_v1", errors, len(prediction_relations))


def _gold_context_value(relation: GoldRelation, field: str) -> str | bool | None:
    context = relation.context
    if context is None:
        return None
    if field == "negated":
        if context.negation == "negated":
            return True
        if context.negation == "affirmed":
            return False
        return None
    value = context.temporality
    return None if value in {"unknown", "unavailable", "not_applicable"} else value


def _prediction_context_value(relation: MedicalRelation, field: str) -> str | bool:
    return (
        relation.negated if field == "negated" else normalize_text(relation.temporal) or "unknown"
    )


def _score_relation_context(
    metric: str,
    field: str,
    gold_relations: Sequence[GoldRelation],
    prediction_relations: Sequence[MedicalRelation],
    relation_alignment: RelationAlignment,
) -> MetricScore:
    gold_by_id = {relation.annotation_id: relation for relation in gold_relations}
    pred_by_id = {
        _prediction_relation_id(relation, index): relation
        for index, relation in enumerate(prediction_relations)
    }
    applicable_gold = {
        relation_id: relation
        for relation_id, relation in gold_by_id.items()
        if _gold_context_value(relation, field) is not None
    }
    if not applicable_gold:
        extra_assertions = sum(
            1
            for p in prediction_relations
            if (
                p.negated
                if field == "negated"
                else bool(p.temporal and p.temporal.lower() not in {"unknown", "unavailable"})
            )
        )
        if extra_assertions == 0:
            return _score_counts(
                metric,
                MetricCounts(tp=0, fp=0, fn=0),
                gold_support=0,
                prediction_support=0,
                status=MetricStatus.NOT_APPLICABLE,
            )
        return _score_counts(
            metric,
            MetricCounts(tp=0, fp=extra_assertions, fn=0),
            gold_support=0,
            prediction_support=extra_assertions,
            status=MetricStatus.NOT_EVALUABLE,
        )
    tp = fp = fn = 0
    matched_pred = set()
    for gold_id, pred_id in relation_alignment.pairs:
        if gold_id not in applicable_gold:
            continue
        matched_pred.add(pred_id)
        if _gold_context_value(applicable_gold[gold_id], field) == _prediction_context_value(
            pred_by_id[pred_id], field
        ):
            tp += 1
        else:
            fp += 1
            fn += 1
    fn += len(set(applicable_gold) - {gold_id for gold_id, _ in relation_alignment.pairs})

    # Count judgeable extra predicted assertions
    unaligned_pred_assertions = 0
    for pred_id, pred_rel in pred_by_id.items():
        if pred_id not in matched_pred:
            has_assertion = (
                pred_rel.negated
                if field == "negated"
                else bool(
                    pred_rel.temporal
                    and pred_rel.temporal.lower() not in {"unknown", "unavailable"}
                )
            )
            if has_assertion:
                unaligned_pred_assertions += 1
    fp += unaligned_pred_assertions

    gold_count = len(applicable_gold)
    accuracy = tp / gold_count if gold_count else None
    score = _score_counts(
        metric,
        MetricCounts(tp=tp, fp=fp, fn=fn),
        gold_support=gold_count,
        prediction_support=tp + fp,
        empty_is_perfect=True,
        details={
            "applicable_gold_count": gold_count,
            "extra_predicted_assertions": unaligned_pred_assertions,
        },
    )
    if score.status is MetricStatus.APPLICABLE and accuracy is not None:
        score = score.model_copy(update={"accuracy": accuracy})
    return score


def _not_evaluable_context_metric(metric: str, reason: str) -> MetricScore:
    return _score_counts(
        metric,
        MetricCounts(tp=0, fp=0, fn=0),
        gold_support=0,
        prediction_support=0,
        status=MetricStatus.NOT_EVALUABLE,
        details={"reason": reason},
    )


def _score_grounding(
    gold_record: GoldRecord,
    prediction_graph: GraphIR,
    entity_alignment: EntityAlignment,
    relation_alignment: RelationAlignment,
) -> dict[str, MetricScore]:
    # Only treat approved/adjudicated Gold evidence as verified Gold
    verified_evidence = [
        ev
        for ev in gold_record.evidence
        if ev.provenance is not None
        and ev.provenance.review_status in {"approved", "adjudicated"}
        and ev.provenance.adjudication_decision in {"accept", "modify"}
    ]
    if not verified_evidence:
        score = _score_counts(
            "evidence_span_exact_f1_v1",
            MetricCounts(tp=0, fp=0, fn=0),
            gold_support=0,
            prediction_support=0,
            status=MetricStatus.NOT_EVALUABLE,
        )
        return {
            "evidence_span_exact_f1_v1": score,
            "evidence_attribution_accuracy_v1": score.model_copy(
                update={"metric": "evidence_attribution_accuracy_v1"}
            ),
        }
    gold_target_to_pred: dict[tuple[str, str], str] = {}
    for pair in entity_alignment.pairs:
        gold_target_to_pred[("entity", pair.gold_id)] = pair.prediction_id
    relation_pred_ids = {
        _prediction_relation_id(relation, index): relation
        for index, relation in enumerate(prediction_graph.relations)
    }
    for gold_id, pred_id in relation_alignment.pairs:
        gold_target_to_pred[("relation", gold_id)] = pred_id

    # Do NOT impute document identity from Gold.
    prediction_evidence: list[
        tuple[tuple[str, str], str | None, str | None, tuple[int, int] | None, str | None]
    ] = []
    for entity in prediction_graph.entities:
        has_span = entity.provenance is not None and entity.provenance.text_span is not None
        prediction_evidence.append(
            (
                ("entity", entity.id),
                entity.provenance.document_id if has_span and entity.provenance else None,
                entity.provenance.sentence_id if has_span and entity.provenance else None,
                tuple(entity.provenance.text_span) if has_span and entity.provenance else None,
                entity.id,
            )
        )
    for relation_id, relation in relation_pred_ids.items():
        has_span = relation.provenance is not None and relation.provenance.text_span is not None
        prediction_evidence.append(
            (
                ("relation", relation_id),
                relation.provenance.document_id if has_span and relation.provenance else None,
                relation.provenance.sentence_id if has_span and relation.provenance else None,
                tuple(relation.provenance.text_span) if has_span and relation.provenance else None,
                relation_id,
            )
        )

    used_prediction: set[int] = set()
    exact_matches: list[tuple[int, int]] = []
    mismatches: list[tuple[int, int]] = []

    # Pass 1: Match exact evidence candidates before consuming mismatched candidates!
    # Requires correct aligned target, source doc, applicable sentence ID, and exact span.
    # When Gold sentence is unavailable, do not require predicted sentence ID to be missing.
    for gold_idx, evidence in enumerate(verified_evidence):
        target = (
            ("entity", evidence.entity_annotation_id)
            if evidence.entity_annotation_id
            else ("relation", evidence.relation_annotation_id)
        )
        pred_target = gold_target_to_pred.get(target)
        if pred_target is None:
            continue
        expected_target = (target[0], pred_target)
        gold_doc = evidence.source_document_id
        gold_sentence = evidence.sentence_id
        gold_span = (evidence.span.start, evidence.span.end)

        for pred_idx, pred_item in enumerate(prediction_evidence):
            if pred_idx in used_prediction:
                continue
            if pred_item[0] != expected_target:
                continue
            doc_matches = pred_item[1] is not None and pred_item[1] == gold_doc
            sentence_matches = (gold_sentence is None) or (pred_item[2] == gold_sentence)
            span_matches = pred_item[3] == gold_span
            if doc_matches and sentence_matches and span_matches:
                exact_matches.append((gold_idx, pred_idx))
                used_prediction.add(pred_idx)
                break

    matched_gold_exact = {gi for gi, _ in exact_matches}

    # Pass 2: Consume remaining mismatched candidates with the same target
    for gold_idx, evidence in enumerate(verified_evidence):
        if gold_idx in matched_gold_exact:
            continue
        target = (
            ("entity", evidence.entity_annotation_id)
            if evidence.entity_annotation_id
            else ("relation", evidence.relation_annotation_id)
        )
        pred_target = gold_target_to_pred.get(target)
        if pred_target is None:
            continue
        expected_target = (target[0], pred_target)
        for pred_idx, pred_item in enumerate(prediction_evidence):
            if pred_idx in used_prediction:
                continue
            if pred_item[0] == expected_target:
                mismatches.append((gold_idx, pred_idx))
                used_prediction.add(pred_idx)
                break

    tp = len(exact_matches)
    fn = len(verified_evidence) - tp
    fp = len(mismatches) + (len(prediction_evidence) - len(exact_matches) - len(mismatches))

    gold_total = len(verified_evidence)
    # Evidence attribution requires aligned target, doc, applicable sentence, and exact span.
    attribution_accuracy = tp / gold_total if gold_total > 0 else None

    span_score = _score_counts(
        "evidence_span_exact_f1_v1",
        MetricCounts(tp=tp, fp=fp, fn=fn),
        gold_support=gold_total,
        prediction_support=len(prediction_evidence),
        empty_is_perfect=False,
    )
    attr_score = MetricScore(
        metric="evidence_attribution_accuracy_v1",
        status=MetricStatus.APPLICABLE if gold_total else MetricStatus.NOT_EVALUABLE,
        accuracy=attribution_accuracy,
        counts=MetricCounts(tp=tp, fp=fp, fn=fn),
        gold_support=gold_total,
        prediction_support=len(prediction_evidence),
        denominator=gold_total,
        details={
            "exact_matches": tp,
            "mismatched_candidates": len(mismatches),
            "unmatched_gold_count": len(verified_evidence) - tp - len(mismatches),
        },
    )
    return {
        "evidence_span_exact_f1_v1": span_score,
        "evidence_attribution_accuracy_v1": attr_score,
    }


def _graph_entities(record_or_graph: GoldRecord | GraphIR) -> Sequence[GoldEntity | MedicalEntity]:
    return record_or_graph.entities


def _graph_relations(
    record_or_graph: GoldRecord | GraphIR,
) -> Sequence[GoldRelation | MedicalRelation]:
    return record_or_graph.relations


def _gold_record_as_graph(record: GoldRecord) -> GraphIR:
    """Adapt Gold annotations to the unchanged historical semantic comparator."""

    entities = [
        MedicalEntity(
            id=entity.annotation_id,
            type=entity.entity_type,
            surface_form=entity.mention,
            canonical_name=entity.canonical_name,
            concept_id=(entity.concept_mapping.concept_id if entity.concept_mapping else None),
            provenance={
                "document_id": entity.source_document_id,
                "sentence_id": entity.sentence_id,
                "text_span": (entity.span.start, entity.span.end),
            },
        )
        for entity in record.entities
    ]
    relations = [
        MedicalRelation(
            id=relation.annotation_id,
            source=relation.source_entity_id,
            relation=relation.relation_type,
            target=relation.target_entity_id,
            negated=(relation.context.negation == "negated" if relation.context else False),
            temporal=(relation.context.temporality if relation.context else None),
        )
        for relation in record.relations
    ]
    return GraphIR(document_id=record.source_document_id, entities=entities, relations=relations)


def _historical_exact_metrics(
    gold: GoldRecord | GraphIR,
    prediction: GraphIR,
) -> dict[str, MetricScore]:
    gold_graph = _gold_record_as_graph(gold) if isinstance(gold, GoldRecord) else gold
    try:
        comparison = compare_graphs(prediction, gold_graph)
    except SemanticNormalizationError as exc:
        return {
            metric: _score_counts(
                metric,
                MetricCounts(tp=0, fp=0, fn=0),
                gold_support=0,
                prediction_support=0,
                status=MetricStatus.NOT_EVALUABLE,
                details={"reason": str(exc)},
            )
            for metric in (
                "entity_exact_match",
                "relation_exact_match",
                "semantic_exact_match",
            )
        }
    result: dict[str, MetricScore] = {}
    for metric, value in (
        ("entity_exact_match", comparison.entity_exact_match),
        ("relation_exact_match", comparison.relation_exact_match),
        ("semantic_exact_match", comparison.semantic_exact_match),
    ):
        result[metric] = _score_counts(
            metric,
            MetricCounts(tp=int(value), fp=int(not value), fn=int(not value)),
            gold_support=1,
            prediction_support=1,
            denominator=1,
        )
    return result


def _empty_alignment(*, type_sensitive: bool, concept_tier_enabled: bool) -> EntityAlignment:
    return EntityAlignment(
        pairs=[],
        unmatched_gold_ids=[],
        unmatched_prediction_ids=[],
        type_sensitive=type_sensitive,
        concept_tier_enabled=concept_tier_enabled,
    )


def _filtered_entity_alignment(
    alignment: EntityAlignment,
    gold_ids: set[str],
    prediction_ids: set[str],
) -> EntityAlignment:
    return EntityAlignment(
        pairs=[
            pair
            for pair in alignment.pairs
            if pair.gold_id in gold_ids and pair.prediction_id in prediction_ids
        ],
        unmatched_gold_ids=sorted(
            gold_id for gold_id in alignment.unmatched_gold_ids if gold_id in gold_ids
        ),
        unmatched_prediction_ids=sorted(
            prediction_id
            for prediction_id in alignment.unmatched_prediction_ids
            if prediction_id in prediction_ids
        ),
        type_sensitive=alignment.type_sensitive,
        concept_tier_enabled=alignment.concept_tier_enabled,
    )


def _category_entity_metrics(
    gold: GoldRecord | GraphIR,
    prediction: GraphIR,
    alignment: EntityAlignment,
    *,
    categories: tuple[str, ...] = ENTITY_CATEGORIES,
) -> dict[str, MetricScore]:
    result: dict[str, MetricScore] = {}
    gold_by_id = {_entity_id(entity): entity for entity in gold.entities}
    prediction_by_id = {_entity_id(entity): entity for entity in prediction.entities}
    gold_unavailable_record = isinstance(gold, GoldRecord) and not _is_gold_record_available(gold)
    gold_partial = isinstance(gold, GoldRecord) and gold.annotation_status == "partial"
    for category in categories:
        gold_entities = [entity for entity in gold.entities if _entity_type(entity) == category]
        prediction_entities = [
            entity for entity in prediction.entities if _entity_type(entity) == category
        ]
        if gold_unavailable_record or (
            isinstance(gold, GoldRecord)
            and (
                any(
                    entity.annotation_status in UNAVAILABLE_GOLD_STATUSES
                    for entity in gold_entities
                )
                or (gold_partial and not gold_entities)
            )
        ):
            result[category] = _score_counts(
                f"entity_{category.lower()}_f1_v1",
                MetricCounts(tp=0, fp=0, fn=0),
                gold_support=0,
                prediction_support=0,
                status=MetricStatus.NOT_EVALUABLE,
            )
            continue
        category_alignment = _filtered_entity_alignment(
            alignment,
            set(gold_by_id) & {_entity_id(entity) for entity in gold_entities},
            set(prediction_by_id) & {_entity_id(entity) for entity in prediction_entities},
        )
        counts = _counts_for_entities(
            gold_entities,
            prediction_entities,
            category_alignment,
            "full",
        )
        result[category] = _score_counts(
            f"entity_{category.lower()}_f1_v1",
            counts,
            gold_support=len(gold_entities),
            prediction_support=len(prediction_entities),
            empty_is_perfect=False,
        )
    return result


def _filtered_relation_alignment(
    alignment: RelationAlignment,
    gold_ids: set[str],
    prediction_ids: set[str],
) -> RelationAlignment:
    return RelationAlignment(
        pairs=[
            pair for pair in alignment.pairs if pair[0] in gold_ids and pair[1] in prediction_ids
        ],
        unmatched_gold_ids=sorted(
            relation_id for relation_id in alignment.unmatched_gold_ids if relation_id in gold_ids
        ),
        unmatched_prediction_ids=sorted(
            relation_id
            for relation_id in alignment.unmatched_prediction_ids
            if relation_id in prediction_ids
        ),
    )


def _category_relation_metrics(
    gold: GoldRecord | GraphIR,
    prediction: GraphIR,
    alignment: RelationAlignment,
    *,
    categories: tuple[str, ...] = RELATION_CATEGORIES,
) -> dict[str, MetricScore]:
    result: dict[str, MetricScore] = {}
    gold_ids = {
        _relation_id(relation, index): relation for index, relation in enumerate(gold.relations)
    }
    prediction_ids = {
        _relation_id(relation, index): relation
        for index, relation in enumerate(prediction.relations)
    }
    gold_unavailable_record = isinstance(gold, GoldRecord) and not _is_gold_record_available(gold)
    gold_partial = isinstance(gold, GoldRecord) and gold.annotation_status == "partial"
    for category in categories:
        category_gold_ids = {
            relation_id
            for relation_id, relation in gold_ids.items()
            if _relation_label(relation) == category
        }
        category_prediction_ids = {
            relation_id
            for relation_id, relation in prediction_ids.items()
            if _relation_label(relation) == category
        }
        category_gold = [gold_ids[relation_id] for relation_id in sorted(category_gold_ids)]
        category_prediction = [
            prediction_ids[relation_id] for relation_id in sorted(category_prediction_ids)
        ]
        if gold_unavailable_record or (
            isinstance(gold, GoldRecord)
            and (
                any(
                    relation.annotation_status in UNAVAILABLE_GOLD_STATUSES
                    for relation in category_gold
                )
                or (gold_partial and not category_gold)
            )
        ):
            result[category] = _score_counts(
                f"relation_{category.lower()}_f1_v1",
                MetricCounts(tp=0, fp=0, fn=0),
                gold_support=0,
                prediction_support=0,
                status=MetricStatus.NOT_EVALUABLE,
            )
            continue
        category_alignment = _filtered_relation_alignment(
            alignment,
            category_gold_ids,
            category_prediction_ids,
        )
        counts = _relation_counts(
            category_alignment,
            category_gold,
            category_prediction,
            compare_type=True,
        )
        result[category] = _score_counts(
            f"relation_{category.lower()}_f1_v1",
            counts,
            gold_support=len(category_gold),
            prediction_support=len(category_prediction),
            empty_is_perfect=False,
        )
    return result


def _uniform_non_evaluable_graph_score(
    sample_id: str,
    outcome: PredictionOutcome,
    status: MetricStatus,
    *,
    include_categories: bool = False,
    entity_categories: tuple[str, ...] = ENTITY_CATEGORIES,
    relation_categories: tuple[str, ...] = RELATION_CATEGORIES,
) -> GraphPairScore:
    empty = _empty_alignment(type_sensitive=True, concept_tier_enabled=True)
    empty_type = _empty_alignment(type_sensitive=False, concept_tier_enabled=True)
    empty_relation = RelationAlignment()
    metrics: dict[str, MetricScore] = {}
    for name in (
        "entity_span_exact_f1_v1",
        "entity_mention_normalized_f1_v1",
        "entity_full_f1_v1",
        "entity_concept_id_f1_v1",
        "concept_id_exact_accuracy_v1",
        "concept_mapping_precision_v1",
        "concept_mapping_recall_v1",
        "entity_type_accuracy_v1",
        "entity_duplicate_rate_v1",
        "relation_full_f1_v1",
        "relation_type_f1_v1",
        "relation_endpoint_f1_v1",
        "relation_duplicate_rate_v1",
        "relation_direction_error_rate_v1",
    ):
        metrics[name] = _score_counts(
            name,
            MetricCounts(tp=0, fp=0, fn=0),
            gold_support=0,
            prediction_support=0,
            status=status,
        )
    relation_metrics = {
        name: metrics.pop(name)
        for name in (
            "relation_full_f1_v1",
            "relation_type_f1_v1",
            "relation_endpoint_f1_v1",
        )
    }
    entity_metrics = metrics
    context_metrics = {
        name: _score_counts(
            name,
            MetricCounts(tp=0, fp=0, fn=0),
            gold_support=0,
            prediction_support=0,
            status=status,
        )
        for name in (
            "negation_exact_accuracy_v1",
            "certainty_exact_accuracy_v1",
            "temporality_exact_accuracy_v1",
            "experiencer_exact_accuracy_v1",
            "context_complete_f1_v1",
        )
    }
    grounding_metrics = {
        name: _score_counts(
            name,
            MetricCounts(tp=0, fp=0, fn=0),
            gold_support=0,
            prediction_support=0,
            status=status,
        )
        for name in (
            "evidence_span_exact_f1_v1",
            "evidence_attribution_accuracy_v1",
        )
    }
    graph_metric = _score_counts(
        "graph_exact_match_v1",
        MetricCounts(tp=0, fp=0, fn=0),
        gold_support=0,
        prediction_support=0,
        status=status,
    )
    historical_metrics = {
        name: _score_counts(
            name,
            MetricCounts(tp=0, fp=0, fn=0),
            gold_support=0,
            prediction_support=0,
            status=status,
        )
        for name in ("entity_exact_match", "relation_exact_match", "semantic_exact_match")
    }
    entity_category_metrics = (
        {
            category: _score_counts(
                f"entity_{category.lower()}_f1_v1",
                MetricCounts(tp=0, fp=0, fn=0),
                gold_support=0,
                prediction_support=0,
                status=status,
            )
            for category in entity_categories
        }
        if include_categories
        else {}
    )
    relation_category_metrics = (
        {
            category: _score_counts(
                f"relation_{category.lower()}_f1_v1",
                MetricCounts(tp=0, fp=0, fn=0),
                gold_support=0,
                prediction_support=0,
                status=status,
            )
            for category in relation_categories
        }
        if include_categories
        else {}
    )
    return GraphPairScore(
        sample_id=sample_id,
        outcome=outcome,
        entity_alignment=empty,
        concept_alignment=empty,
        type_alignment=empty_type,
        relation_alignment=empty_relation,
        entity_metrics=entity_metrics,
        relation_metrics=relation_metrics,
        context_metrics=context_metrics,
        grounding_metrics=grounding_metrics,
        entity_category_metrics=entity_category_metrics,
        relation_category_metrics=relation_category_metrics,
        graph_metrics={"graph_exact_match_v1": graph_metric},
        historical_metrics=historical_metrics,
        graph_exact_match=None,
    )


def _failed_graph_score(sample_id: str, outcome: PredictionOutcome) -> GraphPairScore:
    return _uniform_non_evaluable_graph_score(
        sample_id,
        outcome,
        MetricStatus.NOT_EVALUABLE_DUE_TO_INFERENCE_FAILURE,
    )


def _unavailable_gold_graph_score(sample_id: str, outcome: PredictionOutcome) -> GraphPairScore:
    return _uniform_non_evaluable_graph_score(
        sample_id,
        outcome,
        MetricStatus.NOT_EVALUABLE,
        include_categories=True,
    )


def _coerce_prediction(
    prediction: StudentPrediction | GraphIR | None,
    *,
    sample_id: str,
    schema_policy: Literal["r5", "r6_full"] = "r5",
) -> tuple[PredictionOutcome, GraphIR | None, bool, bool, bool]:
    """Coerce prediction to (outcome, graph, generation_success, parse_success, ontology_valid).

    A parsed but ontology-invalid prediction counts as generation_success=True,
    parse_success=True, ontology_valid=False, and is scored for extraction without
    being converted into an inference failure.
    """
    if prediction is None:
        return PredictionOutcome.MISSING_PREDICTION, None, False, False, False
    if isinstance(prediction, GraphIR):
        validation = (
            validate_full_schema_graph(prediction)
            if schema_policy == "r6_full"
            else OntologyValidator().validate(prediction)
        )
        is_empty = not prediction.entities and not prediction.relations
        if validation.is_valid:
            outcome = (
                PredictionOutcome.SUCCESSFUL_EMPTY_GRAPH if is_empty else PredictionOutcome.SUCCESS
            )
            return outcome, prediction, True, True, True
        else:
            return PredictionOutcome.ONTOLOGY_INVALID, prediction, True, True, False
    if not isinstance(prediction, StudentPrediction):
        raise ScoringError(f"Unsupported prediction type for {sample_id!r}")
    if prediction.sample_id != sample_id:
        raise ScoringError(
            f"Prediction sample_id {prediction.sample_id!r} does not match {sample_id!r}"
        )
    if prediction.status is StudentPredictionStatus.GENERATION_ERROR:
        return PredictionOutcome.GENERATION_ERROR, None, False, False, False
    if prediction.status is StudentPredictionStatus.PARSE_ERROR:
        return PredictionOutcome.MALFORMED_JSON, None, True, False, False
    if prediction.status is StudentPredictionStatus.ONTOLOGY_INVALID:
        return PredictionOutcome.ONTOLOGY_INVALID, prediction.graph, True, True, False
    if prediction.graph is None:
        raise ScoringError("A valid StudentPrediction must contain GraphIR")
    if schema_policy == "r6_full":
        validation = validate_full_schema_graph(prediction.graph)
        if not validation.is_valid:
            return PredictionOutcome.ONTOLOGY_INVALID, prediction.graph, True, True, False
    outcome = (
        PredictionOutcome.SUCCESSFUL_EMPTY_GRAPH
        if not prediction.graph.entities and not prediction.graph.relations
        else PredictionOutcome.SUCCESS
    )
    return outcome, prediction.graph, True, True, True


def _score_graph_pair_impl(
    gold: GoldRecord | GraphIR,
    prediction: StudentPrediction | GraphIR | None,
    *,
    sample_id: str | None = None,
    schema_policy: Literal["r5", "r6_full"] = "r5",
) -> GraphPairScore:
    """Score one parsed graph against Gold without using historical comparators."""

    resolved_id = sample_id or (
        gold.sample_id if isinstance(gold, GoldRecord) else gold.document_id or "sample"
    )
    if schema_policy == "r6_full" and isinstance(gold, GraphIR):
        gold_validation = validate_full_schema_graph(gold)
        if not gold_validation.is_valid:
            raise ScoringError(
                f"Gold GraphIR {resolved_id!r} violates the full R3 schema: "
                f"{validation_summary(gold_validation)}"
            )
    outcome, graph, _, _, _ = _coerce_prediction(
        prediction,
        sample_id=resolved_id,
        schema_policy=schema_policy,
    )
    if not _is_gold_record_available(gold):
        return _uniform_non_evaluable_graph_score(
            resolved_id,
            outcome,
            MetricStatus.NOT_EVALUABLE,
            include_categories=True,
            entity_categories=(
                FULL_SCHEMA_ENTITY_TYPES if schema_policy == "r6_full" else ENTITY_CATEGORIES
            ),
            relation_categories=(
                FULL_SCHEMA_RELATION_TYPES if schema_policy == "r6_full" else RELATION_CATEGORIES
            ),
        )
    if graph is None:
        return _uniform_non_evaluable_graph_score(
            resolved_id,
            outcome,
            MetricStatus.NOT_EVALUABLE_DUE_TO_INFERENCE_FAILURE,
            entity_categories=(
                FULL_SCHEMA_ENTITY_TYPES if schema_policy == "r6_full" else ENTITY_CATEGORIES
            ),
            relation_categories=(
                FULL_SCHEMA_RELATION_TYPES if schema_policy == "r6_full" else RELATION_CATEGORIES
            ),
        )
    gold_entities = _graph_entities(gold)
    gold_relations = _graph_relations(gold)
    is_partial = isinstance(gold, GoldRecord) and (
        gold.annotation_status == "partial"
        or any(e.annotation_status == "partial" for e in gold.entities)
    )
    entity_alignment, type_alignment, entity_metrics = score_entity_metrics(
        gold_entities,
        graph.entities,
        is_partial_scope=is_partial,
    )
    concept_alignment = align_entities(
        gold_entities,
        graph.entities,
        type_sensitive=True,
        concept_tier_enabled=False,
    )
    relation_alignment, relation_metrics = score_relation_metrics(
        gold_relations,
        graph.relations,
        entity_alignment,
    )
    context_metrics: dict[str, MetricScore] = {}
    if isinstance(gold, GoldRecord):
        gold_relations_typed = list(gold.relations)
        context_metrics["negation_exact_accuracy_v1"] = _score_relation_context(
            "negation_exact_accuracy_v1",
            "negated",
            gold_relations_typed,
            graph.relations,
            relation_alignment,
        )
        context_metrics["temporality_exact_accuracy_v1"] = _score_relation_context(
            "temporality_exact_accuracy_v1",
            "temporal",
            gold_relations_typed,
            graph.relations,
            relation_alignment,
        )
        context_metrics["certainty_exact_accuracy_v1"] = _not_evaluable_context_metric(
            "certainty_exact_accuracy_v1",
            "GraphIR has no typed certainty field",
        )
        context_metrics["experiencer_exact_accuracy_v1"] = _not_evaluable_context_metric(
            "experiencer_exact_accuracy_v1",
            "GraphIR has no typed experiencer field",
        )
        context_metrics["context_complete_f1_v1"] = _not_evaluable_context_metric(
            "context_complete_f1_v1",
            "GraphIR does not expose all Gold context dimensions",
        )
        grounding_metrics = _score_grounding(gold, graph, entity_alignment, relation_alignment)
    else:
        context_metrics = {
            name: _score_counts(
                name,
                MetricCounts(tp=0, fp=0, fn=0),
                gold_support=0,
                prediction_support=0,
                status=MetricStatus.NOT_EVALUABLE,
            )
            for name in (
                "negation_exact_accuracy_v1",
                "temporality_exact_accuracy_v1",
                "certainty_exact_accuracy_v1",
                "experiencer_exact_accuracy_v1",
                "context_complete_f1_v1",
            )
        }
        grounding_metrics = {
            name: _score_counts(
                name,
                MetricCounts(tp=0, fp=0, fn=0),
                gold_support=0,
                prediction_support=0,
                status=MetricStatus.NOT_EVALUABLE,
            )
            for name in ("evidence_span_exact_f1_v1", "evidence_attribution_accuracy_v1")
        }
    entity_categories = (
        FULL_SCHEMA_ENTITY_TYPES if schema_policy == "r6_full" else ENTITY_CATEGORIES
    )
    relation_categories = (
        FULL_SCHEMA_RELATION_TYPES if schema_policy == "r6_full" else RELATION_CATEGORIES
    )
    entity_category_metrics = _category_entity_metrics(
        gold,
        graph,
        entity_alignment,
        categories=entity_categories,
    )
    relation_category_metrics = _category_relation_metrics(
        gold,
        graph,
        relation_alignment,
        categories=relation_categories,
    )
    structural = (
        entity_metrics["entity_full_f1_v1"].f1 == 1.0
        and relation_metrics["relation_full_f1_v1"].f1 == 1.0
    )
    # Graph exactness cannot claim success when required context is unevaluable
    has_unevaluable_context = any(
        score.status is MetricStatus.NOT_EVALUABLE
        for score in context_metrics.values()
        if score.metric in ("negation_exact_accuracy_v1", "temporality_exact_accuracy_v1")
        and gold_relations
    )
    if has_unevaluable_context:
        graph_exact = False
        graph_exact_metric = _score_counts(
            "graph_exact_match_v1",
            MetricCounts(tp=0, fp=0, fn=0),
            gold_support=0,
            prediction_support=0,
            status=MetricStatus.NOT_EVALUABLE,
        )
    else:
        context_applicable = [
            score for score in context_metrics.values() if score.status is MetricStatus.APPLICABLE
        ]
        graph_exact = structural and all(
            (score.f1 == 1.0 if score.f1 is not None else score.accuracy == 1.0)
            for score in context_applicable
        )
        graph_exact_metric = _score_counts(
            "graph_exact_match_v1",
            MetricCounts(
                tp=1 if graph_exact else 0,
                fp=0 if graph_exact else 1,
                fn=0 if graph_exact else 1,
            ),
            gold_support=1,
            prediction_support=1,
            empty_is_perfect=False,
        )
    historical_metrics = _historical_exact_metrics(gold, graph)
    return GraphPairScore(
        sample_id=resolved_id,
        outcome=outcome,
        entity_alignment=entity_alignment,
        concept_alignment=concept_alignment,
        type_alignment=type_alignment,
        relation_alignment=relation_alignment,
        entity_metrics=entity_metrics,
        relation_metrics=relation_metrics,
        context_metrics=context_metrics,
        grounding_metrics=grounding_metrics,
        entity_category_metrics=entity_category_metrics,
        relation_category_metrics=relation_category_metrics,
        graph_metrics={"graph_exact_match_v1": graph_exact_metric},
        historical_metrics=historical_metrics,
        graph_exact_match=graph_exact,
    )


def score_graph_pair(
    gold: GoldRecord | GraphIR,
    prediction: StudentPrediction | GraphIR | None,
    *,
    sample_id: str | None = None,
) -> GraphPairScore:
    """Score with the frozen R5 schema and semantics (the compatibility default)."""

    return _score_graph_pair_impl(gold, prediction, sample_id=sample_id, schema_policy="r5")


def score_graph_pair_r6(
    gold: GoldRecord | GraphIR,
    prediction: StudentPrediction | GraphIR | None,
    *,
    sample_id: str | None = None,
) -> GraphPairScore:
    """Score a pair under the explicit R6 full R3 ontology schema API."""

    return _score_graph_pair_impl(
        gold,
        prediction,
        sample_id=sample_id,
        schema_policy="r6_full",
    )


def _macro_score(
    metric: str,
    values: Sequence[float],
    *,
    denominator: int,
    successful_count: int,
    failed_count: int,
    coverage: float | None = None,
    empty_status: MetricStatus = MetricStatus.NOT_APPLICABLE,
) -> MetricScore:
    """Compute macro score without copying macro F1 to precision/recall fields."""
    if not values or denominator == 0:
        return MetricScore(
            metric=metric,
            status=empty_status,
            counts=MetricCounts(tp=0, fp=0, fn=0),
            gold_support=0,
            prediction_support=0,
            denominator=denominator,
            successful_count=successful_count,
            failed_count=failed_count,
            coverage=coverage
            if coverage is not None
            else (successful_count / denominator if denominator else None),
            details={},
        )
    value = sum(values) / len(values)
    return MetricScore(
        metric=metric,
        status=MetricStatus.APPLICABLE,
        precision=None,
        recall=None,
        f1=value,
        counts=MetricCounts(tp=0, fp=0, fn=0),
        gold_support=0,
        prediction_support=0,
        denominator=denominator,
        successful_count=successful_count,
        failed_count=failed_count,
        coverage=coverage
        if coverage is not None
        else (successful_count / denominator if denominator else None),
        details={"applicable_row_count": len(values)},
    )


def wilson_interval(
    successes: int, total: int, *, confidence: float = 0.95
) -> tuple[float, float] | None:
    """Two-sided Wilson interval for a binary rate."""

    if successes < 0 or total < 0 or successes > total:
        raise ValueError("Wilson successes/total are inconsistent")
    if total == 0:
        return None
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    z = 1.959963984540054 if confidence == 0.95 else _normal_quantile((1 + confidence) / 2)
    phat = successes / total
    denominator = 1 + z**2 / total
    centre = (phat + z**2 / (2 * total)) / denominator
    margin = z * math.sqrt(phat * (1 - phat) / total + z**2 / (4 * total**2)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _normal_quantile(probability: float) -> float:
    if probability <= 0 or probability >= 1:
        raise ValueError("probability must be strictly between zero and one")
    low, high = -9.0, 9.0
    for _ in range(80):
        middle = (low + high) / 2
        cdf = 0.5 * (1 + math.erf(middle / math.sqrt(2)))
        if cdf < probability:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def _metric_value(row: Any, metric: str) -> bool:
    score: MetricScore | None = None
    if isinstance(row, SampleEvaluation):
        if row.score is None:
            raise ScoringError(
                f"sample {row.sample_id} has no score; metric {metric!r} is unavailable"
            )
        for container in (
            row.score.historical_metrics,
            row.score.graph_metrics,
            row.score.entity_metrics,
            row.score.relation_metrics,
            row.score.context_metrics,
            row.score.grounding_metrics,
        ):
            if metric in container:
                score = container[metric]
                break
    elif isinstance(row, GraphPairScore):
        for container in (
            row.historical_metrics,
            row.graph_metrics,
            row.entity_metrics,
            row.relation_metrics,
            row.context_metrics,
            row.grounding_metrics,
        ):
            if metric in container:
                score = container[metric]
                break
    elif hasattr(row, metric):
        val = getattr(row, metric)
        if isinstance(val, MetricScore):
            score = val
        elif isinstance(val, bool):
            return val
        elif isinstance(val, (int, float)):
            if val in (0, 0.0):
                return False
            if val in (1, 1.0):
                return True
            raise ScoringError(
                f"metric {metric!r} has continuous value {val!r}, not a binary indicator"
            )
        else:
            raise ScoringError(f"metric {metric!r} is not a valid binary indicator: {val!r}")

    if score is not None:
        if score.status is not MetricStatus.APPLICABLE:
            raise ScoringError(
                f"metric {metric!r} is not evaluable (status={score.status.value}) "
                f"for row {_row_id(row)}"
            )
        val = None
        if score.accuracy is not None:
            val = score.accuracy
        elif score.f1 is not None:
            val = score.f1
        elif score.value is not None:
            val = score.value
        elif score.counts is not None and score.gold_support == 1:
            val = score.counts.tp

        if val is None:
            raise ScoringError(f"metric {metric!r} has no computable value for row {_row_id(row)}")
        if isinstance(val, bool):
            return val
        if val in (0, 0.0):
            return False
        if val in (1, 1.0):
            return True
        raise ScoringError(
            f"metric {metric!r} has continuous value {val!r}, not a binary indicator"
        )

    raise ScoringError(f"unknown or unresolvable metric {metric!r} for row {_row_id(row)}")


def cluster_bootstrap_delta_ci95(
    left: Sequence[Any],
    right: Sequence[Any],
    *,
    parent_ids: Mapping[str, str],
    metric: str = "semantic_exact_match",
    sample_ids: Sequence[str] | None = None,
    resamples: int = 10_000,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Bootstrap a paired delta by resampling complete parent clusters."""

    if resamples <= 0:
        raise ValueError("resamples must be positive")
    left_ids = [_row_id(row) for row in left]
    right_ids = [_row_id(row) for row in right]
    if len(left_ids) != len(set(left_ids)):
        raise ScoringError("duplicate sample ID in left rows")
    if len(right_ids) != len(set(right_ids)):
        raise ScoringError("duplicate sample ID in right rows")
    left_by_id = {left_ids[i]: left[i] for i in range(len(left))}
    right_by_id = {right_ids[i]: right[i] for i in range(len(right))}
    if set(left_by_id) != set(right_by_id):
        raise ScoringError("cluster bootstrap requires identical sample IDs")
    ids = list(sample_ids) if sample_ids is not None else sorted(left_by_id)
    if set(ids) != set(left_by_id):
        raise ScoringError("sample_ids do not match paired rows")
    if set(parent_ids) - set(ids):
        raise ScoringError("parent_ids contains unknown sample IDs")
    if any(sample_id not in parent_ids for sample_id in ids):
        raise ScoringError("every paired sample requires a parent ID")
    clusters: dict[str, list[str]] = defaultdict(list)
    for sample_id in ids:
        pid = parent_ids[sample_id]
        if not pid or not isinstance(pid, str) or pid.lower() in {"unknown", "unavailable"}:
            raise ScoringError(f"sample {sample_id} has invalid parent ID {pid!r}")
        clusters[pid].append(sample_id)
    if len(clusters) < 2:
        return None
    cluster_keys = sorted(clusters)
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(resamples):
        chosen = [cluster_keys[rng.randrange(len(cluster_keys))] for _ in cluster_keys]
        chosen_ids = [sample_id for key in chosen for sample_id in clusters[key]]
        if not chosen_ids:
            continue
        left_rate = sum(
            _metric_value(left_by_id[sample_id], metric) for sample_id in chosen_ids
        ) / len(chosen_ids)
        right_rate = sum(
            _metric_value(right_by_id[sample_id], metric) for sample_id in chosen_ids
        ) / len(chosen_ids)
        deltas.append(right_rate - left_rate)
    if not deltas:
        return None
    deltas.sort()
    lower = deltas[int(0.025 * (len(deltas) - 1))]
    upper = deltas[int(0.975 * (len(deltas) - 1))]
    return lower, upper


def _row_id(row: Any) -> str:
    identifier = getattr(row, "sample_id", None) or getattr(row, "id", None)
    if not isinstance(identifier, str) or not identifier:
        raise ScoringError("paired row requires a non-empty sample ID")
    return identifier


def paired_inference(
    left: Sequence[Any],
    right: Sequence[Any],
    *,
    left_model: str,
    right_model: str,
    metric: str = "semantic_exact_match",
    parent_ids: Mapping[str, str] | None = None,
    resamples: int = 10_000,
    seed: int = 42,
) -> PairedInferenceResult:
    """Use exact McNemar only after an explicit parent-independence check."""

    left_ids = [_row_id(row) for row in left]
    right_ids = [_row_id(row) for row in right]
    if len(left_ids) != len(set(left_ids)):
        raise ScoringError("duplicate sample ID in left rows")
    if len(right_ids) != len(set(right_ids)):
        raise ScoringError("duplicate sample ID in right rows")
    left_by_id = {left_ids[i]: left[i] for i in range(len(left))}
    right_by_id = {right_ids[i]: right[i] for i in range(len(right))}
    if set(left_by_id) != set(right_by_id) or not left_by_id:
        raise ScoringError("paired inference requires identical non-empty sample IDs")
    ids = sorted(left_by_id)
    if parent_ids is not None and set(parent_ids) - set(ids):
        raise ScoringError("parent_ids contains unknown sample IDs")

    parent_complete = False
    cluster_count = 0
    if parent_ids is not None and all(sample_id in parent_ids for sample_id in ids):
        p_values = [parent_ids[sample_id] for sample_id in ids]
        if all(
            isinstance(p, str) and p.strip() and p.lower() not in {"unknown", "unavailable"}
            for p in p_values
        ):
            parent_complete = True
            cluster_count = len(set(p_values))

    left_values = [_metric_value(left_by_id[sample_id], metric) for sample_id in ids]
    right_values = [_metric_value(right_by_id[sample_id], metric) for sample_id in ids]
    left_only = sum(
        left_value and not right_value for left_value, right_value in zip(left_values, right_values)
    )
    right_only = sum(
        right_value and not left_value for left_value, right_value in zip(left_values, right_values)
    )
    delta = sum(right_values) / len(ids) - sum(left_values) / len(ids)
    independent = parent_complete and cluster_count == len(ids)
    ceiling = left_only + right_only == 0

    if not parent_complete:
        return PairedInferenceResult(
            method="descriptive_unknown",
            left_model=left_model,
            right_model=right_model,
            metric=metric,
            delta_right_minus_left=delta,
            cluster_count=cluster_count,
            discordant_left_only=left_only,
            discordant_right_only=right_only,
            ceiling_effect=ceiling,
            interpretation="Parent identity is incomplete; inferential uncertainty is UNKNOWN.",
        )

    if independent:
        from medtext2kg.evaluation.paired_statistics import exact_mcnemar_p_value

        p_value = exact_mcnemar_p_value(b=left_only, c=right_only)
        return PairedInferenceResult(
            method="exact_mcnemar",
            left_model=left_model,
            right_model=right_model,
            metric=metric,
            delta_right_minus_left=delta,
            interval95=None,
            exact_two_sided_p_value=p_value,
            cluster_count=cluster_count,
            discordant_left_only=left_only,
            discordant_right_only=right_only,
            ceiling_effect=ceiling,
            interpretation=(
                "No discordant pairs; ceiling/equivalence observation."
                if ceiling
                else "Exact McNemar applies because parent IDs establish independent paired units."
            ),
        )

    interval = cluster_bootstrap_delta_ci95(
        left,
        right,
        parent_ids=parent_ids,
        metric=metric,
        resamples=resamples,
        seed=seed,
    )
    return PairedInferenceResult(
        method="cluster_bootstrap" if interval is not None else "descriptive_unknown",
        left_model=left_model,
        right_model=right_model,
        metric=metric,
        delta_right_minus_left=delta,
        interval95=interval,
        cluster_count=cluster_count,
        discordant_left_only=left_only,
        discordant_right_only=right_only,
        ceiling_effect=ceiling,
        interpretation=(
            "Parent-cluster bootstrap used; per-record McNemar is not valid."
            if interval is not None
            else "Insufficient parent clusters; report descriptive delta only."
        ),
    )


def score_dataset(
    gold_dataset: GoldDataset,
    predictions: Iterable[StudentPrediction | GraphIR | None]
    | Mapping[str, StudentPrediction | GraphIR | None],
    *,
    allow_sealed: bool = False,
    development_only: bool = False,
    _validated_population: GoldDataset | None = None,
) -> EvaluationReport:
    """Score an offline Gold dataset with explicit missing-prediction rows.

    Enforces metadata authorization, contract validity, sealed protection, and
    accurate aggregation across operational and extraction metrics.
    """
    del allow_sealed, development_only  # Sealed is unconditionally disabled in R5-05-04

    # Unconditional sealed protection: bare --allow-sealed must not bypass
    if gold_dataset.eligibility == "SEALED_RESTRICTED":
        raise ScoringError(
            "Sealed dataset cannot be evaluated in offline scoring harness; "
            "execution rejected unconditionally."
        )

    if (
        gold_dataset.contract_id != GOLD_CONTRACT_ID
        or gold_dataset.contract_version != GOLD_CONTRACT_VERSION
    ):
        raise ScoringError(
            f"Unsupported Gold contract: {gold_dataset.contract_id} "
            f"v{gold_dataset.contract_version}"
        )

    if gold_dataset.eligibility not in _ALLOWED_EVALUATION_ELIGIBILITIES:
        raise ScoringError(
            f"Dataset eligibility {gold_dataset.eligibility} is not "
            "authorized for independent validation"
        )

    # Validate Gold dataset against R5-05-03 Gold contract
    if _validated_population is not None:
        if (
            _validated_population.dataset_id != gold_dataset.dataset_id
            or _validated_population.dataset_version != gold_dataset.dataset_version
            or _validated_population.eligibility != gold_dataset.eligibility
        ):
            raise ScoringError("Subset dataset identity does not match validated population")
        pop_ids = {r.sample_id for r in _validated_population.records}
        sub_ids = {r.sample_id for r in gold_dataset.records}
        if not sub_ids.issubset(pop_ids):
            raise ScoringError("Subset records must belong to the validated original population")
        validation_result = validate_gold_dataset(_validated_population)
    else:
        validation_result = validate_gold_dataset(gold_dataset)

    if not validation_result.is_valid:
        error_msgs = "; ".join(f"{err.code}: {err.message}" for err in validation_result.errors)
        raise ScoringError(f"Gold dataset contract validation failed: {error_msgs}")

    records = list(gold_dataset.records)
    if not records:
        raise ScoringError("Gold dataset must contain at least one record")
    if isinstance(predictions, Mapping):
        prediction_rows = []
        for sample_id, prediction in predictions.items():
            if prediction is None:
                continue
            if isinstance(prediction, StudentPrediction) and prediction.sample_id != sample_id:
                raise ScoringError(f"prediction map key does not match {sample_id!r}")
            if isinstance(prediction, GraphIR) and prediction.document_id != sample_id:
                raise ScoringError(f"prediction map key does not match {sample_id!r}")
            prediction_rows.append(prediction)
    else:
        prediction_rows = list(predictions)
    prediction_by_id: dict[str, StudentPrediction | GraphIR] = {}
    for prediction in prediction_rows:
        if prediction is None:
            raise ScoringError("None predictions require a mapping key or an omitted row")
        sample_id = (
            prediction.sample_id
            if isinstance(prediction, StudentPrediction)
            else prediction.document_id
        )
        if not sample_id:
            raise ScoringError("prediction requires a sample ID")
        if sample_id in prediction_by_id:
            raise ScoringError(f"duplicate prediction sample ID: {sample_id!r}")
        prediction_by_id[sample_id] = prediction
    expected_ids = {record.sample_id for record in records}
    if len(expected_ids) != len(records):
        raise ScoringError("Gold dataset contains duplicate sample IDs")
    unknown_ids = set(prediction_by_id) - expected_ids
    if unknown_ids:
        raise ScoringError(f"prediction IDs are not present in Gold: {sorted(unknown_ids)!r}")

    samples: list[SampleEvaluation] = []
    status_counts: Counter[str] = Counter()
    micro: dict[str, MetricCounts] = defaultdict(lambda: MetricCounts(tp=0, fp=0, fn=0))
    strict_entity: list[float | None] = []
    conditional_entity: list[float | None] = []
    strict_relation: list[float | None] = []
    conditional_relation: list[float | None] = []
    successful = parsed = ontology_valid = failed = 0
    successful_applicable = failed_applicable = 0
    applicable_count = 0
    metric_statuses: dict[str, MetricStatus] = {}
    category_counts: dict[str, MetricCounts] = {}
    category_statuses: dict[str, MetricStatus] = {}
    domain_range_total = domain_range_valid = 0
    type_decision_total = unknown_type_count = 0

    for record in records:
        prediction = prediction_by_id.get(record.sample_id)
        outcome, graph, generation_success, parse_success, ontology_ok = _coerce_prediction(
            prediction,
            sample_id=record.sample_id,
        )
        is_inference_failed = not (generation_success and parse_success)
        if is_inference_failed:
            failed += 1
        if parse_success:
            parsed += 1
        if ontology_ok:
            ontology_valid += 1
        if generation_success and parse_success:
            successful += 1

        if isinstance(prediction, StudentPrediction) and graph is not None:
            validation_errors = prediction.validation.errors if prediction.validation else []
            invalid_relation_indices = {
                error.relation_index
                for error in validation_errors
                if error.code in {"INVALID_RELATION_DOMAIN", "INVALID_RELATION_RANGE"}
                and error.relation_index is not None
            }
            domain_range_total += len(graph.relations)
            domain_range_valid += len(graph.relations) - len(invalid_relation_indices)
            unknown_type_count += sum(
                error.code in {"ENTITY_TYPE_NOT_ALLOWED", "RELATION_TYPE_NOT_ALLOWED"}
                for error in validation_errors
            )
            type_decision_total += len(graph.entities) + len(graph.relations)

        status_counts[outcome.value] += 1
        parent_id = record.lineage_parent_id
        gold_available = _is_gold_record_available(record)

        if graph is None:
            pair_score = (
                _failed_graph_score(record.sample_id, outcome)
                if gold_available
                else _unavailable_gold_graph_score(record.sample_id, outcome)
            )
            if gold_available:
                applicable_count += 1
                failed_applicable += 1
                strict_entity.append(0.0)
                strict_relation.append(0.0)
                confirmed_entities = [
                    e
                    for e in record.entities
                    if e.annotation_status not in UNAVAILABLE_GOLD_STATUSES
                ]
                confirmed_relations = [
                    r
                    for r in record.relations
                    if r.annotation_status not in UNAVAILABLE_GOLD_STATUSES
                ]
                for m_name in (
                    "entity_full_f1_v1",
                    "entity_span_exact_f1_v1",
                    "entity_mention_normalized_f1_v1",
                ):
                    micro[m_name] = _add_counts(
                        micro[m_name],
                        MetricCounts(tp=0, fp=0, fn=len(confirmed_entities)),
                    )
                    metric_statuses[m_name] = MetricStatus.APPLICABLE
                for m_name in (
                    "relation_full_f1_v1",
                    "relation_type_f1_v1",
                    "relation_endpoint_f1_v1",
                ):
                    micro[m_name] = _add_counts(
                        micro[m_name],
                        MetricCounts(tp=0, fp=0, fn=len(confirmed_relations)),
                    )
                    metric_statuses[m_name] = MetricStatus.APPLICABLE

                # Reuse status-aware concept eligibility consistently across success/failure
                gold_concepts = sum(1 for e in record.entities if _entity_concept(e) is not None)
                if gold_concepts:
                    concept_fn_counts = MetricCounts(tp=0, fp=0, fn=gold_concepts)
                    for m_name in (
                        "entity_concept_id_f1_v1",
                        "concept_id_exact_accuracy_v1",
                        "concept_mapping_recall_v1",
                    ):
                        micro[m_name] = _add_counts(micro[m_name], concept_fn_counts)
                        metric_statuses[m_name] = MetricStatus.APPLICABLE
                else:
                    for m_name in (
                        "entity_concept_id_f1_v1",
                        "concept_id_exact_accuracy_v1",
                        "concept_mapping_recall_v1",
                        "concept_mapping_precision_v1",
                    ):
                        metric_statuses[m_name] = _merge_metric_status(
                            metric_statuses.get(m_name), MetricStatus.NOT_EVALUABLE
                        )

                gold_neg = sum(
                    1
                    for r in confirmed_relations
                    if r.context and r.context.negation in {"negated", "affirmed"}
                )
                if gold_neg:
                    micro["negation_exact_accuracy_v1"] = _add_counts(
                        micro["negation_exact_accuracy_v1"],
                        MetricCounts(tp=0, fp=0, fn=gold_neg),
                    )
                    metric_statuses["negation_exact_accuracy_v1"] = MetricStatus.APPLICABLE
                else:
                    metric_statuses["negation_exact_accuracy_v1"] = _merge_metric_status(
                        metric_statuses.get("negation_exact_accuracy_v1"),
                        MetricStatus.NOT_APPLICABLE,
                    )

                gold_temp = sum(
                    1
                    for r in confirmed_relations
                    if r.context
                    and r.context.temporality
                    and r.context.temporality.lower()
                    not in {"unknown", "unavailable", "not_applicable"}
                )
                if gold_temp:
                    micro["temporality_exact_accuracy_v1"] = _add_counts(
                        micro["temporality_exact_accuracy_v1"],
                        MetricCounts(tp=0, fp=0, fn=gold_temp),
                    )
                    metric_statuses["temporality_exact_accuracy_v1"] = MetricStatus.APPLICABLE
                else:
                    metric_statuses["temporality_exact_accuracy_v1"] = _merge_metric_status(
                        metric_statuses.get("temporality_exact_accuracy_v1"),
                        MetricStatus.NOT_APPLICABLE,
                    )

                verified_ev = [
                    ev
                    for ev in record.evidence
                    if ev.annotation_status not in UNAVAILABLE_GOLD_STATUSES
                    and ev.provenance is not None
                    and ev.provenance.review_status in {"approved", "adjudicated"}
                    and ev.provenance.adjudication_decision in {"accept", "modify"}
                ]
                if verified_ev:
                    ev_counts = MetricCounts(tp=0, fp=0, fn=len(verified_ev))
                    for m_name in (
                        "evidence_span_exact_f1_v1",
                        "evidence_attribution_accuracy_v1",
                    ):
                        micro[m_name] = _add_counts(micro[m_name], ev_counts)
                        metric_statuses[m_name] = MetricStatus.APPLICABLE
                else:
                    for m_name in (
                        "evidence_span_exact_f1_v1",
                        "evidence_attribution_accuracy_v1",
                    ):
                        metric_statuses[m_name] = _merge_metric_status(
                            metric_statuses.get(m_name), MetricStatus.NOT_EVALUABLE
                        )

                for m_name in (
                    "entity_exact_match",
                    "relation_exact_match",
                    "semantic_exact_match",
                    "graph_exact_match_v1",
                ):
                    micro[m_name] = _add_counts(micro[m_name], MetricCounts(tp=0, fp=1, fn=1))
                    metric_statuses[m_name] = MetricStatus.APPLICABLE

                for category in ENTITY_CATEGORIES:
                    key = f"entity:{category}"
                    all_cat = [e for e in record.entities if _entity_type(e) == category]
                    has_unavail = any(
                        e.annotation_status in UNAVAILABLE_GOLD_STATUSES for e in all_cat
                    )
                    if has_unavail or (record.annotation_status == "partial" and not all_cat):
                        category_statuses[key] = _merge_metric_status(
                            category_statuses.get(key), MetricStatus.NOT_EVALUABLE
                        )
                        category_counts.setdefault(key, MetricCounts(tp=0, fp=0, fn=0))
                    elif all_cat:
                        category_statuses[key] = MetricStatus.APPLICABLE
                        category_counts[key] = _add_counts(
                            category_counts.get(key, MetricCounts(tp=0, fp=0, fn=0)),
                            MetricCounts(tp=0, fp=0, fn=len(all_cat)),
                        )
                    else:
                        category_counts.setdefault(key, MetricCounts(tp=0, fp=0, fn=0))
                for category in RELATION_CATEGORIES:
                    key = f"relation:{category}"
                    all_cat = [r for r in record.relations if _relation_label(r) == category]
                    has_unavail = any(
                        r.annotation_status in UNAVAILABLE_GOLD_STATUSES for r in all_cat
                    )
                    if has_unavail or (record.annotation_status == "partial" and not all_cat):
                        category_statuses[key] = _merge_metric_status(
                            category_statuses.get(key), MetricStatus.NOT_EVALUABLE
                        )
                        category_counts.setdefault(key, MetricCounts(tp=0, fp=0, fn=0))
                    elif all_cat:
                        category_statuses[key] = MetricStatus.APPLICABLE
                        category_counts[key] = _add_counts(
                            category_counts.get(key, MetricCounts(tp=0, fp=0, fn=0)),
                            MetricCounts(tp=0, fp=0, fn=len(all_cat)),
                        )
                    else:
                        category_counts.setdefault(key, MetricCounts(tp=0, fp=0, fn=0))
            else:
                strict_entity.append(None)
                strict_relation.append(None)

            samples.append(
                SampleEvaluation(
                    sample_id=record.sample_id,
                    parent_id=parent_id,
                    outcome=outcome,
                    generation_success=generation_success,
                    parse_success=parse_success,
                    ontology_valid=ontology_ok,
                    score=pair_score,
                    strict_entity_f1=0.0 if gold_available else None,
                    conditional_entity_f1=None,
                    strict_relation_f1=0.0 if gold_available else None,
                    conditional_relation_f1=None,
                )
            )
            continue

        pair_score = score_graph_pair(record, prediction, sample_id=record.sample_id)
        entity_metric = pair_score.entity_metrics["entity_full_f1_v1"]
        relation_metric = pair_score.relation_metrics["relation_full_f1_v1"]
        if not gold_available:
            strict_entity.append(None)
            strict_relation.append(None)
        else:
            applicable_count += 1
            if parse_success:
                successful_applicable += 1
            strict_entity.append(entity_metric.f1 or 0.0)
            strict_relation.append(relation_metric.f1 or 0.0)

            for container in (
                pair_score.entity_metrics,
                pair_score.relation_metrics,
                pair_score.context_metrics,
                pair_score.grounding_metrics,
                pair_score.graph_metrics,
                pair_score.historical_metrics,
            ):
                for m_name, m_score in container.items():
                    if m_score.status is MetricStatus.APPLICABLE:
                        micro[m_name] = _add_counts(micro[m_name], m_score.counts)
                        metric_statuses[m_name] = MetricStatus.APPLICABLE
                    else:
                        metric_statuses[m_name] = _merge_metric_status(
                            metric_statuses.get(m_name), m_score.status
                        )

            if parse_success:
                conditional_entity.append(entity_metric.f1 or 0.0)
                conditional_relation.append(relation_metric.f1 or 0.0)

            for category, metric_score in pair_score.entity_category_metrics.items():
                key = f"entity:{category}"
                category_statuses[key] = _merge_metric_status(
                    category_statuses.get(key), metric_score.status
                )
                category_counts[key] = _add_counts(
                    category_counts.get(key, MetricCounts(tp=0, fp=0, fn=0)),
                    metric_score.counts,
                )
            for category, metric_score in pair_score.relation_category_metrics.items():
                key = f"relation:{category}"
                category_statuses[key] = _merge_metric_status(
                    category_statuses.get(key), metric_score.status
                )
                category_counts[key] = _add_counts(
                    category_counts.get(key, MetricCounts(tp=0, fp=0, fn=0)),
                    metric_score.counts,
                )

        samples.append(
            SampleEvaluation(
                sample_id=record.sample_id,
                parent_id=parent_id,
                outcome=outcome,
                generation_success=generation_success,
                parse_success=parse_success,
                ontology_valid=ontology_ok,
                score=pair_score,
                strict_entity_f1=entity_metric.f1 if gold_available else None,
                conditional_entity_f1=entity_metric.f1
                if parse_success and gold_available
                else None,
                strict_relation_f1=relation_metric.f1 if gold_available else None,
                conditional_relation_f1=relation_metric.f1
                if parse_success and gold_available
                else None,
            )
        )

    total = len(records)
    micro_metrics: dict[str, MetricScore] = {}
    if applicable_count == 0:
        for m_name in (
            "entity_span_exact_f1_v1",
            "entity_mention_normalized_f1_v1",
            "entity_full_f1_v1",
            "entity_concept_id_f1_v1",
            "concept_id_exact_accuracy_v1",
            "concept_mapping_precision_v1",
            "concept_mapping_recall_v1",
            "entity_type_accuracy_v1",
            "entity_duplicate_rate_v1",
            "relation_full_f1_v1",
            "relation_type_f1_v1",
            "relation_endpoint_f1_v1",
            "relation_duplicate_rate_v1",
            "relation_direction_error_rate_v1",
            "negation_exact_accuracy_v1",
            "temporality_exact_accuracy_v1",
            "certainty_exact_accuracy_v1",
            "experiencer_exact_accuracy_v1",
            "context_complete_f1_v1",
            "evidence_span_exact_f1_v1",
            "evidence_attribution_accuracy_v1",
            "graph_exact_match_v1",
            "entity_exact_match",
            "relation_exact_match",
            "semantic_exact_match",
        ):
            micro_metrics[m_name] = _score_counts(
                m_name,
                MetricCounts(tp=0, fp=0, fn=0),
                gold_support=0,
                prediction_support=0,
                status=MetricStatus.NOT_EVALUABLE,
            )
        for category in ENTITY_CATEGORIES:
            key = f"entity:{category}"
            category_statuses[key] = MetricStatus.NOT_EVALUABLE
            category_counts.setdefault(key, MetricCounts(tp=0, fp=0, fn=0))
        for category in RELATION_CATEGORIES:
            key = f"relation:{category}"
            category_statuses[key] = MetricStatus.NOT_EVALUABLE
            category_counts.setdefault(key, MetricCounts(tp=0, fp=0, fn=0))
    else:
        for metric_name in sorted(set(micro) | set(metric_statuses)):
            counts = micro[metric_name]
            status = metric_statuses.get(metric_name, MetricStatus.APPLICABLE)
            if metric_name in (
                "entity_exact_match",
                "relation_exact_match",
                "semantic_exact_match",
            ):
                denom = counts.gold_support
                acc = counts.tp / denom if denom > 0 else None
                micro_metrics[metric_name] = MetricScore(
                    metric=metric_name,
                    status=status if denom > 0 else MetricStatus.NOT_EVALUABLE,
                    accuracy=acc,
                    counts=counts,
                    gold_support=denom,
                    prediction_support=counts.prediction_support,
                    denominator=denom,
                )
            elif metric_name in (
                "concept_id_exact_accuracy_v1",
                "entity_type_accuracy_v1",
                "negation_exact_accuracy_v1",
                "temporality_exact_accuracy_v1",
                "evidence_attribution_accuracy_v1",
            ):
                denom = counts.gold_support
                acc = counts.tp / denom if denom > 0 else None
                empty_status = (
                    status
                    if status in {MetricStatus.NOT_EVALUABLE, MetricStatus.NOT_APPLICABLE}
                    else MetricStatus.NOT_APPLICABLE
                )
                micro_metrics[metric_name] = MetricScore(
                    metric=metric_name,
                    status=status if denom > 0 else empty_status,
                    accuracy=acc,
                    counts=counts,
                    gold_support=denom,
                    prediction_support=counts.prediction_support,
                    denominator=denom,
                )
            elif metric_name == "concept_mapping_precision_v1":
                denom = counts.prediction_support
                prec = counts.tp / denom if denom > 0 else None
                empty_status = (
                    status
                    if status in {MetricStatus.NOT_EVALUABLE, MetricStatus.NOT_APPLICABLE}
                    else MetricStatus.NOT_APPLICABLE
                )
                score = _score_counts(
                    metric_name,
                    counts,
                    gold_support=counts.gold_support,
                    prediction_support=denom,
                    empty_is_perfect=False,
                    status=status if denom > 0 else empty_status,
                    denominator=denom,
                )
                micro_metrics[metric_name] = score.model_copy(update={"precision": prec})
            elif metric_name == "concept_mapping_recall_v1":
                denom = counts.gold_support
                rec = counts.tp / denom if denom > 0 else None
                empty_status = (
                    status
                    if status in {MetricStatus.NOT_EVALUABLE, MetricStatus.NOT_APPLICABLE}
                    else MetricStatus.NOT_APPLICABLE
                )
                score = _score_counts(
                    metric_name,
                    counts,
                    gold_support=denom,
                    prediction_support=counts.prediction_support,
                    empty_is_perfect=False,
                    status=status if denom > 0 else empty_status,
                    denominator=denom,
                )
                micro_metrics[metric_name] = score.model_copy(update={"recall": rec})
            else:
                micro_metrics[metric_name] = _score_counts(
                    metric_name,
                    counts,
                    gold_support=counts.gold_support,
                    prediction_support=counts.prediction_support,
                    empty_is_perfect=True,
                    status=status,
                )

    strict_entity_values = [value for value in strict_entity if value is not None]
    strict_relation_values = [value for value in strict_relation if value is not None]
    conditional_values = [value for value in conditional_entity if value is not None]
    cond_relation_values = [value for value in conditional_relation if value is not None]
    macro_empty_status = (
        MetricStatus.NOT_EVALUABLE if applicable_count == 0 else MetricStatus.NOT_APPLICABLE
    )
    strict_macro = _macro_score(
        "macro_f1_strict_v1",
        strict_entity_values,
        denominator=applicable_count,
        successful_count=successful_applicable,
        failed_count=failed_applicable,
        coverage=successful_applicable / applicable_count if applicable_count else None,
        empty_status=macro_empty_status,
    )
    conditional_macro = _macro_score(
        "macro_f1_conditional_success_v1",
        conditional_values,
        denominator=len(conditional_values),
        successful_count=len(conditional_values),
        failed_count=failed_applicable,
        coverage=len(conditional_values) / applicable_count if applicable_count else None,
        empty_status=macro_empty_status,
    )
    strict_macro = strict_macro.model_copy(
        update={"details": {"relation_macro_f1_strict_v1": _mean(strict_relation_values)}}
    )
    conditional_macro = conditional_macro.model_copy(
        update={
            "details": {"relation_macro_f1_conditional_success_v1": _mean(cond_relation_values)}
        }
    )
    operational_metrics = {
        "generation_success_rate": _diagnostic_rate(
            "generation_success_rate",
            sum(item.generation_success for item in samples),
            total,
        ),
        "parse_success_rate": _diagnostic_rate("parse_success_rate", parsed, total),
        "ontology_valid_rate_v1": _diagnostic_rate("ontology_valid_rate_v1", ontology_valid, total),
        "incomplete_run_rate": _diagnostic_rate(
            "incomplete_run_rate",
            len(expected_ids - set(prediction_by_id)),
            total,
        ),
    }
    if parsed:
        operational_metrics["ontology_valid_given_parse_v1"] = _diagnostic_rate(
            "ontology_valid_given_parse_v1", ontology_valid, parsed
        )
    else:
        operational_metrics["ontology_valid_given_parse_v1"] = _score_counts(
            "ontology_valid_given_parse_v1",
            MetricCounts(tp=0, fp=0, fn=0),
            gold_support=0,
            prediction_support=0,
            status=MetricStatus.NOT_APPLICABLE,
            denominator=0,
        )
    if domain_range_total:
        operational_metrics["domain_range_valid_rate_v1"] = _diagnostic_rate(
            "domain_range_valid_rate_v1", domain_range_valid, domain_range_total
        )
    if type_decision_total:
        operational_metrics["unknown_type_rate_v1"] = _diagnostic_rate(
            "unknown_type_rate_v1", unknown_type_count, type_decision_total
        )
    category_metrics: dict[str, MetricScore] = {}
    for key, counts in sorted(category_counts.items()):
        metric_name = f"{key.replace(':', '_').lower()}_f1_v1"
        score = _score_counts(
            metric_name,
            counts,
            gold_support=counts.gold_support,
            prediction_support=counts.prediction_support,
            empty_is_perfect=False,
            status=category_statuses.get(key, MetricStatus.NOT_APPLICABLE),
        )
        category_metrics[key] = score
        category_metrics[metric_name] = score
    return EvaluationReport(
        dataset_id=gold_dataset.dataset_id,
        dataset_version=gold_dataset.dataset_version,
        split=gold_dataset.split,
        total_expected=total,
        status_counts=dict(sorted(status_counts.items())),
        generation_success_count=sum(item.generation_success for item in samples),
        parse_success_count=parsed,
        ontology_valid_count=ontology_valid,
        generation_success_rate=sum(item.generation_success for item in samples) / total,
        parse_success_rate=parsed / total,
        ontology_valid_rate=ontology_valid / total,
        ontology_valid_given_parse=ontology_valid / parsed if parsed else None,
        incomplete_run=bool(set(prediction_by_id) != expected_ids),
        failed_inference_count=failed,
        successful_coverage=successful_applicable / applicable_count
        if applicable_count
        else (successful / total if total else 0.0),
        micro_metrics=micro_metrics,
        operational_metrics=operational_metrics,
        category_metrics=category_metrics,
        macro_f1_strict_v1=strict_macro,
        macro_f1_conditional_success_v1=conditional_macro,
        samples=samples,
        parent_cluster_count=len({item.parent_id for item in samples if item.parent_id}),
    )


def _add_counts(left: MetricCounts, right: MetricCounts) -> MetricCounts:
    return MetricCounts(tp=left.tp + right.tp, fp=left.fp + right.fp, fn=left.fn + right.fn)


def _merge_metric_status(
    current: MetricStatus | None,
    incoming: MetricStatus,
) -> MetricStatus:
    if current is MetricStatus.APPLICABLE or incoming is MetricStatus.APPLICABLE:
        return MetricStatus.APPLICABLE
    if current is MetricStatus.NOT_EVALUABLE or incoming is MetricStatus.NOT_EVALUABLE:
        return MetricStatus.NOT_EVALUABLE
    if (
        current is MetricStatus.NOT_EVALUABLE_DUE_TO_INFERENCE_FAILURE
        or incoming is MetricStatus.NOT_EVALUABLE_DUE_TO_INFERENCE_FAILURE
    ):
        return MetricStatus.NOT_EVALUABLE_DUE_TO_INFERENCE_FAILURE
    return incoming if current is None else current


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def evaluate_dataset(
    gold_dataset: GoldDataset,
    predictions: Iterable[StudentPrediction | GraphIR | None]
    | Mapping[str, StudentPrediction | GraphIR | None],
    *,
    allow_sealed: bool = False,
    development_only: bool = False,
) -> EvaluationReport:
    """Public descriptive alias for :func:`score_dataset`."""

    return score_dataset(
        gold_dataset,
        predictions,
        allow_sealed=allow_sealed,
        development_only=development_only,
    )


class DeterministicScorer:
    """Small service facade for callers that prefer an object API."""

    def score_graph_pair(
        self,
        gold: GoldRecord | GraphIR,
        prediction: StudentPrediction | GraphIR | None,
        *,
        sample_id: str | None = None,
    ) -> GraphPairScore:
        return score_graph_pair(gold, prediction, sample_id=sample_id)

    def score_dataset(
        self,
        gold_dataset: GoldDataset,
        predictions: Iterable[StudentPrediction | GraphIR | None]
        | Mapping[str, StudentPrediction | GraphIR | None],
        *,
        allow_sealed: bool = False,
        development_only: bool = False,
        _validated_population: GoldDataset | None = None,
    ) -> EvaluationReport:
        return score_dataset(
            gold_dataset,
            predictions,
            allow_sealed=allow_sealed,
            development_only=development_only,
            _validated_population=_validated_population,
        )


EvaluationHarness = DeterministicScorer
R5EvaluationHarness = DeterministicScorer
EvaluationScorer = DeterministicScorer
MetricResult = MetricScore
EvaluationMetric = MetricScore
score_sample = score_graph_pair
global_entity_alignment = align_entities
compute_wilson_interval = wilson_interval
wilson_ci95 = wilson_interval


__all__ = [
    "AnchorTier",
    "R5_EVALUATION_PROTOCOL_ID",
    "R5_EVALUATION_PROTOCOL_VERSION",
    "R5_SCORING_IMPLEMENTATION_VERSION",
    "R6_FULL_SCHEMA_SCORING_VERSION",
    "AlignmentPair",
    "EntityAlignment",
    "EvaluationReport",
    "EvaluationMetric",
    "ENTITY_CATEGORIES",
    "RELATION_CATEGORIES",
    "GraphPairScore",
    "MetricCounts",
    "MetricScore",
    "MetricResult",
    "MetricStatus",
    "PairedInferenceResult",
    "PredictionOutcome",
    "RelationAlignment",
    "DeterministicScorer",
    "EvaluationHarness",
    "EvaluationScorer",
    "R5EvaluationHarness",
    "SampleEvaluation",
    "ScoringError",
    "align_entities",
    "compute_wilson_interval",
    "cluster_bootstrap_delta_ci95",
    "evaluate_dataset",
    "global_entity_alignment",
    "normalize_text",
    "paired_inference",
    "score_dataset",
    "score_entity_metrics",
    "score_graph_pair",
    "score_graph_pair_r6",
    "score_relation_metrics",
    "score_sample",
    "wilson_interval",
    "wilson_ci95",
]
