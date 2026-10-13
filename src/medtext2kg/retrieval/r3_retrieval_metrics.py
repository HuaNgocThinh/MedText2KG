"""Deterministic ranking metrics and grouped summaries for R3-05."""

from collections import defaultdict
from collections.abc import Iterable

from medtext2kg.retrieval.r3_ablation_models import (
    EVALUATION_ID,
    SCHEMA_VERSION,
    MetricSummary,
    RetrievalAggregateReport,
    RetrievalEvaluationRecord,
    TargetCoverageSummary,
)


def hit_at_k(targets: Iterable[str], ranked_names: Iterable[str], k: int) -> bool:
    if k <= 0:
        raise ValueError("k must be positive")
    target_set = set(targets)
    return bool(target_set.intersection(tuple(ranked_names)[:k]))


def reciprocal_rank(targets: Iterable[str], ranked_names: Iterable[str]) -> float:
    target_set = set(targets)
    for rank, name in enumerate(ranked_names, 1):
        if name in target_set:
            return 1.0 / rank
    return 0.0


def _mean(values: Iterable[float | bool]) -> float:
    collected = [float(value) for value in values]
    return sum(collected) / len(collected) if collected else 0.0


def _mean_optional(values: Iterable[float | bool | None]) -> float | None:
    collected = [float(value) for value in values if value is not None]
    return sum(collected) / len(collected) if collected else None


def _coverage_summary(
    records: tuple[RetrievalEvaluationRecord, ...], *, entity: bool
) -> TargetCoverageSummary:
    if entity:
        total = sum(item.entity_gold_target_count for item in records)
        covered = sum(item.entity_index_covered_target_count for item in records)
    else:
        total = sum(item.relation_gold_target_count for item in records)
        covered = sum(item.relation_index_covered_target_count for item in records)
    return TargetCoverageSummary(
        total_gold_targets=total,
        covered_gold_targets=covered,
        uncovered_gold_targets=total - covered,
        coverage_rate=covered / total if total else None,
    )


def summarize_metrics(records: Iterable[RetrievalEvaluationRecord]) -> MetricSummary:
    items = tuple(records)
    entity_covered = tuple(item for item in items if item.entity_index_covered_target_count)
    relation_covered = tuple(item for item in items if item.relation_index_covered_target_count)
    return MetricSummary(
        sample_count=len(items),
        retrieval_runtime_failure_count=sum(item.retrieval_runtime_failed for item in items),
        sample_coverage=_mean(not item.retrieval_runtime_failed for item in items),
        entity_hit_at_1=_mean(item.entity_hit_at_k["1"] for item in items),
        entity_hit_at_3=_mean(item.entity_hit_at_k["3"] for item in items),
        entity_hit_at_5=_mean(item.entity_hit_at_k["5"] for item in items),
        entity_mrr=_mean(item.entity_mrr for item in items),
        relation_hit_at_1=_mean(item.relation_hit_at_k["1"] for item in items),
        relation_hit_at_3=_mean(item.relation_hit_at_k["3"] for item in items),
        relation_hit_at_5=_mean(item.relation_hit_at_k["5"] for item in items),
        relation_mrr=_mean(item.relation_mrr for item in items),
        entity_covered_sample_count=len(entity_covered),
        relation_covered_sample_count=len(relation_covered),
        entity_covered_target_hit_at_1=_mean_optional(
            item.entity_covered_target_hit_at_k["1"] for item in entity_covered
        ),
        entity_covered_target_hit_at_3=_mean_optional(
            item.entity_covered_target_hit_at_k["3"] for item in entity_covered
        ),
        entity_covered_target_hit_at_5=_mean_optional(
            item.entity_covered_target_hit_at_k["5"] for item in entity_covered
        ),
        entity_covered_target_mrr=_mean_optional(
            item.entity_covered_target_mrr for item in entity_covered
        ),
        relation_covered_target_hit_at_1=_mean_optional(
            item.relation_covered_target_hit_at_k["1"] for item in relation_covered
        ),
        relation_covered_target_hit_at_3=_mean_optional(
            item.relation_covered_target_hit_at_k["3"] for item in relation_covered
        ),
        relation_covered_target_hit_at_5=_mean_optional(
            item.relation_covered_target_hit_at_k["5"] for item in relation_covered
        ),
        relation_covered_target_mrr=_mean_optional(
            item.relation_covered_target_mrr for item in relation_covered
        ),
        joint_success_at_1=_mean(item.joint_success_at_k["1"] for item in items),
        joint_success_at_3=_mean(item.joint_success_at_k["3"] for item in items),
        joint_success_at_5=_mean(item.joint_success_at_k["5"] for item in items),
        entity_target_coverage=_coverage_summary(items, entity=True),
        relation_target_coverage=_coverage_summary(items, entity=False),
    )


def _group(
    records: tuple[RetrievalEvaluationRecord, ...],
    key_getter,
) -> dict[str, MetricSummary]:
    grouped: dict[str, list[RetrievalEvaluationRecord]] = defaultdict(list)
    for record in records:
        for key in key_getter(record):
            grouped[key].append(record)
    return {key: summarize_metrics(grouped[key]) for key in sorted(grouped)}


def aggregate_metrics(
    records: Iterable[RetrievalEvaluationRecord],
) -> RetrievalAggregateReport:
    items = tuple(sorted(records, key=lambda item: (item.sample_id, item.condition.value)))
    return RetrievalAggregateReport(
        evaluation_id=EVALUATION_ID,
        schema_version=SCHEMA_VERSION,
        overall=summarize_metrics(items),
        per_condition=_group(items, lambda item: (item.condition.value,)),
        per_source=_group(items, lambda item: (item.source_dataset_id,)),
        per_split=_group(items, lambda item: (item.split,)),
        per_difficulty=_group(items, lambda item: item.difficulty_tags),
        per_shift=_group(
            items,
            lambda item: (item.shift_type,) if item.shift_type is not None else (),
        ),
    )
