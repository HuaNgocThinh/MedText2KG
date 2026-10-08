"""Deterministic paired metrics, McNemar statistics, and error analysis."""

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from enum import Enum
from typing import Literal

from pydantic import Field, model_validator

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.distillation.semantic import (
    SemanticComparisonResult,
    SemanticNormalizationError,
    compare_graphs,
)
from medtext2kg.evaluation.protocol import MetricName, ProtocolModel
from medtext2kg.student.models import (
    StudentEvaluationMetrics,
    StudentPrediction,
    StudentPredictionStatus,
)

PairedMetricName = Literal[
    "parse_success",
    "ontology_valid",
    "entity_exact_match",
    "relation_exact_match",
    "semantic_exact_match",
]


class FinalEvaluationAnalysisError(ValueError):
    """Predictions cannot be compared as one complete paired experiment."""


class SampleMetricOutcome(ProtocolModel):
    sample_id: str = Field(min_length=1)
    generation_success: bool
    parse_success: bool
    ontology_valid: bool
    entity_exact_match: bool
    relation_exact_match: bool
    semantic_exact_match: bool

    def value(self, metric: MetricName) -> bool:
        return bool(getattr(self, metric))


class PairedComparison(ProtocolModel):
    first_model: str = Field(min_length=1)
    second_model: str = Field(min_length=1)
    metric: PairedMetricName
    total_samples: int = Field(gt=0)
    both_correct: int = Field(ge=0)
    first_wrong_second_correct: int = Field(ge=0)
    first_correct_second_wrong: int = Field(ge=0)
    both_wrong: int = Field(ge=0)
    n01: int = Field(ge=0)
    n10: int = Field(ge=0)
    first_accuracy: float = Field(ge=0, le=1)
    second_accuracy: float = Field(ge=0, le=1)
    absolute_accuracy_difference: float = Field(ge=-1, le=1)
    exact_mcnemar_p_value: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_counts(self) -> "PairedComparison":
        categories = (
            self.both_correct
            + self.first_wrong_second_correct
            + self.first_correct_second_wrong
            + self.both_wrong
        )
        if categories != self.total_samples:
            raise ValueError("paired correctness categories must sum to total_samples")
        if self.n01 != self.first_wrong_second_correct:
            raise ValueError("n01 must equal first-wrong/second-correct count")
        if self.n10 != self.first_correct_second_wrong:
            raise ValueError("n10 must equal first-correct/second-wrong count")
        return self


class ErrorCategory(str, Enum):
    MISSING_ENTITY = "missing_entity"
    EXTRA_ENTITY = "extra_entity"
    WRONG_ENTITY_TYPE = "wrong_entity_type"
    MISSING_RELATION = "missing_relation"
    EXTRA_RELATION = "extra_relation"
    WRONG_RELATION_TYPE = "wrong_relation_type"
    WRONG_ENDPOINT = "wrong_endpoint"
    GENERATION_FAILURE = "generation_failure"
    PARSE_FAILURE = "parse_failure"
    ONTOLOGY_INVALID = "ontology_invalid_output"
    SEMANTIC_MISMATCH = "semantic_mismatch"


class SampleErrorAnalysis(ProtocolModel):
    sample_id: str = Field(min_length=1)
    categories: list[ErrorCategory]
    semantic_comparison: SemanticComparisonResult | None = None


class FinalReportRow(ProtocolModel):
    model: str = Field(min_length=1)
    generation_success: float = Field(ge=0, le=1)
    parse_success: float = Field(ge=0, le=1)
    ontology_valid: float = Field(ge=0, le=1)
    entity_exact_match: float = Field(ge=0, le=1)
    relation_exact_match: float = Field(ge=0, le=1)
    semantic_exact_match: float = Field(ge=0, le=1)


class AblationReportRow(ProtocolModel):
    comparison: str = Field(min_length=1)
    delta_semantic_exact_match: float = Field(ge=-1, le=1)
    n01: int = Field(ge=0)
    n10: int = Field(ge=0)
    paired_p_value: float = Field(ge=0, le=1)


def build_sample_metric_outcomes(
    predictions: Iterable[StudentPrediction],
    samples: Iterable[DatasetSample],
) -> list[SampleMetricOutcome]:
    """Apply the existing exact comparator per sample without changing its semantics."""
    prediction_rows = list(predictions)
    sample_rows = list(samples)
    prediction_by_id = _unique_by_id(prediction_rows, label="prediction")
    sample_by_id = _unique_by_id(sample_rows, label="sample")
    if set(prediction_by_id) != set(sample_by_id):
        raise FinalEvaluationAnalysisError("Prediction and sample IDs must match exactly")
    if any(sample.gold_graph is None for sample in sample_rows):
        raise FinalEvaluationAnalysisError("Every paired sample requires Gold GraphIR")

    outcomes: list[SampleMetricOutcome] = []
    for sample in sample_rows:
        prediction = prediction_by_id[sample.id]
        comparison = _semantic_comparison(prediction, sample)
        outcomes.append(
            SampleMetricOutcome(
                sample_id=sample.id,
                generation_success=(
                    prediction.status is not StudentPredictionStatus.GENERATION_ERROR
                ),
                parse_success=prediction.graph is not None,
                ontology_valid=bool(
                    prediction.validation is not None and prediction.validation.is_valid
                ),
                entity_exact_match=bool(comparison and comparison.entity_exact_match),
                relation_exact_match=bool(comparison and comparison.relation_exact_match),
                semantic_exact_match=bool(comparison and comparison.semantic_exact_match),
            )
        )
    return outcomes


def compare_paired_outcomes(
    first: Iterable[SampleMetricOutcome],
    second: Iterable[SampleMetricOutcome],
    *,
    first_model: str,
    second_model: str,
    metric: PairedMetricName = "semantic_exact_match",
) -> PairedComparison:
    first_rows = list(first)
    second_rows = list(second)
    first_by_id = _unique_by_id(first_rows, label="first outcome")
    second_by_id = _unique_by_id(second_rows, label="second outcome")
    if set(first_by_id) != set(second_by_id):
        raise FinalEvaluationAnalysisError("Paired model sample IDs must match exactly")
    if not first_rows:
        raise FinalEvaluationAnalysisError("At least one paired outcome is required")

    counts: Counter[tuple[bool, bool]] = Counter()
    for row in first_rows:
        counts[(row.value(metric), second_by_id[row.sample_id].value(metric))] += 1
    both_correct = counts[(True, True)]
    n01 = counts[(False, True)]
    n10 = counts[(True, False)]
    both_wrong = counts[(False, False)]
    total = len(first_rows)
    first_correct = both_correct + n10
    second_correct = both_correct + n01
    return PairedComparison(
        first_model=first_model,
        second_model=second_model,
        metric=metric,
        total_samples=total,
        both_correct=both_correct,
        first_wrong_second_correct=n01,
        first_correct_second_wrong=n10,
        both_wrong=both_wrong,
        n01=n01,
        n10=n10,
        first_accuracy=first_correct / total,
        second_accuracy=second_correct / total,
        absolute_accuracy_difference=(second_correct - first_correct) / total,
        exact_mcnemar_p_value=exact_mcnemar_p_value(n01=n01, n10=n10),
    )


def exact_mcnemar_p_value(*, n01: int, n10: int) -> float:
    """Return the dependency-free exact two-sided binomial McNemar p-value."""
    if n01 < 0 or n10 < 0:
        raise ValueError("McNemar discordant counts cannot be negative")
    discordant = n01 + n10
    if discordant == 0:
        return 1.0
    tail = min(n01, n10)
    probability = sum(math.comb(discordant, value) for value in range(tail + 1))
    return min(1.0, 2.0 * probability / (2**discordant))


def analyze_prediction_error(
    prediction: StudentPrediction,
    sample: DatasetSample,
) -> SampleErrorAnalysis:
    if prediction.sample_id != sample.id:
        raise FinalEvaluationAnalysisError("Prediction and sample IDs differ")
    categories: set[ErrorCategory] = set()
    if prediction.graph is None:
        categories.add(
            ErrorCategory.GENERATION_FAILURE
            if prediction.status is StudentPredictionStatus.GENERATION_ERROR
            else ErrorCategory.PARSE_FAILURE
        )
        return SampleErrorAnalysis(
            sample_id=sample.id,
            categories=sorted(categories, key=lambda item: item.value),
        )
    if not prediction.validation or not prediction.validation.is_valid:
        categories.add(ErrorCategory.ONTOLOGY_INVALID)
    comparison = _semantic_comparison(prediction, sample)
    if comparison is None:
        categories.add(ErrorCategory.SEMANTIC_MISMATCH)
        return SampleErrorAnalysis(
            sample_id=sample.id,
            categories=sorted(categories, key=lambda item: item.value),
        )
    if comparison.missing_entities:
        categories.add(ErrorCategory.MISSING_ENTITY)
    if comparison.extra_entities:
        categories.add(ErrorCategory.EXTRA_ENTITY)
    if _has_wrong_entity_type(comparison):
        categories.add(ErrorCategory.WRONG_ENTITY_TYPE)
    if comparison.missing_relations:
        categories.add(ErrorCategory.MISSING_RELATION)
    if comparison.extra_relations:
        categories.add(ErrorCategory.EXTRA_RELATION)
    if _has_wrong_relation_type(comparison):
        categories.add(ErrorCategory.WRONG_RELATION_TYPE)
    if _has_wrong_endpoint(comparison):
        categories.add(ErrorCategory.WRONG_ENDPOINT)
    if not comparison.semantic_exact_match:
        categories.add(ErrorCategory.SEMANTIC_MISMATCH)
    return SampleErrorAnalysis(
        sample_id=sample.id,
        categories=sorted(categories, key=lambda item: item.value),
        semantic_comparison=comparison,
    )


def build_final_report_rows(
    metrics_by_model: Mapping[str, StudentEvaluationMetrics],
) -> list[FinalReportRow]:
    return [
        FinalReportRow(
            model=model,
            generation_success=metrics.generation_success_rate,
            parse_success=metrics.parse_success_rate,
            ontology_valid=metrics.ontology_valid_rate,
            entity_exact_match=metrics.entity_exact_match_rate,
            relation_exact_match=metrics.relation_exact_match_rate,
            semantic_exact_match=metrics.semantic_exact_match_rate,
        )
        for model, metrics in metrics_by_model.items()
    ]


def summarize_sample_metric_outcomes(
    outcomes: Iterable[SampleMetricOutcome],
) -> StudentEvaluationMetrics:
    """Aggregate the frozen binary metrics for an already authorized sample set."""
    rows = list(outcomes)
    _unique_by_id(rows, label="metric outcome")
    total = len(rows)

    def count(metric: MetricName) -> int:
        return sum(row.value(metric) for row in rows)

    def rate(value: int) -> float:
        return value / total if total else 0.0

    generation = count("generation_success")
    parse = count("parse_success")
    ontology = count("ontology_valid")
    entities = count("entity_exact_match")
    relations = count("relation_exact_match")
    semantic = count("semantic_exact_match")
    return StudentEvaluationMetrics(
        total_samples=total,
        generation_success_count=generation,
        generation_success_rate=rate(generation),
        parse_success_count=parse,
        parse_success_rate=rate(parse),
        ontology_valid_count=ontology,
        ontology_valid_rate=rate(ontology),
        entity_exact_match_count=entities,
        entity_exact_match_rate=rate(entities),
        relation_exact_match_count=relations,
        relation_exact_match_rate=rate(relations),
        semantic_exact_match_count=semantic,
        semantic_exact_match_rate=rate(semantic),
    )


def build_ablation_report_rows(
    comparisons: Iterable[PairedComparison],
) -> list[AblationReportRow]:
    rows: list[AblationReportRow] = []
    for comparison in comparisons:
        if comparison.metric != "semantic_exact_match":
            raise FinalEvaluationAnalysisError(
                "Ablation report rows require semantic_exact_match comparisons"
            )
        rows.append(
            AblationReportRow(
                comparison=f"{comparison.first_model} vs {comparison.second_model}",
                delta_semantic_exact_match=comparison.absolute_accuracy_difference,
                n01=comparison.n01,
                n10=comparison.n10,
                paired_p_value=comparison.exact_mcnemar_p_value,
            )
        )
    return rows


def _unique_by_id(rows: Iterable[object], *, label: str) -> dict[str, object]:
    result: dict[str, object] = {}
    for row in rows:
        identifier = getattr(row, "sample_id", None) or getattr(row, "id", None)
        if not isinstance(identifier, str):
            raise FinalEvaluationAnalysisError(f"{label} lacks a string sample ID")
        if identifier in result:
            raise FinalEvaluationAnalysisError(f"Duplicate {label} ID: {identifier!r}")
        result[identifier] = row
    return result


def _semantic_comparison(
    prediction: StudentPrediction,
    sample: DatasetSample,
) -> SemanticComparisonResult | None:
    if prediction.graph is None or sample.gold_graph is None:
        return None
    try:
        return compare_graphs(prediction.graph, sample.gold_graph)
    except SemanticNormalizationError:
        return None


def _has_wrong_entity_type(comparison: SemanticComparisonResult) -> bool:
    return any(
        missing.name == extra.name and missing.type != extra.type
        for missing in comparison.missing_entities
        for extra in comparison.extra_entities
    )


def _has_wrong_relation_type(comparison: SemanticComparisonResult) -> bool:
    return any(
        missing.source == extra.source
        and missing.target == extra.target
        and missing.relation != extra.relation
        for missing in comparison.missing_relations
        for extra in comparison.extra_relations
    )


def _has_wrong_endpoint(comparison: SemanticComparisonResult) -> bool:
    return any(
        missing.relation == extra.relation
        and (missing.source != extra.source or missing.target != extra.target)
        for missing in comparison.missing_relations
        for extra in comparison.extra_relations
    )
