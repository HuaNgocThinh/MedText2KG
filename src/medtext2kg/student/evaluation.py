"""Deterministic validation-only Student metrics using the R2-05 comparator."""

from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

from pydantic import ValidationError

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.distillation.semantic import SemanticNormalizationError, compare_graphs
from medtext2kg.student.models import (
    StudentEvaluationMetrics,
    StudentPrediction,
    StudentPredictionStatus,
)


class StudentEvaluationError(ValueError):
    """R2-06 evaluation input violates validation-only or completeness rules."""


def load_predictions_jsonl(path: str | Path) -> Iterator[StudentPrediction]:
    prediction_path = Path(path)
    with prediction_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                yield StudentPrediction.model_validate_json(line)
            except ValidationError as exc:
                raise StudentEvaluationError(
                    f"Invalid prediction at {prediction_path}:{line_number}: {exc}"
                ) from exc


def evaluate_validation_predictions(
    predictions: Iterable[StudentPrediction],
    samples: Iterable[DatasetSample],
) -> StudentEvaluationMetrics:
    """Join by trace ID only after generation and compare against validation Gold."""
    prediction_rows = list(predictions)
    validation_samples = list(samples)
    if any(sample.split != "validation" for sample in validation_samples):
        raise StudentEvaluationError("R2-06 evaluation is restricted to validation split")
    prediction_ids = [prediction.sample_id for prediction in prediction_rows]
    duplicate_ids = sorted(item for item, count in Counter(prediction_ids).items() if count > 1)
    if duplicate_ids:
        raise StudentEvaluationError(f"Duplicate prediction IDs: {duplicate_ids[:5]}")
    sample_by_id = {sample.id: sample for sample in validation_samples}
    if set(prediction_ids) != set(sample_by_id):
        raise StudentEvaluationError("Prediction IDs must exactly match evaluated validation IDs")
    if any(sample.gold_graph is None for sample in validation_samples):
        raise StudentEvaluationError(
            "Every validation sample requires evaluation-only Gold GraphIR"
        )

    generation_success = 0
    parse_success = 0
    ontology_valid = 0
    entity_exact = 0
    relation_exact = 0
    semantic_exact = 0
    for prediction in prediction_rows:
        generation_success += prediction.status is not StudentPredictionStatus.GENERATION_ERROR
        if prediction.graph is None:
            continue
        parse_success += 1
        ontology_valid += bool(prediction.validation and prediction.validation.is_valid)
        gold = sample_by_id[prediction.sample_id].gold_graph
        if gold is None:
            raise StudentEvaluationError("Gold GraphIR unexpectedly missing")
        try:
            comparison = compare_graphs(prediction.graph, gold)
        except SemanticNormalizationError:
            continue
        entity_exact += comparison.entity_exact_match
        relation_exact += comparison.relation_exact_match
        semantic_exact += comparison.semantic_exact_match

    total = len(validation_samples)

    def rate(count: int) -> float:
        return count / total if total else 0

    return StudentEvaluationMetrics(
        total_samples=total,
        generation_success_count=generation_success,
        generation_success_rate=rate(generation_success),
        parse_success_count=parse_success,
        parse_success_rate=rate(parse_success),
        ontology_valid_count=ontology_valid,
        ontology_valid_rate=rate(ontology_valid),
        entity_exact_match_count=entity_exact,
        entity_exact_match_rate=rate(entity_exact),
        relation_exact_match_count=relation_exact,
        relation_exact_match_rate=rate(relation_exact),
        semantic_exact_match_count=semantic_exact,
        semantic_exact_match_rate=rate(semantic_exact),
    )
