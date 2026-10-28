"""R3-08 sealed-test authorization, aligned evaluation, and metric summaries.

This module is intentionally separate from the frozen R2-08 final-test
protocol.  R3-06 adapters have their own identities and checkpoint contracts,
while the only code path that can read an R3 test artifact starts with
``authorize_r3_sealed_test``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from medtext2kg.benchmark.dataset_models import R3DatasetRecord
from medtext2kg.benchmark.ood_models import OODDatasetRecord
from medtext2kg.datasets.models import DatasetSample
from medtext2kg.evaluation.comparison import (
    SampleMetricOutcome,
    build_sample_metric_outcomes,
    summarize_sample_metric_outcomes,
)
from medtext2kg.evaluation.paired_statistics import compute_all_paired_statistics
from medtext2kg.evaluation.r3_error_analysis import infer_stratum
from medtext2kg.student.io import atomic_write_json, bytes_sha256, file_sha256, stable_json
from medtext2kg.student.models import StudentEvaluationMetrics, StudentPrediction
from medtext2kg.student.prediction_storage import StudentPredictionStore

R3_FINAL_PROTOCOL_ID = "r3_08_final_evaluation_v1"
R3_BENCHMARK_ID = "r3_hard_benchmark_v1"
R3_FINAL_TEST_SPLIT = "test"
R3_FINAL_MODEL_LABELS = ("A", "B", "C")
R3_FINAL_STRATA = ("base_clean", "hard_noisy", "lexical_ood", "domain_shift")
R3_FINAL_METRICS = (
    "parse_success",
    "ontology_valid",
    "entity_exact_match",
    "relation_exact_match",
    "semantic_exact_match",
)
MODEL_A_ADAPTER_SHA256 = "520146af0f59e6a6c668956c802c4819babcd0340a46d180c700a031279e560b"


class R3FinalEvaluationError(RuntimeError):
    """R3-08 cannot proceed without its explicit final-evaluation contract."""


class R3SealedTestAccessError(PermissionError, R3FinalEvaluationError):
    """The R3 sealed test was requested without explicit authorization."""


class R3FinalDatasetIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    benchmark_id: Literal["r3_hard_benchmark_v1"] = R3_BENCHMARK_ID
    split: Literal["test"] = R3_FINAL_TEST_SPLIT
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sample_count: int = Field(gt=0)
    ordered_sample_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class R3FinalAuthorization(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    protocol_id: Literal["r3_08_final_evaluation_v1"] = R3_FINAL_PROTOCOL_ID
    benchmark_id: Literal["r3_hard_benchmark_v1"] = R3_BENCHMARK_ID
    allow_sealed_test: Literal[True] = True


class R3FinalModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    label: Literal["A", "B", "C"]
    adapter_path: str = Field(min_length=1)
    training_id: str = Field(min_length=1)
    checkpoint_step: int | None = Field(default=None, ge=0)


@dataclass(frozen=True)
class R3FinalTestContext:
    authorization: R3FinalAuthorization
    samples: tuple[DatasetSample, ...]
    dataset_identity: R3FinalDatasetIdentity


class AuthorizedR3FinalEngine:
    """Expose test text to a validation-only engine without Gold or metadata."""

    def __init__(self, engine: object, authorization: R3FinalAuthorization) -> None:
        if authorization.protocol_id != R3_FINAL_PROTOCOL_ID:
            raise R3FinalEvaluationError("R3 engine authorization does not match R3-08")
        self._engine = engine
        self._authorization = authorization

    def predict(self, sample: DatasetSample) -> StudentPrediction:
        if not self._authorization.allow_sealed_test:
            raise R3FinalEvaluationError("R3 final engine is not authorized")
        if sample.split != R3_FINAL_TEST_SPLIT:
            raise R3FinalEvaluationError("R3 final engine accepts test samples only")
        isolated = DatasetSample(
            id=sample.id,
            source="r3_08_authorized_final_test",
            text=sample.text,
            split="validation",
        )
        prediction = self._engine.predict(isolated)
        if prediction.sample_id != sample.id:
            raise R3FinalEvaluationError(
                f"Engine returned sample_id {prediction.sample_id!r} for {sample.id!r}"
            )
        return prediction


def authorize_r3_sealed_test(
    *,
    allow_sealed_test: bool = False,
    benchmark_id: str = R3_BENCHMARK_ID,
    protocol_id: str = R3_FINAL_PROTOCOL_ID,
) -> R3FinalAuthorization:
    """Require the explicit CLI flag and the frozen R3 benchmark/protocol IDs."""

    if not allow_sealed_test:
        raise R3SealedTestAccessError(
            "R3 test access is sealed; pass --allow-sealed-test explicitly"
        )
    if benchmark_id != R3_BENCHMARK_ID:
        raise R3SealedTestAccessError(f"R3-08 requires benchmark_id={R3_BENCHMARK_ID!r}")
    if protocol_id != R3_FINAL_PROTOCOL_ID:
        raise R3SealedTestAccessError(f"R3-08 requires protocol_id={R3_FINAL_PROTOCOL_ID!r}")
    return R3FinalAuthorization()


def load_r3_final_test_context(
    dataset_path: str | Path,
    *,
    allow_sealed_test: bool = False,
    benchmark_id: str = R3_BENCHMARK_ID,
    protocol_id: str = R3_FINAL_PROTOCOL_ID,
) -> R3FinalTestContext:
    """Authorize before opening, hashing, or parsing the sealed test path."""

    authorization = authorize_r3_sealed_test(
        allow_sealed_test=allow_sealed_test,
        benchmark_id=benchmark_id,
        protocol_id=protocol_id,
    )
    path = Path(dataset_path).expanduser()
    try:
        before = file_sha256(path)
        samples = tuple(_load_r3_test_samples(path))
        after = file_sha256(path)
    except (OSError, UnicodeError, ValueError) as exc:
        raise R3FinalEvaluationError(
            f"Unable to load authorized R3 test data {path}: {exc}"
        ) from exc
    if before != after:
        raise R3FinalEvaluationError("R3 test dataset changed while it was being loaded")
    if not samples:
        raise R3FinalEvaluationError("Authorized R3 test dataset is empty")
    _validate_unique_ids(samples)
    identity = R3FinalDatasetIdentity(
        path=str(path.resolve()),
        sha256=after,
        sample_count=len(samples),
        ordered_sample_ids_sha256=_ordered_ids_sha256(sample.id for sample in samples),
    )
    return R3FinalTestContext(authorization, samples, identity)


def evaluate_r3_predictions(
    predictions: Iterable[StudentPrediction],
    samples: Iterable[DatasetSample],
    *,
    model_label: str,
) -> tuple[
    StudentEvaluationMetrics, list[SampleMetricOutcome], dict[str, StudentEvaluationMetrics]
]:
    """Evaluate one aligned model and return overall plus stratum metrics."""

    rows = list(predictions)
    sample_rows = list(samples)
    if any(sample.split != R3_FINAL_TEST_SPLIT for sample in sample_rows):
        raise R3FinalEvaluationError("R3-08 metric evaluation accepts test samples only")
    validate_r3_prediction_alignment(rows, sample_rows, model_label=model_label)
    validation_samples = [
        sample.model_copy(update={"split": "validation"}) for sample in sample_rows
    ]
    outcomes = build_sample_metric_outcomes(rows, validation_samples)
    overall = summarize_sample_metric_outcomes(outcomes)
    sample_by_id = {sample.id: sample for sample in sample_rows}
    grouped: dict[str, list[SampleMetricOutcome]] = {}
    for outcome in outcomes:
        stratum = infer_stratum(sample_by_id[outcome.sample_id])
        grouped.setdefault(stratum, []).append(outcome)
    stratified = {
        stratum: summarize_sample_metric_outcomes(grouped.get(stratum, []))
        for stratum in R3_FINAL_STRATA
    }
    return overall, outcomes, stratified


def validate_r3_prediction_alignment(
    predictions: Iterable[StudentPrediction],
    samples: Iterable[DatasetSample],
    *,
    model_label: str,
) -> None:
    """Require exactly one prediction per test ID in canonical order."""

    prediction_rows = list(predictions)
    sample_rows = list(samples)
    if any(sample.split != R3_FINAL_TEST_SPLIT for sample in sample_rows):
        raise R3FinalEvaluationError("R3-08 alignment accepts test samples only")
    expected = [sample.id for sample in sample_rows]
    actual = [prediction.sample_id for prediction in prediction_rows]
    if _duplicates(expected):
        raise R3FinalEvaluationError("R3 test samples contain duplicate IDs")
    if _duplicates(actual):
        raise R3FinalEvaluationError(f"Model {model_label} predictions contain duplicate IDs")
    if actual != expected:
        raise R3FinalEvaluationError(
            f"Model {model_label} prediction IDs must match test IDs in canonical order"
        )


def run_r3_final_model(
    context: R3FinalTestContext,
    *,
    model: R3FinalModelSpec,
    engine: object,
    output_dir: str | Path,
    resume: bool = False,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[StudentPrediction], StudentEvaluationMetrics, dict[str, object]]:
    """Generate one authorized model output with atomic per-sample checkpoints."""

    _validate_context(context)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    prefix = f"model_{model.label.casefold()}"
    prediction_path = directory / f"{prefix}_predictions.jsonl"
    metrics_path = directory / f"{prefix}_metrics.json"
    manifest_path = directory / f"{prefix}_manifest.json"
    if not resume and any(path.exists() for path in (prediction_path, metrics_path, manifest_path)):
        raise R3FinalEvaluationError(
            f"R3-08 artifacts already exist for model {model.label}; use --resume"
        )
    store = StudentPredictionStore(
        prediction_path,
        (sample.id for sample in context.samples),
        resume=resume,
    )
    if not resume:
        store.reset()
    manifest: dict[str, object] = {
        "schema_version": 1,
        "phase": "r3_08_final_evaluation",
        "protocol_id": R3_FINAL_PROTOCOL_ID,
        "benchmark_id": R3_BENCHMARK_ID,
        "split": R3_FINAL_TEST_SPLIT,
        "test_split_accessed": True,
        "model_label": model.label,
        "training_id": model.training_id,
        "checkpoint_step": model.checkpoint_step,
        "adapter_path": str(Path(model.adapter_path).expanduser().resolve()),
        "dataset": context.dataset_identity.model_dump(mode="json"),
        "prediction_output_path": str(prediction_path.resolve()),
        "total_input_samples": len(context.samples),
        "completed_count": len(store),
        "remaining_count": len(context.samples) - len(store),
        "resumed": resume,
    }
    atomic_write_json(manifest_path, manifest)
    authorized_engine = AuthorizedR3FinalEngine(engine, context.authorization)
    for sample in context.samples:
        if store.contains(sample.id):
            continue
        prediction = authorized_engine.predict(sample)
        store.checkpoint(prediction)
        manifest["completed_count"] = len(store)
        manifest["remaining_count"] = len(context.samples) - len(store)
        atomic_write_json(manifest_path, manifest)
        if progress is not None:
            progress(f"Model {model.label} [{len(store)}/{len(context.samples)}] {sample.id}")
    predictions = store.ordered_predictions()
    metrics, _, _ = evaluate_r3_predictions(predictions, context.samples, model_label=model.label)
    atomic_write_json(metrics_path, metrics)
    return predictions, metrics, manifest


def build_r3_final_summary(
    context: R3FinalTestContext,
    *,
    predictions_by_model: Mapping[str, Iterable[StudentPrediction]],
    output_dir: str | Path,
) -> dict[str, object]:
    """Build final per-model, stratified, and paired summaries from artifacts."""

    _validate_context(context)
    if set(predictions_by_model) != set(R3_FINAL_MODEL_LABELS):
        raise R3FinalEvaluationError("R3-08 summary requires predictions for A, B, and C")
    outcome_sets: dict[str, list[SampleMetricOutcome]] = {}
    metrics: dict[str, StudentEvaluationMetrics] = {}
    stratified: dict[str, dict[str, StudentEvaluationMetrics]] = {}
    for label in R3_FINAL_MODEL_LABELS:
        overall, outcomes, per_stratum = evaluate_r3_predictions(
            predictions_by_model[label], context.samples, model_label=label
        )
        metrics[label] = overall
        outcome_sets[label] = outcomes
        stratified[label] = per_stratum
    paired = compute_all_paired_statistics(outcome_sets)
    summary = {
        "schema_version": 1,
        "phase": "r3_08_final_evaluation",
        "protocol_id": R3_FINAL_PROTOCOL_ID,
        "benchmark_id": R3_BENCHMARK_ID,
        "split": R3_FINAL_TEST_SPLIT,
        "test_split_accessed": True,
        "dataset": context.dataset_identity.model_dump(mode="json"),
        "models": {
            label: metrics[label].model_dump(mode="json") for label in R3_FINAL_MODEL_LABELS
        },
        "stratified_metrics": {
            label: {
                stratum: value.model_dump(mode="json")
                for stratum, value in stratified[label].items()
            }
            for label in R3_FINAL_MODEL_LABELS
        },
        "paired_statistics": [item.model_dump(mode="json") for item in paired],
    }
    output = Path(output_dir) / "final_evaluation.json"
    atomic_write_json(output, summary)
    return summary


def _load_r3_test_samples(path: Path) -> list[DatasetSample]:
    samples: list[DatasetSample] = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                sample = DatasetSample.model_validate_json(line)
            except ValidationError:
                try:
                    hard = R3DatasetRecord.model_validate_json(line)
                except ValidationError:
                    try:
                        ood = OODDatasetRecord.model_validate_json(line)
                    except ValidationError as exc:
                        raise R3FinalEvaluationError(
                            f"Invalid R3 test row at {path}:{line_number}"
                        ) from exc
                    sample = DatasetSample(
                        id=ood.sample_id,
                        source=ood.dataset_id,
                        text=ood.text,
                        source_metadata={
                            "source_dataset_id": ood.dataset_id,
                            "shift_family": ood.shift_family.value,
                            "shift_type": ood.shift_type,
                        },
                        gold_graph=ood.gold_graph,
                        split="test",
                    )
                else:
                    sample = DatasetSample(
                        id=hard.sample_id,
                        source=hard.dataset_id,
                        text=hard.text,
                        source_metadata={
                            "source_dataset_id": hard.dataset_id,
                            "difficulty_tags": [tag.value for tag in hard.difficulty_tags],
                        },
                        gold_graph=hard.gold_graph,
                        split="test",
                    )
            if sample.split != R3_FINAL_TEST_SPLIT:
                raise R3FinalEvaluationError("Authorized R3 benchmark input must be test only")
            if sample.gold_graph is None:
                raise R3FinalEvaluationError("R3 final test rows require Gold GraphIR")
            samples.append(sample)
    return samples


def _validate_context(context: R3FinalTestContext) -> None:
    if context.authorization.protocol_id != R3_FINAL_PROTOCOL_ID:
        raise R3FinalEvaluationError("R3 context lacks matching authorization")
    if not context.samples or any(
        sample.split != R3_FINAL_TEST_SPLIT for sample in context.samples
    ):
        raise R3FinalEvaluationError("R3 final context must contain test samples only")
    if context.dataset_identity.sample_count != len(context.samples):
        raise R3FinalEvaluationError("R3 dataset identity count does not match samples")


def _validate_unique_ids(samples: Iterable[DatasetSample]) -> None:
    duplicates = _duplicates(sample.id for sample in samples)
    if duplicates:
        raise R3FinalEvaluationError(f"R3 test dataset has duplicate IDs: {duplicates[:5]}")


def _duplicates(values: Iterable[str]) -> list[str]:
    return sorted(value for value, count in Counter(values).items() if count > 1)


def _ordered_ids_sha256(values: Iterable[str]) -> str:
    return bytes_sha256(stable_json(list(values)).encode("utf-8"))


__all__ = [
    "MODEL_A_ADAPTER_SHA256",
    "R3FinalAuthorization",
    "R3FinalDatasetIdentity",
    "R3FinalEvaluationError",
    "R3FinalModelSpec",
    "R3_FINAL_STRATA",
    "R3FinalTestContext",
    "R3SealedTestAccessError",
    "AuthorizedR3FinalEngine",
    "authorize_r3_sealed_test",
    "build_r3_final_summary",
    "evaluate_r3_predictions",
    "load_r3_final_test_context",
    "run_r3_final_model",
    "validate_r3_prediction_alignment",
]
