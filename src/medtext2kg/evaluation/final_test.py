"""Sealed R2-08 final-test orchestration and paired statistical analysis."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import Field, ValidationError, field_validator, model_validator

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.evaluation.comparison import (
    FinalEvaluationAnalysisError,
    PairedMetricName,
    SampleMetricOutcome,
    build_sample_metric_outcomes,
    compare_paired_outcomes,
)
from medtext2kg.evaluation.protocol import (
    FINAL_EVALUATION_PROTOCOL_ID,
    AdapterIdentity,
    FinalEvaluationProtocol,
    FinalModelDefinition,
    ProtocolModel,
    TestAccessAuthorization,
    authorize_test_access,
    load_authorized_test_samples,
    load_final_evaluation_protocol,
)
from medtext2kg.student.evaluation import evaluate_validation_predictions
from medtext2kg.student.inference import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_STUDENT_MODEL,
    _git_commit,
    _hardware_metadata,
    _revision,
    _version_metadata,
)
from medtext2kg.student.io import (
    atomic_write_json,
    bytes_sha256,
    file_sha256,
    stable_json,
)
from medtext2kg.student.kd_models import (
    OntologyIndexReference,
    StudentKDAdapterIdentity,
    StudentKDTokenizerIdentity,
)
from medtext2kg.student.models import (
    StudentEvaluationMetrics,
    StudentPrediction,
)
from medtext2kg.student.prediction_storage import StudentPredictionStore
from medtext2kg.training.kd_analysis import build_kd_tokenizer_identity

FinalModelLabel = Literal["A", "B", "C"]
FinalInputContract = Literal["medical_text_only", "medical_text_plus_ontology_context"]

DEFAULT_FINAL_TEST_OUTPUT_DIR = Path("data/student/experiments/r2_08/final_test")
DEFAULT_FINAL_TEST_INPUT = Path("data/processed/disease_diagnosis/test.jsonl")
FINAL_PAIRED_METRICS: tuple[PairedMetricName, ...] = (
    "parse_success",
    "ontology_valid",
    "entity_exact_match",
    "relation_exact_match",
    "semantic_exact_match",
)


class FinalTestError(RuntimeError):
    """The frozen final test cannot proceed without violating its protocol."""


class FinalTestPredictionEngine(Protocol):
    model: Any
    tokenizer: Any
    max_new_tokens: int
    final_prompt_version: str
    final_input_contract: str
    final_uses_ontology_retrieval: bool
    final_parser: str
    final_repair: bool

    def predict(self, sample: DatasetSample) -> StudentPrediction: ...


class FinalTestDatasetIdentity(ProtocolModel):
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sample_count: int = Field(gt=0)
    ordered_sample_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class FinalTestRuntimeContract(ProtocolModel):
    prompt_version: str = Field(min_length=1)
    input_contract: FinalInputContract
    base_model: Literal["Qwen/Qwen3-1.7B"] = DEFAULT_STUDENT_MODEL
    enable_thinking: Literal[False] = False
    do_sample: Literal[False] = False
    max_new_tokens: Literal[1536] = DEFAULT_MAX_NEW_TOKENS
    parser: Literal["strict_graph_ir"] = "strict_graph_ir"
    repair: Literal[False] = False


class FinalTestManifest(ProtocolModel):
    schema_version: Literal[1] = 1
    phase: Literal["r2_08_03_final_test"] = "r2_08_03_final_test"
    protocol_id: Literal["r2_08_final_evaluation_v1"]
    protocol_status: Literal["frozen"] = "frozen"
    model_label: FinalModelLabel
    terminology: str = Field(min_length=1)
    release_identity: str = Field(min_length=1)
    git_commit: str | None = None
    runtime_contract: FinalTestRuntimeContract
    requested_model_revision: str | None = None
    resolved_model_revision: str | None = None
    tokenizer: StudentKDTokenizerIdentity
    adapter: StudentKDAdapterIdentity
    runtime_dtype: str = Field(min_length=1)
    dataset: FinalTestDatasetIdentity
    ontology_index: OntologyIndexReference | None = None
    seed: int
    hardware: dict[str, Any]
    versions: dict[str, Any]
    prediction_output_path: str = Field(min_length=1)
    metrics_output_path: str = Field(min_length=1)
    total_input_samples: int = Field(gt=0)
    completed_count: int = Field(ge=0)
    remaining_count: int = Field(ge=0)
    resumed: bool = False
    skipped_existing_count: int = Field(default=0, ge=0)
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value

    @model_validator(mode="after")
    def validate_progress_and_retrieval(self) -> "FinalTestManifest":
        if self.dataset.sample_count != self.total_input_samples:
            raise ValueError("dataset sample_count must equal total_input_samples")
        if self.completed_count + self.remaining_count != self.total_input_samples:
            raise ValueError("completed_count + remaining_count must equal total_input_samples")
        if self.skipped_existing_count > self.completed_count:
            raise ValueError("skipped_existing_count cannot exceed completed_count")
        context_visible = self.runtime_contract.input_contract == (
            "medical_text_plus_ontology_context"
        )
        if context_visible != (self.ontology_index is not None):
            raise ValueError("ontology index presence must match the frozen input contract")
        return self


class FinalTestArtifactHashes(ProtocolModel):
    predictions_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    metrics_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class FrozenModelIdentitySummary(ProtocolModel):
    label: FinalModelLabel
    terminology: str = Field(min_length=1)
    release_identity: str = Field(min_length=1)
    base_model: Literal["Qwen/Qwen3-1.7B"]
    prompt_version: str = Field(min_length=1)
    input_contract: FinalInputContract
    training_dataset_version: str = Field(min_length=1)
    training_dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_target: str = Field(min_length=1)
    adapter: AdapterIdentity


class FinalPairedMetricResult(ProtocolModel):
    metric: PairedMetricName
    n: int = Field(gt=0)
    both_correct: int = Field(ge=0)
    left_only_correct: int = Field(ge=0)
    right_only_correct: int = Field(ge=0)
    both_wrong: int = Field(ge=0)
    left_accuracy: float = Field(ge=0, le=1)
    right_accuracy: float = Field(ge=0, le=1)
    absolute_accuracy_delta: float = Field(ge=-1, le=1)
    discordant_pair_count: int = Field(ge=0)
    exact_two_sided_mcnemar_p_value: float = Field(ge=0, le=1)
    no_discordant_pairs: bool

    @model_validator(mode="after")
    def validate_contingency(self) -> "FinalPairedMetricResult":
        total = (
            self.both_correct + self.left_only_correct + self.right_only_correct + self.both_wrong
        )
        if total != self.n:
            raise ValueError("paired contingency cells must sum to n")
        if self.discordant_pair_count != self.left_only_correct + self.right_only_correct:
            raise ValueError("discordant_pair_count does not match paired cells")
        if self.no_discordant_pairs != (self.discordant_pair_count == 0):
            raise ValueError("no_discordant_pairs does not match discordant_pair_count")
        return self


class FinalPairedAnalysis(ProtocolModel):
    comparison: Literal["A_vs_B", "B_vs_C", "A_vs_C"]
    left_model: FinalModelLabel
    right_model: FinalModelLabel
    interpretation: str = Field(min_length=1)
    causal_claim: Literal[False] = False
    metrics: list[FinalPairedMetricResult] = Field(min_length=5, max_length=5)

    @model_validator(mode="after")
    def validate_metric_order(self) -> "FinalPairedAnalysis":
        if tuple(item.metric for item in self.metrics) != FINAL_PAIRED_METRICS:
            raise ValueError("paired metric order differs from the frozen protocol")
        return self


class FinalRuntimeSummary(ProtocolModel):
    contract: FinalTestRuntimeContract
    requested_model_revision: str | None = None
    resolved_model_revision: str | None = None
    tokenizer: StudentKDTokenizerIdentity
    runtime_dtype: str = Field(min_length=1)
    seed: int
    hardware: dict[str, Any]
    versions: dict[str, Any]
    ontology_index: OntologyIndexReference | None = None


class FinalComparisonSummary(ProtocolModel):
    schema_version: Literal[1] = 1
    phase: Literal["r2_08_03_final_test"] = "r2_08_03_final_test"
    protocol_id: Literal["r2_08_final_evaluation_v1"]
    generated_at: datetime
    model_frozen_identities: dict[FinalModelLabel, FrozenModelIdentitySummary]
    test_dataset_identity: FinalTestDatasetIdentity
    per_model_metrics: dict[FinalModelLabel, StudentEvaluationMetrics]
    paired_comparisons: list[FinalPairedAnalysis] = Field(min_length=3, max_length=3)
    artifact_sha256: dict[FinalModelLabel, FinalTestArtifactHashes]
    runtime_generation_settings: dict[FinalModelLabel, FinalRuntimeSummary]

    @field_validator("generated_at")
    @classmethod
    def require_summary_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("generated_at must be timezone-aware")
        return value

    @model_validator(mode="after")
    def require_complete_abc(self) -> "FinalComparisonSummary":
        required = {"A", "B", "C"}
        for field in (
            "model_frozen_identities",
            "per_model_metrics",
            "artifact_sha256",
            "runtime_generation_settings",
        ):
            if set(getattr(self, field)) != required:
                raise ValueError(f"{field} must contain exactly A, B, and C")
        if [row.comparison for row in self.paired_comparisons] != [
            "A_vs_B",
            "B_vs_C",
            "A_vs_C",
        ]:
            raise ValueError("paired comparisons must appear in frozen order")
        return self


@dataclass(frozen=True)
class FinalTestContext:
    protocol: FinalEvaluationProtocol
    authorization: TestAccessAuthorization
    samples: tuple[DatasetSample, ...]
    dataset_identity: FinalTestDatasetIdentity


class AuthorizedFinalTestEngine:
    """Adapt an unchanged validation engine after explicit test authorization."""

    def __init__(
        self,
        engine: FinalTestPredictionEngine,
        authorization: TestAccessAuthorization,
    ) -> None:
        if authorization.protocol_id != FINAL_EVALUATION_PROTOCOL_ID:
            raise FinalTestError("Authorized test engine requires the frozen protocol")
        self._engine = engine
        self._authorization = authorization

    def predict(self, sample: DatasetSample) -> StudentPrediction:
        if self._authorization.protocol_id != FINAL_EVALUATION_PROTOCOL_ID:
            raise FinalTestError("Test authorization no longer matches the frozen protocol")
        if sample.split != "test":
            raise FinalTestError("Authorized final inference accepts test samples only")
        isolated = DatasetSample(
            id=sample.id,
            source="r2_08_authorized_final_test",
            text=sample.text,
            split="validation",
        )
        return self._engine.predict(isolated)


def final_test_artifact_paths(
    output_dir: str | Path,
    model_label: FinalModelLabel,
) -> tuple[Path, Path, Path]:
    prefix = f"model_{model_label.casefold()}"
    directory = Path(output_dir)
    return (
        directory / f"{prefix}_predictions.jsonl",
        directory / f"{prefix}_manifest.json",
        directory / f"{prefix}_metrics.json",
    )


def load_final_test_context(
    dataset_path: str | Path,
    *,
    allow_test: bool = False,
    protocol_id: str | None = None,
    protocol_path: str | Path,
) -> FinalTestContext:
    """Authorize before opening or hashing the requested final-test dataset path."""
    authorization = authorize_test_access(
        allow_test=allow_test,
        protocol_id=protocol_id,
        protocol_path=protocol_path,
    )
    protocol = load_final_evaluation_protocol(protocol_path)
    dataset_sha256_before_load = file_sha256(dataset_path)
    samples = tuple(
        load_authorized_test_samples(
            dataset_path,
            allow_test=allow_test,
            protocol_id=protocol_id,
            protocol_path=protocol_path,
        )
    )
    dataset_sha256_after_load = file_sha256(dataset_path)
    if dataset_sha256_before_load != dataset_sha256_after_load:
        raise FinalTestError("Final-test dataset changed while it was being loaded")
    _require_unique_sample_ids(samples)
    identity = FinalTestDatasetIdentity(
        path=str(Path(dataset_path).expanduser().resolve()),
        sha256=dataset_sha256_after_load,
        sample_count=len(samples),
        ordered_sample_ids_sha256=_ordered_ids_sha256(sample.id for sample in samples),
    )
    return FinalTestContext(protocol, authorization, samples, identity)


def verify_final_model_contract(
    model: FinalModelDefinition,
    runtime: FinalTestRuntimeContract,
    *,
    has_retrieval: bool,
) -> None:
    expected = FinalTestRuntimeContract(
        prompt_version=model.prompt_version,
        input_contract=model.input_contract,
        base_model=model.base_model,
        enable_thinking=model.generation.enable_thinking,
        do_sample=model.generation.do_sample,
        max_new_tokens=model.generation.max_new_tokens,
        parser=model.generation.parser,
        repair=model.generation.repair,
    )
    if runtime != expected:
        raise FinalTestError(
            f"Model {model.label} prompt/input/generation contract mismatch: "
            f"expected {stable_json(expected)}, received {stable_json(runtime)}"
        )
    expects_retrieval = model.input_contract == "medical_text_plus_ontology_context"
    if has_retrieval != expects_retrieval:
        raise FinalTestError(
            f"Model {model.label} retrieval presence does not match input contract "
            f"{model.input_contract}"
        )


def verify_frozen_adapter_identity(
    model: FinalModelDefinition,
    adapter_path: str | Path,
) -> StudentKDAdapterIdentity:
    path = Path(adapter_path).expanduser().resolve()
    config_path = path / "adapter_config.json"
    model_path = path / "adapter_model.safetensors"
    missing = [str(item) for item in (config_path, model_path) if not item.is_file()]
    if missing:
        raise FinalTestError(f"Model {model.label} adapter is missing files: {missing}")
    actual = StudentKDAdapterIdentity(
        path=str(path),
        adapter_config_sha256=file_sha256(config_path),
        adapter_model_sha256=file_sha256(model_path),
    )
    expected = model.adapter
    mismatches: list[str] = []
    if actual.adapter_config_sha256 != expected.adapter_config_sha256:
        mismatches.append("adapter_config_sha256")
    if actual.adapter_model_sha256 != expected.adapter_model_sha256:
        mismatches.append("adapter_model_sha256")
    if mismatches:
        raise FinalTestError(
            f"Model {model.label} frozen adapter SHA-256 mismatch: {', '.join(mismatches)}"
        )
    return actual


def run_final_test_model(
    context: FinalTestContext,
    *,
    model_label: FinalModelLabel,
    engine: FinalTestPredictionEngine,
    runtime_contract: FinalTestRuntimeContract,
    adapter_path: str | Path,
    output_path: str | Path,
    manifest_path: str | Path,
    metrics_path: str | Path,
    requested_model_revision: str | None = None,
    ontology_index: OntologyIndexReference | None = None,
    seed: int = 42,
    resume: bool = False,
    progress: Callable[[str], None] | None = None,
    timestamp: Callable[[], datetime] | None = None,
) -> tuple[list[StudentPrediction], FinalTestManifest, StudentEvaluationMetrics]:
    """Run one frozen model with per-sample atomic checkpoints and no output repair."""
    _validate_context(context)
    model = _protocol_model(context.protocol, model_label)
    has_retrieval = bool(getattr(engine, "final_uses_ontology_retrieval", False))
    verify_final_model_contract(model, runtime_contract, has_retrieval=has_retrieval)
    _verify_engine_contract(engine, runtime_contract)
    _verify_ontology_index(context.protocol, model_label, ontology_index)
    if engine.max_new_tokens != runtime_contract.max_new_tokens:
        raise FinalTestError(
            f"Model {model_label} engine max_new_tokens differs from its frozen contract"
        )
    adapter = verify_frozen_adapter_identity(model, adapter_path)
    samples = list(context.samples)
    _require_unique_sample_ids(samples)

    output = Path(output_path)
    manifest_output = Path(manifest_path)
    metrics_output = Path(metrics_path)
    existing_artifacts = [
        path for path in (output, manifest_output, metrics_output) if path.exists()
    ]
    if existing_artifacts and not resume:
        raise FinalTestError(
            "Final-test artifacts already exist; use --resume to preserve completed "
            f"predictions: {[str(path) for path in existing_artifacts]}"
        )
    if resume and output.exists() != manifest_output.exists():
        raise FinalTestError(
            "Resume requires prediction and manifest checkpoints to exist together"
        )
    if resume and metrics_output.exists() and not output.exists():
        raise FinalTestError("Resume found metrics without a prediction checkpoint")
    if resume and output.exists():
        _validate_resume_checkpoint_order(output, samples, model_label=model_label)
    output_existed = output.exists()
    store = StudentPredictionStore(output, (sample.id for sample in samples), resume=resume)
    skipped_existing_count = len(store)
    now = timestamp or (lambda: datetime.now(timezone.utc))
    created_at = now()
    manifest = _build_final_test_manifest(
        context=context,
        model=model,
        engine=engine,
        runtime_contract=runtime_contract,
        adapter=adapter,
        output_path=output,
        metrics_path=metrics_output,
        requested_model_revision=requested_model_revision,
        ontology_index=ontology_index,
        seed=seed,
        completed_count=len(store),
        resumed=resume,
        skipped_existing_count=skipped_existing_count,
        created_at=created_at,
    )
    if resume and output_existed:
        existing = load_final_test_manifest(manifest_output)
        _validate_final_test_resume(existing, manifest)
        created_at = existing.created_at
    else:
        store.reset()
    manifest = manifest.model_copy(update={"created_at": created_at})
    atomic_write_json(manifest_output, manifest)

    predictor = AuthorizedFinalTestEngine(engine, context.authorization)
    if resume and progress is not None:
        progress(
            f"Model {model_label} resume: existing={skipped_existing_count} "
            f"remaining={len(samples) - skipped_existing_count} total={len(samples)}"
        )
    for sample in samples:
        if store.contains(sample.id):
            continue
        prediction = predictor.predict(sample)
        if prediction.sample_id != sample.id:
            raise FinalTestError(
                f"Model {model_label} returned sample_id {prediction.sample_id!r} "
                f"for input {sample.id!r}"
            )
        store.checkpoint(prediction)
        manifest = manifest.model_copy(
            update={
                "completed_count": len(store),
                "remaining_count": len(samples) - len(store),
            }
        )
        atomic_write_json(manifest_output, manifest)
        if progress is not None:
            progress(
                f"Model {model_label} [{len(store)}/{len(samples)}] "
                f"{sample.id} {prediction.status.value} checkpointed"
            )

    predictions = store.ordered_predictions()
    validate_prediction_alignment(predictions, samples, model_label=model_label)
    metrics = _evaluate_authorized_final_predictions(predictions, samples)
    atomic_write_json(metrics_output, metrics)
    return predictions, manifest, metrics


def validate_prediction_alignment(
    predictions: Iterable[StudentPrediction],
    samples: Iterable[DatasetSample],
    *,
    model_label: str,
) -> None:
    prediction_rows = list(predictions)
    sample_rows = list(samples)
    expected = [sample.id for sample in sample_rows]
    actual = [prediction.sample_id for prediction in prediction_rows]
    sample_duplicates = _duplicates(expected)
    if sample_duplicates:
        raise FinalTestError(f"Canonical test IDs contain duplicates: {sample_duplicates[:5]}")
    prediction_duplicates = _duplicates(actual)
    if prediction_duplicates:
        raise FinalTestError(
            f"Model {model_label} has duplicate prediction IDs: {prediction_duplicates[:5]}"
        )
    expected_set = set(expected)
    actual_set = set(actual)
    unknown = sorted(actual_set - expected_set)
    missing = sorted(expected_set - actual_set)
    if unknown:
        raise FinalTestError(f"Model {model_label} has unknown prediction IDs: {unknown[:5]}")
    if missing:
        raise FinalTestError(f"Model {model_label} has missing prediction IDs: {missing[:5]}")
    if len(actual) != len(expected):
        raise FinalTestError(
            f"Model {model_label} prediction count differs from the canonical test count"
        )
    if actual != expected:
        raise FinalTestError(
            f"Model {model_label} prediction ID order differs from canonical test order"
        )


def validate_paired_prediction_orders(
    predictions_by_model: Mapping[FinalModelLabel, Sequence[StudentPrediction]],
) -> None:
    if set(predictions_by_model) != {"A", "B", "C"}:
        raise FinalTestError("Paired analysis requires predictions for exactly A, B, and C")
    orders = {
        label: [prediction.sample_id for prediction in predictions_by_model[label]]
        for label in ("A", "B", "C")
    }
    if orders["A"] != orders["B"] or orders["B"] != orders["C"]:
        raise FinalTestError("A/B/C prediction ID order mismatch")


def analyze_final_test(
    context: FinalTestContext,
    *,
    output_dir: str | Path = DEFAULT_FINAL_TEST_OUTPUT_DIR,
    summary_path: str | Path | None = None,
    timestamp: Callable[[], datetime] | None = None,
) -> FinalComparisonSummary:
    """Evaluate complete aligned A/B/C outputs and write the final comparison JSON."""
    _validate_context(context)
    directory = Path(output_dir)
    prediction_sets: dict[FinalModelLabel, list[StudentPrediction]] = {}
    manifests: dict[FinalModelLabel, FinalTestManifest] = {}
    metrics_by_model: dict[FinalModelLabel, StudentEvaluationMetrics] = {}
    outcomes_by_model: dict[FinalModelLabel, list[SampleMetricOutcome]] = {}
    artifact_hashes: dict[FinalModelLabel, FinalTestArtifactHashes] = {}

    for label in ("A", "B", "C"):
        prediction_path, manifest_path, metrics_path = final_test_artifact_paths(directory, label)
        predictions = _load_predictions(prediction_path)
        validate_prediction_alignment(predictions, context.samples, model_label=label)
        manifest = load_final_test_manifest(manifest_path)
        _validate_completed_manifest(
            manifest,
            context=context,
            model=_protocol_model(context.protocol, label),
            prediction_path=prediction_path,
            metrics_path=metrics_path,
        )
        outcomes = build_sample_metric_outcomes(predictions, context.samples)
        metrics = _evaluate_authorized_final_predictions(predictions, context.samples)
        atomic_write_json(metrics_path, metrics)
        prediction_sets[label] = predictions
        manifests[label] = manifest
        outcomes_by_model[label] = outcomes
        metrics_by_model[label] = metrics
        artifact_hashes[label] = FinalTestArtifactHashes(
            predictions_sha256=file_sha256(prediction_path),
            manifest_sha256=file_sha256(manifest_path),
            metrics_sha256=file_sha256(metrics_path),
        )

    validate_paired_prediction_orders(prediction_sets)
    paired = _build_all_paired_analyses(context.protocol, outcomes_by_model)
    models = {
        label: _frozen_model_summary(_protocol_model(context.protocol, label))
        for label in ("A", "B", "C")
    }
    runtime = {label: _runtime_summary(manifests[label]) for label in ("A", "B", "C")}
    now = timestamp or (lambda: datetime.now(timezone.utc))
    summary = FinalComparisonSummary(
        protocol_id=context.protocol.protocol_id,
        generated_at=now(),
        model_frozen_identities=models,
        test_dataset_identity=context.dataset_identity,
        per_model_metrics=metrics_by_model,
        paired_comparisons=paired,
        artifact_sha256=artifact_hashes,
        runtime_generation_settings=runtime,
    )
    output = Path(summary_path) if summary_path is not None else directory / "final_comparison.json"
    atomic_write_json(output, summary)
    return summary


def write_final_test_integrity_manifest(
    output_dir: str | Path = DEFAULT_FINAL_TEST_OUTPUT_DIR,
    *,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Hash final artifacts without reopening the canonical test dataset."""
    directory = Path(output_dir)
    paths: list[Path] = []
    for label in ("A", "B", "C"):
        paths.extend(final_test_artifact_paths(directory, label))
    paths.append(directory / "final_comparison.json")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FinalTestError(f"Final integrity check is missing artifacts: {missing}")
    payload: dict[str, Any] = {
        "schema_version": 1,
        "protocol_id": FINAL_EVALUATION_PROTOCOL_ID,
        "artifacts": {
            str(path.relative_to(directory)): file_sha256(path)
            for path in sorted(paths, key=lambda item: item.name)
        },
    }
    destination = (
        Path(output_path) if output_path is not None else directory / "artifact_integrity.json"
    )
    atomic_write_json(destination, payload)
    return payload


def load_final_test_manifest(path: str | Path) -> FinalTestManifest:
    manifest_path = Path(path)
    try:
        return FinalTestManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValidationError) as exc:
        raise FinalTestError(f"Unable to load final-test manifest {manifest_path}: {exc}") from exc


def _build_final_test_manifest(
    *,
    context: FinalTestContext,
    model: FinalModelDefinition,
    engine: FinalTestPredictionEngine,
    runtime_contract: FinalTestRuntimeContract,
    adapter: StudentKDAdapterIdentity,
    output_path: Path,
    metrics_path: Path,
    requested_model_revision: str | None,
    ontology_index: OntologyIndexReference | None,
    seed: int,
    completed_count: int,
    resumed: bool,
    skipped_existing_count: int,
    created_at: datetime,
) -> FinalTestManifest:
    return FinalTestManifest(
        protocol_id=context.protocol.protocol_id,
        model_label=model.label,
        terminology=model.terminology,
        release_identity=model.release_identity,
        git_commit=_git_commit(),
        runtime_contract=runtime_contract,
        requested_model_revision=requested_model_revision,
        resolved_model_revision=_revision(getattr(engine.model, "config", None)),
        tokenizer=build_kd_tokenizer_identity(
            engine.tokenizer,
            requested_model_name=model.base_model,
        ),
        adapter=adapter,
        runtime_dtype=str(getattr(engine, "runtime_dtype", "unknown")),
        dataset=context.dataset_identity,
        ontology_index=ontology_index,
        seed=seed,
        hardware=_hardware_metadata(),
        versions=_version_metadata(),
        prediction_output_path=str(output_path.expanduser().resolve()),
        metrics_output_path=str(metrics_path.expanduser().resolve()),
        total_input_samples=len(context.samples),
        completed_count=completed_count,
        remaining_count=len(context.samples) - completed_count,
        resumed=resumed,
        skipped_existing_count=skipped_existing_count,
        created_at=created_at,
    )


def _validate_final_test_resume(
    existing: FinalTestManifest,
    requested: FinalTestManifest,
) -> None:
    fields = (
        "protocol_id",
        "protocol_status",
        "model_label",
        "terminology",
        "release_identity",
        "runtime_contract",
        "requested_model_revision",
        "resolved_model_revision",
        "tokenizer",
        "adapter",
        "runtime_dtype",
        "dataset",
        "ontology_index",
        "seed",
        "prediction_output_path",
        "metrics_output_path",
        "total_input_samples",
    )
    mismatches = [
        field for field in fields if getattr(existing, field) != getattr(requested, field)
    ]
    if mismatches:
        raise FinalTestError(
            "Resume configuration is incompatible with the final-test manifest: "
            + ", ".join(mismatches)
        )


def _validate_completed_manifest(
    manifest: FinalTestManifest,
    *,
    context: FinalTestContext,
    model: FinalModelDefinition,
    prediction_path: Path,
    metrics_path: Path,
) -> None:
    if manifest.protocol_id != context.protocol.protocol_id:
        raise FinalTestError(f"Model {model.label} manifest protocol mismatch")
    if manifest.model_label != model.label:
        raise FinalTestError(f"Model {model.label} manifest label mismatch")
    if manifest.dataset != context.dataset_identity:
        raise FinalTestError(f"Model {model.label} manifest test dataset identity mismatch")
    if manifest.completed_count != len(context.samples) or manifest.remaining_count != 0:
        raise FinalTestError(f"Model {model.label} manifest is incomplete")
    if manifest.prediction_output_path != str(prediction_path.expanduser().resolve()):
        raise FinalTestError(f"Model {model.label} manifest prediction path mismatch")
    if manifest.metrics_output_path != str(metrics_path.expanduser().resolve()):
        raise FinalTestError(f"Model {model.label} manifest metrics path mismatch")
    verify_final_model_contract(
        model,
        manifest.runtime_contract,
        has_retrieval=manifest.ontology_index is not None,
    )
    _verify_ontology_index(context.protocol, model.label, manifest.ontology_index)
    expected_adapter = model.adapter
    if (
        manifest.adapter.adapter_config_sha256 != expected_adapter.adapter_config_sha256
        or manifest.adapter.adapter_model_sha256 != expected_adapter.adapter_model_sha256
    ):
        raise FinalTestError(f"Model {model.label} manifest adapter identity mismatch")


def _verify_ontology_index(
    protocol: FinalEvaluationProtocol,
    model_label: FinalModelLabel,
    ontology_index: OntologyIndexReference | None,
) -> None:
    if model_label != "C":
        if ontology_index is not None:
            raise FinalTestError(f"Model {model_label} must not receive an ontology index")
        return
    if ontology_index is None:
        raise FinalTestError("Model C requires the frozen ontology index")
    expected = protocol.ontology_index
    fields = (
        "metadata_sha256",
        "entities_index_sha256",
        "entities_document_sha256",
        "relations_index_sha256",
        "relations_document_sha256",
    )
    mismatches = [
        field for field in fields if getattr(ontology_index, field) != getattr(expected, field)
    ]
    if mismatches:
        raise FinalTestError(
            "Model C ontology index differs from the frozen protocol: " + ", ".join(mismatches)
        )


def _verify_engine_contract(
    engine: FinalTestPredictionEngine,
    runtime: FinalTestRuntimeContract,
) -> None:
    observed = {
        "prompt_version": getattr(engine, "final_prompt_version", None),
        "input_contract": getattr(engine, "final_input_contract", None),
        "parser": getattr(engine, "final_parser", None),
        "repair": getattr(engine, "final_repair", None),
    }
    expected = {
        "prompt_version": runtime.prompt_version,
        "input_contract": runtime.input_contract,
        "parser": runtime.parser,
        "repair": runtime.repair,
    }
    mismatches = [field for field in expected if observed[field] != expected[field]]
    if mismatches:
        raise FinalTestError(
            "Inference engine does not implement the frozen prompt/input/parser contract: "
            + ", ".join(mismatches)
        )


def _validate_resume_checkpoint_order(
    path: Path,
    samples: Sequence[DatasetSample],
    *,
    model_label: FinalModelLabel,
) -> None:
    predictions = _load_predictions(path)
    actual = [prediction.sample_id for prediction in predictions]
    duplicates = _duplicates(actual)
    if duplicates:
        raise FinalTestError(
            f"Model {model_label} resume checkpoint has duplicate IDs: {duplicates[:5]}"
        )
    expected_prefix = [sample.id for sample in samples[: len(actual)]]
    if actual != expected_prefix:
        raise FinalTestError(
            f"Model {model_label} resume checkpoint is not a canonical ordered prefix"
        )


def _build_all_paired_analyses(
    protocol: FinalEvaluationProtocol,
    outcomes: Mapping[FinalModelLabel, Sequence[SampleMetricOutcome]],
) -> list[FinalPairedAnalysis]:
    pair_labels: tuple[tuple[FinalModelLabel, FinalModelLabel], ...] = (
        ("A", "B"),
        ("B", "C"),
        ("A", "C"),
    )
    analyses: list[FinalPairedAnalysis] = []
    for (left, right), ablation in zip(pair_labels, protocol.ablations, strict=True):
        metrics: list[FinalPairedMetricResult] = []
        for metric in FINAL_PAIRED_METRICS:
            comparison = compare_paired_outcomes(
                outcomes[left],
                outcomes[right],
                first_model=left,
                second_model=right,
                metric=metric,
            )
            discordant = comparison.n01 + comparison.n10
            metrics.append(
                FinalPairedMetricResult(
                    metric=metric,
                    n=comparison.total_samples,
                    both_correct=comparison.both_correct,
                    left_only_correct=comparison.first_correct_second_wrong,
                    right_only_correct=comparison.first_wrong_second_correct,
                    both_wrong=comparison.both_wrong,
                    left_accuracy=comparison.first_accuracy,
                    right_accuracy=comparison.second_accuracy,
                    absolute_accuracy_delta=comparison.absolute_accuracy_difference,
                    discordant_pair_count=discordant,
                    exact_two_sided_mcnemar_p_value=comparison.exact_mcnemar_p_value,
                    no_discordant_pairs=discordant == 0,
                )
            )
        analyses.append(
            FinalPairedAnalysis(
                comparison=ablation.comparison,
                left_model=left,
                right_model=right,
                interpretation=ablation.interpretation,
                causal_claim=False,
                metrics=metrics,
            )
        )
    return analyses


def _frozen_model_summary(model: FinalModelDefinition) -> FrozenModelIdentitySummary:
    return FrozenModelIdentitySummary(
        label=model.label,
        terminology=model.terminology,
        release_identity=model.release_identity,
        base_model=model.base_model,
        prompt_version=model.prompt_version,
        input_contract=model.input_contract,
        training_dataset_version=model.training_dataset_version,
        training_dataset_sha256=model.training_dataset_sha256,
        training_target=model.training_target,
        adapter=model.adapter,
    )


def _runtime_summary(manifest: FinalTestManifest) -> FinalRuntimeSummary:
    return FinalRuntimeSummary(
        contract=manifest.runtime_contract,
        requested_model_revision=manifest.requested_model_revision,
        resolved_model_revision=manifest.resolved_model_revision,
        tokenizer=manifest.tokenizer,
        runtime_dtype=manifest.runtime_dtype,
        seed=manifest.seed,
        hardware=manifest.hardware,
        versions=manifest.versions,
        ontology_index=manifest.ontology_index,
    )


def _load_predictions(path: Path) -> list[StudentPrediction]:
    predictions: list[StudentPrediction] = []
    try:
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    predictions.append(StudentPrediction.model_validate_json(line))
                except ValidationError as exc:
                    raise FinalTestError(
                        f"Invalid final prediction at {path}:{line_number}: {exc}"
                    ) from exc
    except FinalTestError:
        raise
    except (OSError, UnicodeError) as exc:
        raise FinalTestError(f"Unable to load final predictions {path}: {exc}") from exc
    return predictions


def _evaluate_authorized_final_predictions(
    predictions: Iterable[StudentPrediction],
    samples: Iterable[DatasetSample],
) -> StudentEvaluationMetrics:
    """Reuse the frozen R2-06 evaluator after the final-test access guard passed."""
    evaluation_samples = [sample.model_copy(update={"split": "validation"}) for sample in samples]
    return evaluate_validation_predictions(predictions, evaluation_samples)


def _validate_context(context: FinalTestContext) -> None:
    if context.authorization.protocol_id != FINAL_EVALUATION_PROTOCOL_ID:
        raise FinalTestError("Final-test context lacks matching test authorization")
    if context.protocol.protocol_id != context.authorization.protocol_id:
        raise FinalTestError("Final-test protocol and authorization differ")
    if context.protocol.status != "frozen":
        raise FinalTestError("Final-test protocol is not frozen")
    if any(sample.split != "test" for sample in context.samples):
        raise FinalTestError("Final-test context contains a non-test sample")
    if context.dataset_identity.sample_count != len(context.samples):
        raise FinalTestError("Final-test dataset identity count differs from loaded samples")
    expected_digest = _ordered_ids_sha256(sample.id for sample in context.samples)
    if context.dataset_identity.ordered_sample_ids_sha256 != expected_digest:
        raise FinalTestError("Final-test dataset identity has a different canonical ID order")


def _protocol_model(
    protocol: FinalEvaluationProtocol,
    label: FinalModelLabel,
) -> FinalModelDefinition:
    return next(model for model in protocol.models if model.label == label)


def _require_unique_sample_ids(samples: Iterable[DatasetSample]) -> None:
    duplicates = _duplicates(sample.id for sample in samples)
    if duplicates:
        raise FinalEvaluationAnalysisError(
            f"Canonical final-test dataset has duplicate IDs: {duplicates[:5]}"
        )


def _duplicates(values: Iterable[str]) -> list[str]:
    return sorted(value for value, count in Counter(values).items() if count > 1)


def _ordered_ids_sha256(values: Iterable[str]) -> str:
    return bytes_sha256(stable_json(list(values)).encode("utf-8"))
