"""Fail-closed R3-06 Student validation inference and checkpoint selection.

R3 adapters have a different identity contract from the frozen R2 adapters.  This
module therefore reuses the R2 generation engines and prompt builders, while
keeping R3 adapter validation, manifests, and validation-only persistence separate.
"""

import json
import re
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from medtext2kg.datasets.loader import load_dataset_jsonl
from medtext2kg.datasets.models import DatasetSample
from medtext2kg.retrieval.models import OntologyContext
from medtext2kg.retrieval.r3_ablation import verify_index_identity
from medtext2kg.retrieval.r3_ablation_models import (
    INDEX_BUNDLE_SHA256,
    load_r3_retrieval_config,
)
from medtext2kg.retrieval.retriever import OntologyRetriever
from medtext2kg.student.evaluation import evaluate_validation_predictions
from medtext2kg.student.inference import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SEED,
    _git_commit,
    _hardware_metadata,
    _version_metadata,
    select_inference_runtime,
)
from medtext2kg.student.io import atomic_write_json, file_sha256
from medtext2kg.student.kd_inference import StudentKDInferenceEngine
from medtext2kg.student.kd_prompts import STUDENT_KD_PROMPT_VERSION, build_student_kd_messages
from medtext2kg.student.kd_text_only_inference import StudentKDTextOnlyInferenceEngine
from medtext2kg.student.kd_text_only_prompts import (
    STUDENT_KD_TEXT_ONLY_PROMPT_VERSION,
    build_student_kd_text_only_messages,
)
from medtext2kg.student.models import StudentEvaluationMetrics, StudentMessage, StudentPrediction
from medtext2kg.student.prediction_storage import StudentPredictionStore
from medtext2kg.student.r3_training_models import (
    R3_ROBUST_ONTOLOGY_AWARE_ID,
    R3_ROBUST_TEXT_ONLY_ID,
    R3TrainingConfig,
    R3ValidationMeasurement,
    R3ValidationPolicy,
    select_validation_checkpoint,
)

R3_REGIMES = {
    R3_ROBUST_TEXT_ONLY_ID: "robust_text_only_kd",
    R3_ROBUST_ONTOLOGY_AWARE_ID: "robust_ontology_aware_kd",
}
R3_REGIME_BY_NAME = {value: key for key, value in R3_REGIMES.items()}
R3_VALIDATION_SPLIT = "validation"
SEALED_TEST_FILENAME = "test.jsonl"
CHECKPOINT_PATTERN = re.compile(r"^checkpoint-(?P<step>[0-9]+)$", re.IGNORECASE)


class R3InferenceError(RuntimeError):
    """R3 inference cannot proceed without its frozen validation contract."""


class R3InferenceEngine(Protocol):
    """Minimal engine contract shared by the existing R2 generation engines."""

    def predict(self, sample: DatasetSample) -> StudentPrediction: ...


class R3AdapterIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = Field(min_length=1)
    adapter_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    adapter_model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    base_model: str = Field(min_length=1)
    checkpoint_step: int | None = Field(default=None, ge=0)


class R3InferenceManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    evaluation_id: str = Field(min_length=1)
    training_id: Literal[R3_ROBUST_TEXT_ONLY_ID, R3_ROBUST_ONTOLOGY_AWARE_ID]
    regime: Literal["robust_text_only_kd", "robust_ontology_aware_kd"]
    split: Literal["validation"] = "validation"
    test_split_accessed: Literal[False] = False
    adapter: R3AdapterIdentity
    base_model: str = Field(min_length=1)
    tokenizer: str = Field(min_length=1)
    prompt_version: Literal["student_kd_text_only_v1", "student_kd_v1"]
    retrieval_index_sha256: str | None = None
    validation_data_path: str = Field(min_length=1)
    validation_data_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prediction_output_path: str = Field(min_length=1)
    total_input_samples: int = Field(gt=0)
    completed_count: int = Field(ge=0)
    remaining_count: int = Field(ge=0)
    resumed: bool = False
    skipped_existing_count: int = Field(default=0, ge=0)
    generation_settings: dict[str, Any]
    seed: int
    hardware: dict[str, Any]
    versions: dict[str, Any]
    git_commit: str | None = None
    created_at: datetime

    @model_validator(mode="after")
    def validate_progress(self) -> "R3InferenceManifest":
        if self.completed_count + self.remaining_count != self.total_input_samples:
            raise ValueError("completed_count + remaining_count must equal total_input_samples")
        if self.skipped_existing_count > self.completed_count:
            raise ValueError("skipped_existing_count cannot exceed completed_count")
        return self


class R3ValidationRun(BaseModel):
    """Structured output from one R3 adapter validation run."""

    model_config = ConfigDict(extra="forbid")

    manifest: R3InferenceManifest
    metrics: StudentEvaluationMetrics
    predictions: list[StudentPrediction]


def load_r3_training_config(path: str | Path) -> R3TrainingConfig:
    """Load only one of the two known R3-06 training identities."""
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        config = R3TrainingConfig.model_validate(payload)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise R3InferenceError(f"Unable to load R3 training config {config_path}: {exc}") from exc
    if config.training_id not in R3_REGIMES:
        raise R3InferenceError(f"Unknown R3 training identity: {config.training_id}")
    try:
        for validation_dataset in config.validation_policy.validation_datasets:
            require_validation_dataset_path(validation_dataset)
    except R3InferenceError as exc:
        raise R3InferenceError("R3 training config declares a non-validation dataset") from exc
    return config


def regime_for_training_id(training_id: str) -> str:
    try:
        return R3_REGIMES[training_id]
    except KeyError as exc:
        raise R3InferenceError(f"Unknown R3 training identity: {training_id}") from exc


def validate_regime(config: R3TrainingConfig, regime: str | None) -> str:
    expected = regime_for_training_id(config.training_id)
    if regime is not None and regime != expected:
        raise R3InferenceError(
            f"R3 regime mismatch: training config requires {expected}, received {regime}"
        )
    if regime is not None and regime not in R3_REGIME_BY_NAME:
        raise R3InferenceError(f"Unknown R3 regime: {regime}")
    return expected


def require_validation_dataset_path(path: str | Path) -> Path:
    """Reject sealed-test paths before opening or parsing the requested file."""
    dataset_path = Path(path).expanduser()
    filename_tokens = set(re.split(r"[^a-z0-9]+", dataset_path.stem.casefold()))
    has_test_directory = any(part.casefold() == "test" for part in dataset_path.parts)
    if dataset_path.name.casefold() == SEALED_TEST_FILENAME or "test" in filename_tokens:
        raise R3InferenceError("R3 inference is restricted to validation data; test path rejected")
    if has_test_directory:
        raise R3InferenceError("R3 inference rejects dataset paths containing test data")
    return dataset_path


def load_validation_samples(path: str | Path) -> list[DatasetSample]:
    dataset_path = require_validation_dataset_path(path)
    try:
        samples = list(load_dataset_jsonl(dataset_path))
    except (OSError, UnicodeError, ValueError) as exc:
        raise R3InferenceError(f"Unable to load R3 validation data {dataset_path}: {exc}") from exc
    if not samples:
        raise R3InferenceError("R3 validation data must contain at least one sample")
    if any(sample.split != R3_VALIDATION_SPLIT for sample in samples):
        received = sorted({sample.split for sample in samples})
        raise R3InferenceError(
            f"R3 inference accepts validation samples only; received splits={received}"
        )
    if any(sample.gold_graph is None for sample in samples):
        raise R3InferenceError("R3 validation samples must include Gold GraphIR")
    return samples


def _adapter_model_file(adapter_path: Path) -> Path:
    for filename in ("adapter_model.safetensors", "adapter_model.bin"):
        candidate = adapter_path / filename
        if candidate.is_file():
            return candidate
    raise R3InferenceError(
        f"R3 adapter must contain adapter_model.safetensors or adapter_model.bin: {adapter_path}"
    )


def _checkpoint_step_from_path(adapter_path: Path) -> int | None:
    match = CHECKPOINT_PATTERN.fullmatch(adapter_path.name)
    return int(match.group("step")) if match else None


def validate_r3_adapter(
    config: R3TrainingConfig,
    adapter_path: str | Path,
    *,
    checkpoint_step: int | None = None,
    regime: str | None = None,
) -> R3AdapterIdentity:
    """Validate an R3 PEFT adapter without applying the R2 SHA guard."""
    validate_regime(config, regime)
    path = Path(adapter_path).expanduser().resolve()
    if not path.is_dir():
        raise R3InferenceError(f"R3 adapter path must be a directory: {path}")
    config_file = path / "adapter_config.json"
    if not config_file.is_file():
        raise R3InferenceError(f"R3 adapter is missing adapter_config.json: {path}")
    model_file = _adapter_model_file(path)
    try:
        adapter_payload = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise R3InferenceError(f"Malformed R3 adapter_config.json: {config_file}") from exc
    declared_base = adapter_payload.get("base_model_name_or_path")
    if not isinstance(declared_base, str) or not declared_base.strip():
        raise R3InferenceError("R3 adapter must declare base_model_name_or_path")
    if declared_base != config.base_model:
        raise R3InferenceError(
            "R3 adapter/base-model mismatch: "
            f"expected {config.base_model}, received {declared_base}"
        )
    declared_training_id = adapter_payload.get("r3_training_id")
    if declared_training_id is not None and declared_training_id != config.training_id:
        raise R3InferenceError(
            "R3 adapter/training identity mismatch: "
            f"expected {config.training_id}, received {declared_training_id}"
        )
    path_text = str(path).casefold()
    for known_training_id in R3_REGIMES:
        if known_training_id.casefold() in path_text and known_training_id != config.training_id:
            raise R3InferenceError(
                "R3 adapter/training identity mismatch: "
                f"path identifies {known_training_id}, config identifies {config.training_id}"
            )
    observed_step = _checkpoint_step_from_path(path)
    if checkpoint_step is not None:
        if checkpoint_step < 0:
            raise R3InferenceError("checkpoint_step must be non-negative")
        if observed_step != checkpoint_step:
            raise R3InferenceError(
                f"checkpoint_step {checkpoint_step} does not match adapter directory {path.name}"
            )
    manifest_candidates = tuple(
        directory / filename
        for directory in (path.parent, path.parent.parent)
        for filename in ("training_run_manifest.json", "r3_training_run_manifest.json")
    )
    for manifest_path in manifest_candidates:
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise R3InferenceError(f"Malformed R3 training manifest: {manifest_path}") from exc
        for key, expected in (
            ("training_id", config.training_id),
            ("base_model", config.base_model),
            ("tokenizer", config.tokenizer),
            ("prompt_id", config.prompt_id),
            ("target_contract_id", config.target_contract_id),
        ):
            if manifest.get(key) != expected:
                raise R3InferenceError(
                    f"R3 training manifest {key} mismatch: expected {expected!r}, "
                    f"received {manifest.get(key)!r}"
                )
        break
    return R3AdapterIdentity(
        path=str(path),
        adapter_config_sha256=file_sha256(config_file),
        adapter_model_sha256=file_sha256(model_file),
        base_model=config.base_model,
        checkpoint_step=checkpoint_step if checkpoint_step is not None else observed_step,
    )


def build_r3_model_visible_messages(
    sample: DatasetSample,
    *,
    regime: str,
    ontology_context: OntologyContext | None = None,
) -> list[StudentMessage]:
    """Build exactly the training prompt contract from medical text only."""
    if sample.split != R3_VALIDATION_SPLIT:
        raise R3InferenceError("R3 prompt construction is restricted to validation split")
    if regime == "robust_text_only_kd":
        return build_student_kd_text_only_messages(sample.text)
    if regime == "robust_ontology_aware_kd":
        if ontology_context is None:
            raise R3InferenceError("ontology-aware R3 prompts require frozen ontology context")
        return build_student_kd_messages(sample.text, ontology_context)
    raise R3InferenceError(f"Unknown R3 regime: {regime}")


def verify_r3_retrieval_index(index_dir: str | Path, config: R3TrainingConfig) -> str:
    """Verify and reuse the frozen R3 retrieval bundle without rebuilding it."""
    if config.training_id != R3_ROBUST_ONTOLOGY_AWARE_ID:
        raise R3InferenceError("Text-only R3 inference must not load an ontology index")
    try:
        policy = load_r3_retrieval_config().retrieval_index_policy
        bundle_hash = verify_index_identity(index_dir, policy)
    except Exception as exc:
        raise R3InferenceError(f"Frozen ontology index verification failed: {exc}") from exc
    expected = config.retrieval_index_sha256 or INDEX_BUNDLE_SHA256
    if bundle_hash != expected:
        raise R3InferenceError(
            f"R3 retrieval index SHA mismatch: expected {expected}, received {bundle_hash}"
        )
    return bundle_hash


def _load_model_and_tokenizer(
    config: R3TrainingConfig,
    adapter: R3AdapterIdentity,
) -> tuple[Any, Any, str]:
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise R3InferenceError(
            "Student inference dependencies are unavailable; install the student extra"
        ) from exc
    runtime = select_inference_runtime(torch)
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        config.base_model,
        device_map=runtime.device_map,
        dtype=runtime.dtype,
    )
    model = PeftModel.from_pretrained(model, adapter.path)
    model.eval()
    return model, tokenizer, runtime.dtype_name


def load_r3_inference_engine(
    config: R3TrainingConfig,
    adapter_path: str | Path,
    *,
    regime: str | None = None,
    checkpoint_step: int | None = None,
    ontology_index: str | Path = "data/processed/ontology_index",
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> tuple[R3InferenceEngine, R3AdapterIdentity, str | None]:
    """Load an R3 adapter using R3 identity checks and the existing R2 engines."""
    expected_regime = validate_regime(config, regime)
    if max_new_tokens != DEFAULT_MAX_NEW_TOKENS:
        raise R3InferenceError(
            "R3 validation preserves "
            f"max_new_tokens={DEFAULT_MAX_NEW_TOKENS}; received {max_new_tokens}"
        )
    adapter = validate_r3_adapter(
        config,
        adapter_path,
        checkpoint_step=checkpoint_step,
        regime=expected_regime,
    )
    index_hash: str | None = None
    if expected_regime == "robust_ontology_aware_kd":
        index_hash = verify_r3_retrieval_index(ontology_index, config)
    model, tokenizer, runtime_dtype = _load_model_and_tokenizer(config, adapter)
    if expected_regime == "robust_text_only_kd":
        engine = StudentKDTextOnlyInferenceEngine(
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            runtime_dtype=runtime_dtype,
        )
    else:
        retriever = OntologyRetriever.load(ontology_index)
        engine = StudentKDInferenceEngine(
            model=model,
            tokenizer=tokenizer,
            retriever=retriever,
            max_new_tokens=max_new_tokens,
            runtime_dtype=runtime_dtype,
        )
    return engine, adapter, index_hash


def _manifest_for_run(
    *,
    config: R3TrainingConfig,
    regime: str,
    adapter: R3AdapterIdentity,
    validation_path: Path,
    output_path: Path,
    total_count: int,
    completed_count: int,
    resumed: bool,
    skipped_existing_count: int,
    seed: int,
    index_hash: str | None,
    created_at: datetime,
) -> R3InferenceManifest:
    prompt_version = (
        STUDENT_KD_TEXT_ONLY_PROMPT_VERSION
        if regime == "robust_text_only_kd"
        else STUDENT_KD_PROMPT_VERSION
    )
    return R3InferenceManifest(
        evaluation_id=f"r3_06_{regime}_validation_v1",
        training_id=config.training_id,
        regime=regime,
        adapter=adapter,
        base_model=config.base_model,
        tokenizer=config.tokenizer,
        prompt_version=prompt_version,
        retrieval_index_sha256=index_hash,
        validation_data_path=str(validation_path),
        validation_data_sha256=file_sha256(validation_path),
        prediction_output_path=str(output_path),
        total_input_samples=total_count,
        completed_count=completed_count,
        remaining_count=total_count - completed_count,
        resumed=resumed,
        skipped_existing_count=skipped_existing_count,
        generation_settings={
            "do_sample": False,
            "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
            "enable_thinking": False,
        },
        seed=seed,
        hardware=_hardware_metadata(),
        versions=_version_metadata(),
        git_commit=_git_commit(),
        created_at=created_at,
    )


def run_r3_validation_inference(
    samples: Iterable[DatasetSample],
    *,
    engine: R3InferenceEngine,
    config: R3TrainingConfig,
    adapter_path: str | Path,
    output_path: str | Path,
    manifest_path: str | Path,
    validation_data_path: str | Path,
    regime: str | None = None,
    checkpoint_step: int | None = None,
    retrieval_index_sha256: str | None = None,
    seed: int = DEFAULT_SEED,
    resume: bool = False,
    progress: Callable[[str], None] | None = None,
    timestamp: Callable[[], datetime] | None = None,
) -> R3ValidationRun:
    """Run and checkpoint one complete validation-only R3 evaluation."""
    expected_regime = validate_regime(config, regime)
    source_samples = list(samples)
    if not source_samples or any(sample.split != R3_VALIDATION_SPLIT for sample in source_samples):
        raise R3InferenceError("R3 inference input must contain validation samples only")
    if any(sample.gold_graph is None for sample in source_samples):
        raise R3InferenceError("R3 validation samples must include Gold GraphIR")
    validation_path = require_validation_dataset_path(validation_data_path).resolve()
    output = Path(output_path)
    manifest_output = Path(manifest_path)
    adapter = validate_r3_adapter(
        config,
        adapter_path,
        checkpoint_step=checkpoint_step,
        regime=expected_regime,
    )
    output_existed = output.exists()
    store = StudentPredictionStore(output, (sample.id for sample in source_samples), resume=resume)
    skipped_existing_count = len(store)
    created_at = (timestamp or (lambda: datetime.now(timezone.utc)))()
    manifest = _manifest_for_run(
        config=config,
        regime=expected_regime,
        adapter=adapter,
        validation_path=validation_path,
        output_path=output,
        total_count=len(source_samples),
        completed_count=len(store),
        resumed=resume,
        skipped_existing_count=skipped_existing_count,
        seed=seed,
        index_hash=retrieval_index_sha256,
        created_at=created_at,
    )
    if resume and output_existed:
        if not manifest_output.is_file():
            raise R3InferenceError("R3 resume requires an existing inference manifest")
        try:
            existing = R3InferenceManifest.model_validate_json(
                manifest_output.read_text(encoding="utf-8")
            )
        except (OSError, UnicodeError, ValidationError) as exc:
            raise R3InferenceError("Malformed R3 inference manifest for resume") from exc
        fields = (
            "evaluation_id",
            "training_id",
            "regime",
            "split",
            "adapter",
            "validation_data_path",
            "validation_data_sha256",
            "prediction_output_path",
            "generation_settings",
            "seed",
        )
        mismatches = [
            field for field in fields if getattr(existing, field) != getattr(manifest, field)
        ]
        if mismatches:
            raise R3InferenceError(f"R3 resume identity mismatch: {mismatches}")
        created_at = existing.created_at
    else:
        store.reset()
    manifest = manifest.model_copy(
        update={
            "created_at": created_at,
            "completed_count": len(store),
            "remaining_count": len(source_samples) - len(store),
        }
    )
    atomic_write_json(manifest_output, manifest)
    for sample in source_samples:
        if store.contains(sample.id):
            continue
        prediction = engine.predict(sample)
        if prediction.sample_id != sample.id:
            raise R3InferenceError(
                f"Inference returned sample_id {prediction.sample_id!r} for input {sample.id!r}"
            )
        store.checkpoint(prediction)
        manifest = manifest.model_copy(
            update={
                "completed_count": len(store),
                "remaining_count": len(source_samples) - len(store),
            }
        )
        atomic_write_json(manifest_output, manifest)
        if progress is not None:
            progress(f"[{len(store)}/{len(source_samples)}] {sample.id} checkpointed")
    predictions = store.ordered_predictions()
    if len(predictions) != len(source_samples):
        raise R3InferenceError("R3 validation did not complete all requested samples")
    metrics = evaluate_validation_predictions(predictions, source_samples)
    return R3ValidationRun(manifest=manifest, metrics=metrics, predictions=predictions)


def write_metrics(path: str | Path, run: R3ValidationRun) -> None:
    atomic_write_json(
        path,
        {
            "evaluation_id": run.manifest.evaluation_id,
            "training_id": run.manifest.training_id,
            "regime": run.manifest.regime,
            "split": run.manifest.split,
            "test_split_accessed": run.manifest.test_split_accessed,
            "adapter": run.manifest.adapter.model_dump(mode="json"),
            "metrics": run.metrics.model_dump(mode="json"),
        },
    )


def make_checkpoint_measurement(
    run: R3ValidationRun,
    *,
    checkpoint_step: int,
    validation_dataset: str,
) -> R3ValidationMeasurement:
    return R3ValidationMeasurement(
        checkpoint_id=run.manifest.adapter.path,
        checkpoint_step=checkpoint_step,
        validation_dataset=validation_dataset,
        semantic_exact_match_rate=run.metrics.semantic_exact_match_rate,
        ontology_valid_rate=run.metrics.ontology_valid_rate,
    )


def build_selection_manifest(
    *,
    config: R3TrainingConfig,
    validation_dataset: str,
    measurements: Iterable[R3ValidationMeasurement],
    selected: R3ValidationMeasurement,
    save_total_limit: int = 3,
) -> dict[str, Any]:
    """Build the explicit retained-checkpoint-only selection record."""
    require_validation_dataset_path(validation_dataset)
    ordered = sorted(measurements, key=lambda item: item.checkpoint_step)
    policy = config.validation_policy
    regime = regime_for_training_id(config.training_id)
    return {
        "evaluation_id": f"r3_06_{regime}_retained_checkpoint_validation_v1",
        "training_id": config.training_id,
        "regime": regime,
        "split": R3_VALIDATION_SPLIT,
        "test_split_accessed": False,
        "selection_scope": {
            "type": "retained_checkpoints_only",
            "evaluated_checkpoint_steps": [item.checkpoint_step for item in ordered],
            "save_total_limit": save_total_limit,
            "limitation": (
                "Earlier checkpoints are unavailable; this is not every-save-checkpoint "
                "reconstruction."
            ),
        },
        "selection_policy": {
            "primary_metric": policy.primary_metric,
            "direction": policy.direction,
            "tie_break_metrics": list(policy.tie_break_metrics),
        },
        "validation_dataset": validation_dataset,
        "checkpoint_results": [item.model_dump(mode="json") for item in ordered],
        "selected_checkpoint": selected.model_dump(mode="json"),
    }


def select_r3_retained_checkpoint(
    measurements: Iterable[R3ValidationMeasurement],
    *,
    policy: R3ValidationPolicy,
) -> R3ValidationMeasurement:
    """Use the existing R3 policy rather than duplicating ranking semantics."""
    try:
        return select_validation_checkpoint(measurements, policy=policy)
    except ValueError as exc:
        raise R3InferenceError(str(exc)) from exc
