"""Target-only preprocessing and training for the R2-08 text-only KD ablation."""

import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from medtext2kg.student.inference import (
    _git_commit,
    _hardware_metadata,
    _revision,
    _version_metadata,
)
from medtext2kg.student.io import atomic_write_json, bytes_sha256, file_sha256, stable_json
from medtext2kg.student.kd_models import StudentKDNumericSummary, StudentKDParameterAudit
from medtext2kg.student.kd_text_only_models import (
    StudentKDTextOnlyLengthSummary,
    StudentKDTextOnlyPreprocessingAudit,
    StudentKDTextOnlyTrainingManifest,
    StudentKDTextOnlyTrainingRunManifest,
)
from medtext2kg.student.kd_text_only_prompts import STUDENT_KD_TEXT_ONLY_PROMPT_VERSION
from medtext2kg.student.models import StudentSFTRecord
from medtext2kg.student.parser import StudentOutputError, parse_student_graph
from medtext2kg.training.checkpoints import (
    CHECKPOINT_DIRECTORY_NAME,
    RUN_MANIFEST_FILENAME,
    TrainingCheckpoint,
    TrainingCheckpointError,
    discover_training_checkpoints,
)
from medtext2kg.training.dataset import (
    TokenizedStudentDataset,
    TokenizedStudentExample,
    select_training_records,
    tokenize_student_record,
)
from medtext2kg.training.kd_analysis import build_kd_tokenizer_identity
from medtext2kg.training.kd_text_only_config import StudentKDTextOnlyExperimentConfig
from medtext2kg.training.kd_text_only_dataset import (
    EXPECTED_TEXT_ONLY_KD_COUNT,
    FROZEN_R2_07_KD_SHA256,
    verify_prepared_student_kd_text_only_dataset,
)
from medtext2kg.training.kd_training import (
    EXPERIMENT_MANIFEST_FILENAME,
    PREPROCESSING_AUDIT_FILENAME,
    RESOLVED_CONFIG_FILENAME,
    TRAINING_STATISTICS_FILENAME,
    StudentKDTrainingError,
    expected_optimizer_steps,
    load_kd_lora_model,
)
from medtext2kg.training.lora import DTypeSelection
from medtext2kg.training.sft import TargetOnlyDataCollator, _run_trainer, set_training_seed

TEXT_ONLY_MAX_SEQ_LENGTH = 1152


@dataclass(frozen=True)
class StudentKDTextOnlyPreprocessingResult:
    examples: tuple[TokenizedStudentExample, ...]
    audit: StudentKDTextOnlyPreprocessingAudit


@dataclass(frozen=True)
class StudentKDTextOnlyResumeState:
    manifest: StudentKDTextOnlyTrainingRunManifest
    checkpoint: TrainingCheckpoint


def preprocess_student_kd_text_only_records(
    records: Sequence[StudentSFTRecord],
    tokenizer: Any,
    *,
    model_name: str,
    max_seq_length: int = TEXT_ONLY_MAX_SEQ_LENGTH,
) -> StudentKDTextOnlyPreprocessingResult:
    if max_seq_length != TEXT_ONLY_MAX_SEQ_LENGTH:
        raise StudentKDTrainingError(
            f"Text-only KD max_seq_length is frozen at {TEXT_ONLY_MAX_SEQ_LENGTH}"
        )
    if not records:
        raise StudentKDTrainingError("At least one text-only KD record is required")
    examples: list[TokenizedStudentExample] = []
    lengths: list[int] = []
    supervised: list[int] = []
    fractions: list[float] = []
    oversized: list[tuple[str, int]] = []
    for record in records:
        _validate_text_only_record(record)
        try:
            example = tokenize_student_record(record, tokenizer)
        except ValueError as exc:
            raise StudentKDTrainingError(str(exc)) from exc
        length = len(example.input_ids)
        if length > max_seq_length:
            oversized.append((record.sample_id, length))
            continue
        _validate_labels(example)
        count = sum(label != -100 for label in example.labels)
        if count <= 0:
            raise StudentKDTrainingError(f"Zero supervision for {record.sample_id!r}")
        examples.append(example)
        lengths.append(length)
        supervised.append(count)
        fractions.append(count / length)
    if oversized:
        raise StudentKDTrainingError(
            f"{len(oversized)}/{len(records)} text-only sequences exceed max_seq_length="
            f"{max_seq_length}; longest={max(length for _, length in oversized)}. "
            "No sequence was truncated or dropped."
        )
    audit = StudentKDTextOnlyPreprocessingAudit(
        tokenizer=build_kd_tokenizer_identity(tokenizer, requested_model_name=model_name),
        sample_count=len(examples),
        sequence_tokens=_length_summary(lengths),
        supervised_tokens=_numeric_summary(supervised),
        supervised_fraction=_numeric_summary(fractions),
    )
    return StudentKDTextOnlyPreprocessingResult(tuple(examples), audit)


def build_text_only_training_run_manifest(
    *,
    config: StudentKDTextOnlyExperimentConfig,
    config_path: str | Path,
    dataset_path: str | Path,
    dataset_manifest_path: str | Path,
    source_kd_dataset_sha256: str,
    sample_ids: list[str],
    max_train_samples: int | None,
    dtype: DTypeSelection,
    tokenizer: Any,
    output_dir: str | Path,
    resolved_model_revision: str | None,
    lora_module_matches: dict[str, int],
    parameters: StudentKDParameterAudit,
    preprocessing: StudentKDTextOnlyPreprocessingAudit,
    created_at: datetime | None = None,
) -> StudentKDTextOnlyTrainingRunManifest:
    training = config.training
    steps = expected_optimizer_steps(
        sample_count=len(sample_ids),
        per_device_train_batch_size=training.per_device_train_batch_size,
        gradient_accumulation_steps=training.gradient_accumulation_steps,
        num_train_epochs=training.num_train_epochs,
    )
    return StudentKDTextOnlyTrainingRunManifest(
        experiment_id=config.experiment_id,
        dataset_sha256=file_sha256(dataset_path),
        dataset_manifest_sha256=file_sha256(dataset_manifest_path),
        source_kd_dataset_sha256=source_kd_dataset_sha256,
        config_sha256=file_sha256(config_path),
        model_name=config.model.name_or_path,
        requested_model_revision=config.model.revision,
        resolved_model_revision=resolved_model_revision,
        tokenizer=build_kd_tokenizer_identity(
            tokenizer, requested_model_name=config.model.name_or_path
        ),
        seed=config.seed,
        sample_count=len(sample_ids),
        max_train_samples=max_train_samples,
        selected_sample_ids_sha256=bytes_sha256(stable_json(sample_ids).encode("utf-8")),
        training=training.model_dump(mode="json"),
        lora=config.lora.model_dump(mode="json"),
        quantization=config.quantization.model_dump(mode="json"),
        optimizer="paged_adamw_8bit",
        resolved_runtime_dtype=dtype.dtype_name,
        lora_module_matches=dict(sorted(lora_module_matches.items())),
        parameters=parameters,
        checkpoint_policy={
            "save_strategy": training.save_strategy,
            "save_steps": training.save_steps,
            "save_total_limit": training.save_total_limit,
        },
        expected_optimizer_steps=steps,
        output_directory=str(Path(output_dir).expanduser().resolve()),
        preprocessing=preprocessing,
        created_at=created_at or datetime.now(timezone.utc),
    )


def validate_text_only_resume_compatibility(
    existing: StudentKDTextOnlyTrainingRunManifest,
    requested: StudentKDTextOnlyTrainingRunManifest,
) -> None:
    existing_values = existing.model_dump(mode="json", exclude={"created_at"})
    requested_values = requested.model_dump(mode="json", exclude={"created_at"})
    mismatches = sorted(
        field for field, value in existing_values.items() if value != requested_values[field]
    )
    if mismatches:
        raise TrainingCheckpointError(
            "Resume configuration is incompatible with the existing text-only KD run: "
            + ", ".join(mismatches)
        )


def train_student_kd_text_only(
    *,
    config: StudentKDTextOnlyExperimentConfig,
    config_path: str | Path,
    output_dir: str | Path,
    max_train_samples: int | None = None,
    resume: bool = False,
    progress: Callable[[str], None] | None = print,
) -> tuple[dict[str, Any], StudentKDTextOnlyTrainingManifest]:
    try:
        from transformers import Trainer, TrainingArguments
    except ImportError as exc:
        raise StudentKDTrainingError("Install the student extra for training") from exc
    records, dataset_manifest = verify_prepared_student_kd_text_only_dataset(
        config.dataset.path, config.dataset.manifest_path
    )
    if len(records) != EXPECTED_TEXT_ONLY_KD_COUNT:
        raise StudentKDTrainingError(
            f"Official text-only KD training requires {EXPECTED_TEXT_ONLY_KD_COUNT} records"
        )
    if dataset_manifest.source_kd_dataset.sha256 != FROZEN_R2_07_KD_SHA256:
        raise StudentKDTrainingError("Text-only KD source identity is not frozen R2-07")
    selected = select_training_records(records, max_train_samples)
    output_path = Path(output_dir)
    resume_state = _prepare_resume(output_path, resume=resume)
    set_training_seed(config.seed)
    model, tokenizer, dtype, matches, parameters = load_kd_lora_model(config)  # type: ignore[arg-type]
    preprocessing = preprocess_student_kd_text_only_records(
        selected,
        tokenizer,
        model_name=config.model.name_or_path,
    )
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    run_manifest = build_text_only_training_run_manifest(
        config=config,
        config_path=config_path,
        dataset_path=config.dataset.path,
        dataset_manifest_path=config.dataset.manifest_path,
        source_kd_dataset_sha256=dataset_manifest.source_kd_dataset.sha256,
        sample_ids=[record.sample_id for record in selected],
        max_train_samples=max_train_samples,
        dtype=dtype,
        tokenizer=tokenizer,
        output_dir=output_path,
        resolved_model_revision=_revision(getattr(base_model, "config", None)),
        lora_module_matches=matches,
        parameters=parameters,
        preprocessing=preprocessing.audit,
    )
    output_path.mkdir(parents=True, exist_ok=True)
    if resume_state is None:
        atomic_write_json(output_path / RUN_MANIFEST_FILENAME, run_manifest)
        atomic_write_json(output_path / PREPROCESSING_AUDIT_FILENAME, preprocessing.audit)
        checkpoint = None
    else:
        validate_text_only_resume_compatibility(resume_state.manifest, run_manifest)
        checkpoint = resume_state.checkpoint
        if progress is not None:
            progress(f"Resuming from global_step={checkpoint.step}")
    training = config.training
    args = TrainingArguments(
        output_dir=str(output_path / CHECKPOINT_DIRECTORY_NAME),
        num_train_epochs=training.num_train_epochs,
        learning_rate=training.learning_rate,
        weight_decay=training.weight_decay,
        warmup_ratio=training.warmup_ratio,
        per_device_train_batch_size=training.per_device_train_batch_size,
        gradient_accumulation_steps=training.gradient_accumulation_steps,
        gradient_checkpointing=training.gradient_checkpointing,
        max_grad_norm=training.max_grad_norm,
        bf16=dtype.use_bf16,
        fp16=dtype.use_fp16,
        seed=config.seed,
        data_seed=config.seed,
        save_strategy=training.save_strategy,
        save_steps=training.save_steps,
        save_total_limit=training.save_total_limit,
        save_only_model=False,
        logging_steps=1,
        report_to=[],
        remove_unused_columns=False,
        optim=run_manifest.optimizer,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=TokenizedStudentDataset(preprocessing.examples),
        data_collator=TargetOnlyDataCollator(tokenizer),
    )
    result = _run_trainer(trainer, checkpoint)
    metrics = dict(result.metrics)
    loss = metrics.get("train_loss")
    if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss):
        raise StudentKDTrainingError("Training completed without finite train_loss")
    global_step = int(getattr(trainer.state, "global_step", -1))
    if global_step != run_manifest.expected_optimizer_steps:
        raise StudentKDTrainingError(
            f"Training ended at step {global_step}; expected "
            f"{run_manifest.expected_optimizer_steps}"
        )
    adapter_path = output_path / "adapter"
    model.save_pretrained(adapter_path, safe_serialization=True)
    tokenizer.save_pretrained(adapter_path)
    for filename in ("adapter_config.json", "adapter_model.safetensors"):
        if not (adapter_path / filename).is_file():
            raise StudentKDTrainingError(f"Final adapter is missing {filename}")
    metrics.update(
        {
            "global_step": global_step,
            "sample_count": len(selected),
            "expected_optimizer_steps": run_manifest.expected_optimizer_steps,
            "truncation_count": 0,
            "zero_supervision_count": 0,
            "resumed": checkpoint is not None,
            "resumed_from_checkpoint": str(checkpoint.path) if checkpoint else None,
        }
    )
    atomic_write_json(output_path / TRAINING_STATISTICS_FILENAME, metrics)
    manifest = StudentKDTextOnlyTrainingManifest(
        experiment_id=config.experiment_id,
        git_commit=_git_commit(),
        dataset_sha256=run_manifest.dataset_sha256,
        dataset_manifest_sha256=run_manifest.dataset_manifest_sha256,
        source_kd_dataset_sha256=FROZEN_R2_07_KD_SHA256,
        config_sha256=run_manifest.config_sha256,
        tokenizer=run_manifest.tokenizer,
        model_name=config.model.name_or_path,
        model_revision=run_manifest.resolved_model_revision,
        seed=config.seed,
        sample_count=len(selected),
        selected_sample_ids_sha256=run_manifest.selected_sample_ids_sha256,
        dtype=dtype.dtype_name,
        quantization=config.quantization.model_dump(mode="json"),
        lora=config.lora.model_dump(mode="json"),
        lora_module_matches=run_manifest.lora_module_matches,
        parameters=parameters,
        expected_optimizer_steps=run_manifest.expected_optimizer_steps,
        hardware=_hardware_metadata(),
        versions=_version_metadata(),
        adapter_path=str(adapter_path),
        run_manifest_path=str(output_path / RUN_MANIFEST_FILENAME),
        resumed=checkpoint is not None,
        resumed_from_checkpoint=str(checkpoint.path) if checkpoint else None,
        resumed_from_global_step=checkpoint.step if checkpoint else None,
        created_at=datetime.now(timezone.utc),
    )
    atomic_write_json(output_path / EXPERIMENT_MANIFEST_FILENAME, manifest)
    atomic_write_json(output_path / RESOLVED_CONFIG_FILENAME, config.model_dump(mode="json"))
    return metrics, manifest


def _prepare_resume(output_dir: Path, *, resume: bool) -> StudentKDTextOnlyResumeState | None:
    entries = tuple(output_dir.iterdir()) if output_dir.is_dir() else ()
    if output_dir.exists() and not output_dir.is_dir():
        raise TrainingCheckpointError(f"Training output is not a directory: {output_dir}")
    if not resume:
        if entries:
            raise TrainingCheckpointError(f"Training output is not empty: {output_dir}")
        return None
    if not entries:
        return None
    path = output_dir / RUN_MANIFEST_FILENAME
    try:
        manifest = StudentKDTextOnlyTrainingRunManifest.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise TrainingCheckpointError(f"Unable to load text-only run manifest: {exc}") from exc
    discovery = discover_training_checkpoints(
        output_dir,
        require_scaler=manifest.resolved_runtime_dtype == "float16",
    )
    if discovery.latest_complete is None:
        raise TrainingCheckpointError("Resume found no complete text-only KD checkpoint")
    return StudentKDTextOnlyResumeState(manifest, discovery.latest_complete)


def _validate_text_only_record(record: StudentSFTRecord) -> None:
    if record.prompt_version != STUDENT_KD_TEXT_ONLY_PROMPT_VERSION:
        raise StudentKDTrainingError(f"Unexpected text-only prompt for {record.sample_id!r}")
    if "Ontology schema context" in record.messages[1].content:
        raise StudentKDTrainingError(f"Ontology context leaked into {record.sample_id!r}")
    if record.sample_id in "\n".join(message.content for message in record.messages[:2]):
        raise StudentKDTrainingError(f"sample_id leaked into {record.sample_id!r}")
    try:
        graph = parse_student_graph(record.messages[2].content)
    except StudentOutputError as exc:
        raise StudentKDTrainingError(f"Malformed target for {record.sample_id!r}") from exc
    if graph.document_id is not None:
        raise StudentKDTrainingError(f"Target document_id is not null for {record.sample_id!r}")


def _validate_labels(example: TokenizedStudentExample) -> None:
    length = len(example.input_ids)
    if len(example.labels) != length or len(example.attention_mask) != length:
        raise StudentKDTrainingError(f"Malformed labels for {example.sample_id!r}")
    boundary = example.prompt_token_count
    if boundary <= 0 or boundary >= length:
        raise StudentKDTrainingError(f"Invalid target boundary for {example.sample_id!r}")
    if any(label != -100 for label in example.labels[:boundary]):
        raise StudentKDTrainingError(f"Prompt is supervised for {example.sample_id!r}")
    if example.labels[boundary:] != example.input_ids[boundary:]:
        raise StudentKDTrainingError(f"Target labels differ for {example.sample_id!r}")


def _length_summary(values: list[int]) -> StudentKDTextOnlyLengthSummary:
    ordered = sorted(values)
    return StudentKDTextOnlyLengthSummary(
        minimum=ordered[0],
        mean=statistics.fmean(ordered),
        p50=_percentile(ordered, 0.50),
        p95=_percentile(ordered, 0.95),
        p99=_percentile(ordered, 0.99),
        maximum=ordered[-1],
        count_over_1024=sum(value > 1024 for value in ordered),
        count_over_1152=sum(value > 1152 for value in ordered),
    )


def _numeric_summary(values: list[int] | list[float]) -> StudentKDNumericSummary:
    return StudentKDNumericSummary(
        minimum=float(min(values)),
        mean=statistics.fmean(values),
        maximum=float(max(values)),
    )


def _percentile(ordered: list[int], quantile: float) -> float:
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
