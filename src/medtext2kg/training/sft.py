"""Config-driven target-only direct SFT with optional QLoRA."""

import math
import random
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from medtext2kg.student.dataset import OFFICIAL_TRAIN_COUNT, verify_prepared_dataset
from medtext2kg.student.inference import (
    _git_commit,
    _hardware_metadata,
    _revision,
    _version_metadata,
)
from medtext2kg.student.io import atomic_write_json, bytes_sha256, file_sha256, stable_json
from medtext2kg.student.models import StudentTrainingManifest
from medtext2kg.student.prompts import STUDENT_SFT_PROMPT_VERSION
from medtext2kg.training.checkpoints import (
    RUN_MANIFEST_FILENAME,
    TrainingCheckpoint,
    TrainingRunManifest,
    prepare_training_resume,
    validate_training_run_compatibility,
    write_training_run_manifest,
)
from medtext2kg.training.config import StudentSFTExperimentConfig
from medtext2kg.training.dataset import (
    TokenizedStudentDataset,
    select_training_records,
    tokenize_training_records,
)
from medtext2kg.training.lora import DTypeSelection, load_lora_model


class StudentSFTError(RuntimeError):
    """Direct SFT failed before producing a complete adapter artifact."""


class TargetOnlyDataCollator:
    """Pad inputs while keeping every prompt and padding label at -100."""

    def __init__(self, tokenizer: Any) -> None:
        self.pad_token_id = tokenizer.pad_token_id
        if self.pad_token_id is None:
            raise StudentSFTError("Tokenizer requires a pad token before training")

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        try:
            import torch
        except ImportError as exc:
            raise StudentSFTError("torch is required to collate Student training batches") from exc
        max_length = max(len(feature["input_ids"]) for feature in features)
        input_ids = []
        attention_masks = []
        labels = []
        for feature in features:
            padding = max_length - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [self.pad_token_id] * padding)
            attention_masks.append(feature["attention_mask"] + [0] * padding)
            labels.append(feature["labels"] + [-100] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def set_training_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def build_training_manifest(
    *,
    config: StudentSFTExperimentConfig,
    config_path: str | Path,
    dataset_path: str | Path,
    sample_ids: list[str],
    dtype: DTypeSelection,
    lora_module_matches: dict[str, int],
    adapter_path: str | Path,
    model_revision: str | None = None,
    tokenizer_revision: str | None = None,
    resumed_from: TrainingCheckpoint | None = None,
    created_at: datetime | None = None,
) -> StudentTrainingManifest:
    return StudentTrainingManifest(
        experiment_id=config.experiment_id,
        git_commit=_git_commit(),
        model_name=config.model.name_or_path,
        model_revision=model_revision or config.model.revision,
        tokenizer_revision=tokenizer_revision,
        prompt_version=STUDENT_SFT_PROMPT_VERSION,
        dataset_sha256=file_sha256(dataset_path),
        config_sha256=file_sha256(config_path),
        sample_count=len(sample_ids),
        sample_ids=sample_ids,
        seed=config.seed,
        max_seq_length=config.training.max_seq_length,
        dtype=dtype.dtype_name,
        quantization=config.quantization.model_dump(mode="json"),
        lora=config.lora.model_dump(mode="json"),
        lora_module_matches=dict(sorted(lora_module_matches.items())),
        hardware=_hardware_metadata(),
        versions=_version_metadata(),
        adapter_path=str(adapter_path),
        created_at=created_at or datetime.now(timezone.utc),
        resumed=resumed_from is not None,
        resumed_from_checkpoint=(
            str(resumed_from.path.resolve()) if resumed_from is not None else None
        ),
        resumed_from_global_step=resumed_from.step if resumed_from is not None else None,
        checkpoint_save_steps=config.training.save_steps,
        checkpoint_save_total_limit=config.training.save_total_limit,
    )


def build_training_run_manifest(
    *,
    config: StudentSFTExperimentConfig,
    config_path: str | Path,
    dataset_path: str | Path,
    sample_ids: list[str],
    max_train_samples: int | None,
    dtype: DTypeSelection,
    output_dir: str | Path,
    resolved_model_revision: str | None,
    tokenizer_revision: str | None,
    created_at: datetime | None = None,
) -> TrainingRunManifest:
    """Build immutable resume identity without storing training text or targets."""
    training = config.training
    quantization = config.quantization
    return TrainingRunManifest(
        experiment_id=config.experiment_id,
        model_name=config.model.name_or_path,
        requested_model_revision=config.model.revision,
        resolved_model_revision=resolved_model_revision,
        tokenizer_revision=tokenizer_revision,
        prompt_version=STUDENT_SFT_PROMPT_VERSION,
        dataset_sha256=file_sha256(dataset_path),
        config_sha256=file_sha256(config_path),
        selected_sample_ids_sha256=bytes_sha256(stable_json(sample_ids).encode("utf-8")),
        seed=config.seed,
        sample_count=len(sample_ids),
        max_train_samples=max_train_samples,
        max_seq_length=training.max_seq_length,
        num_train_epochs=training.num_train_epochs,
        learning_rate=training.learning_rate,
        weight_decay=training.weight_decay,
        warmup_ratio=training.warmup_ratio,
        per_device_train_batch_size=training.per_device_train_batch_size,
        gradient_accumulation_steps=training.gradient_accumulation_steps,
        gradient_checkpointing=training.gradient_checkpointing,
        max_grad_norm=training.max_grad_norm,
        optimizer="paged_adamw_8bit" if quantization.enabled else "adamw_torch",
        lora_r=config.lora.r,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        lora_target_modules=config.lora.target_modules,
        quantization_enabled=quantization.enabled,
        quantization_bits=quantization.bits,
        quantization_type=quantization.quant_type,
        double_quant=quantization.double_quant,
        compute_dtype_policy=quantization.compute_dtype,
        resolved_runtime_dtype=dtype.dtype_name,
        output_directory=str(Path(output_dir).expanduser().resolve()),
        checkpoint_save_strategy=training.save_strategy,
        checkpoint_save_steps=training.save_steps,
        checkpoint_save_total_limit=training.save_total_limit,
        created_at=created_at or datetime.now(timezone.utc),
    )


def train_student_sft(
    *,
    config: StudentSFTExperimentConfig,
    config_path: str | Path,
    output_dir: str | Path,
    max_train_samples: int | None = None,
    resume: bool = False,
    progress: Callable[[str], None] | None = print,
) -> tuple[dict[str, Any], StudentTrainingManifest]:
    """Run fixed direct SFT and save only the PEFT adapter by default."""
    try:
        from transformers import Trainer, TrainingArguments
    except ImportError as exc:
        raise StudentSFTError(
            "Student training dependencies are unavailable; install the student extra"
        ) from exc

    records, dataset_manifest = verify_prepared_dataset(
        config.dataset.path,
        config.dataset.manifest_path,
    )
    if dataset_manifest.dataset_count != OFFICIAL_TRAIN_COUNT:
        raise StudentSFTError(
            f"Official R2-06 training requires {OFFICIAL_TRAIN_COUNT} prepared records; "
            f"received {dataset_manifest.dataset_count}"
        )
    if dataset_manifest.prompt_version != config.prompt.version:
        raise StudentSFTError("Dataset and training config prompt versions differ")
    selected = select_training_records(records, max_train_samples)
    output_path = Path(output_dir)
    if progress is not None:
        progress(
            f"Checkpoint policy: every {config.training.save_steps} optimizer steps; "
            f"keeping {config.training.save_total_limit} checkpoints"
        )
    try:
        resume_state = prepare_training_resume(
            output_path,
            resume=resume,
            progress=progress,
        )
    except RuntimeError as exc:
        raise StudentSFTError(str(exc)) from exc
    set_training_seed(config.seed)
    model, tokenizer, dtype, matches = load_lora_model(config)
    examples = tokenize_training_records(
        selected,
        tokenizer,
        max_seq_length=config.training.max_seq_length,
    )
    output_path.mkdir(parents=True, exist_ok=True)
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    run_manifest = build_training_run_manifest(
        config=config,
        config_path=config_path,
        dataset_path=config.dataset.path,
        sample_ids=[record.sample_id for record in selected],
        max_train_samples=max_train_samples,
        dtype=dtype,
        output_dir=output_path,
        resolved_model_revision=_revision(getattr(base_model, "config", None)),
        tokenizer_revision=_revision(tokenizer),
    )
    if resume_state is None:
        write_training_run_manifest(output_path / RUN_MANIFEST_FILENAME, run_manifest)
        resume_checkpoint = None
    else:
        try:
            validate_training_run_compatibility(resume_state.manifest, run_manifest)
        except RuntimeError as exc:
            raise StudentSFTError(str(exc)) from exc
        resume_checkpoint = resume_state.checkpoint
        if progress is not None:
            progress(f"Resuming from global_step={resume_checkpoint.step}")
            progress("Remaining training will continue using restored Trainer state")

    training_arguments = TrainingArguments(
        output_dir=str(output_path / "checkpoints"),
        num_train_epochs=config.training.num_train_epochs,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        warmup_ratio=config.training.warmup_ratio,
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        gradient_checkpointing=config.training.gradient_checkpointing,
        max_grad_norm=config.training.max_grad_norm,
        bf16=dtype.use_bf16,
        fp16=dtype.use_fp16,
        seed=config.seed,
        data_seed=config.seed,
        save_strategy=config.training.save_strategy,
        save_steps=config.training.save_steps,
        save_total_limit=config.training.save_total_limit,
        save_only_model=False,
        logging_steps=1,
        report_to=[],
        remove_unused_columns=False,
        optim="paged_adamw_8bit" if config.quantization.enabled else "adamw_torch",
    )
    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=TokenizedStudentDataset(examples),
        data_collator=TargetOnlyDataCollator(tokenizer),
    )
    result = _run_trainer(trainer, resume_checkpoint)
    metrics = dict(result.metrics)
    training_loss = metrics.get("train_loss")
    if not isinstance(training_loss, (int, float)) or not math.isfinite(training_loss):
        raise StudentSFTError("Training completed without a finite train_loss")

    adapter_path = output_path / "adapter"
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    atomic_write_json(output_path / "training_statistics.json", metrics)
    manifest = build_training_manifest(
        config=config,
        config_path=config_path,
        dataset_path=config.dataset.path,
        sample_ids=[record.sample_id for record in selected],
        dtype=dtype,
        lora_module_matches=matches,
        adapter_path=adapter_path,
        model_revision=_revision(getattr(base_model, "config", None)),
        tokenizer_revision=_revision(tokenizer),
        resumed_from=resume_checkpoint,
    )
    atomic_write_json(output_path / "experiment_manifest.json", manifest)
    atomic_write_json(output_path / "resolved_config.json", config.model_dump(mode="json"))
    return metrics, manifest


def _run_trainer(trainer: Any, checkpoint: TrainingCheckpoint | None) -> Any:
    """Use Trainer's native restoration path and its deterministic data skipping."""
    if checkpoint is None:
        return trainer.train()
    return trainer.train(resume_from_checkpoint=str(checkpoint.path))
