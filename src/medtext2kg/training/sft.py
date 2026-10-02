"""Config-driven target-only direct SFT with optional QLoRA."""

import math
import random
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
from medtext2kg.student.io import atomic_write_json, file_sha256
from medtext2kg.student.models import StudentTrainingManifest
from medtext2kg.student.prompts import STUDENT_SFT_PROMPT_VERSION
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
    )


def train_student_sft(
    *,
    config: StudentSFTExperimentConfig,
    config_path: str | Path,
    output_dir: str | Path,
    max_train_samples: int | None = None,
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
    set_training_seed(config.seed)
    model, tokenizer, dtype, matches = load_lora_model(config)
    examples = tokenize_training_records(
        selected,
        tokenizer,
        max_seq_length=config.training.max_seq_length,
    )
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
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
        save_strategy="epoch",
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
    result = trainer.train()
    metrics = dict(result.metrics)
    training_loss = metrics.get("train_loss")
    if not isinstance(training_loss, (int, float)) or not math.isfinite(training_loss):
        raise StudentSFTError("Training completed without a finite train_loss")

    adapter_path = output_path / "adapter"
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    atomic_write_json(output_path / "training_statistics.json", metrics)
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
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
    )
    atomic_write_json(output_path / "experiment_manifest.json", manifest)
    atomic_write_json(output_path / "resolved_config.json", config.model_dump(mode="json"))
    return metrics, manifest
