"""Frozen configuration contract for the R2-08 text-only KD ablation."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from medtext2kg.student.kd_text_only_prompts import STUDENT_KD_TEXT_ONLY_PROMPT_VERSION
from medtext2kg.training.config import (
    ExperimentDataset,
    ExperimentModel,
    LoRASettings,
    QuantizationSettings,
    TrainerSettings,
)

_LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
_DATASET_SUFFIX = "data/student/disease_diagnosis/student_kd_text_only_v1/train.jsonl"
_MANIFEST_SUFFIX = "data/student/disease_diagnosis/student_kd_text_only_v1/manifest.json"


class StudentKDTextOnlyConfigError(ValueError):
    """Text-only KD experiment configuration is invalid."""


class StudentKDTextOnlyPromptConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal["student_kd_text_only_v1"]


class StudentKDTextOnlyExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(min_length=1)
    model: ExperimentModel
    prompt: StudentKDTextOnlyPromptConfig
    dataset: ExperimentDataset
    seed: int
    training: TrainerSettings
    lora: LoRASettings
    quantization: QuantizationSettings

    @model_validator(mode="after")
    def enforce_ablation_fairness(self) -> "StudentKDTextOnlyExperimentConfig":
        if self.prompt.version != STUDENT_KD_TEXT_ONLY_PROMPT_VERSION:
            raise ValueError("Text-only KD must use immutable student_kd_text_only_v1")
        expected = {
            "model.name_or_path": (self.model.name_or_path, "Qwen/Qwen3-1.7B"),
            "seed": (self.seed, 42),
            "training.num_train_epochs": (self.training.num_train_epochs, 3.0),
            "training.learning_rate": (self.training.learning_rate, 2e-4),
            "training.weight_decay": (self.training.weight_decay, 0.01),
            "training.warmup_ratio": (self.training.warmup_ratio, 0.05),
            "training.per_device_train_batch_size": (
                self.training.per_device_train_batch_size,
                2,
            ),
            "training.gradient_accumulation_steps": (
                self.training.gradient_accumulation_steps,
                8,
            ),
            "training.max_seq_length": (self.training.max_seq_length, 1152),
            "training.gradient_checkpointing": (self.training.gradient_checkpointing, True),
            "training.max_grad_norm": (self.training.max_grad_norm, 1.0),
            "training.save_strategy": (self.training.save_strategy, "steps"),
            "training.save_steps": (self.training.save_steps, 10),
            "training.save_total_limit": (self.training.save_total_limit, 3),
            "lora.r": (self.lora.r, 16),
            "lora.alpha": (self.lora.alpha, 32),
            "lora.dropout": (self.lora.dropout, 0.05),
            "lora.target_modules": (self.lora.target_modules, _LORA_TARGETS),
            "quantization.enabled": (self.quantization.enabled, True),
            "quantization.bits": (self.quantization.bits, 4),
            "quantization.quant_type": (self.quantization.quant_type, "nf4"),
            "quantization.double_quant": (self.quantization.double_quant, True),
            "quantization.compute_dtype": (self.quantization.compute_dtype, "auto"),
        }
        mismatches = [
            f"{field} must be {required!r}, received {actual!r}"
            for field, (actual, required) in expected.items()
            if actual != required
        ]
        if not self.dataset.path.replace("\\", "/").endswith(_DATASET_SUFFIX):
            mismatches.append(f"dataset.path must identify {_DATASET_SUFFIX}")
        if not self.dataset.manifest_path.replace("\\", "/").endswith(_MANIFEST_SUFFIX):
            mismatches.append(f"dataset.manifest_path must identify {_MANIFEST_SUFFIX}")
        if mismatches:
            raise ValueError("Text-only KD fairness contract mismatch: " + "; ".join(mismatches))
        return self


def load_student_kd_text_only_config(
    path: str | Path,
) -> StudentKDTextOnlyExperimentConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return StudentKDTextOnlyExperimentConfig.model_validate(payload)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise StudentKDTextOnlyConfigError(
            f"Unable to load text-only KD config {config_path}: {exc}"
        ) from exc
