"""Typed configuration for the fixed R2-06 Qwen direct-SFT experiment."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from medtext2kg.student.prompts import STUDENT_SFT_PROMPT_VERSION


class TrainingConfigError(ValueError):
    """R2-06 training configuration is missing or invalid."""


class ExperimentModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name_or_path: str = Field(min_length=1)
    revision: str | None = None


class ExperimentPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal["student_sft_v1"]


class ExperimentDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    manifest_path: str = Field(min_length=1)


class TrainerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    num_train_epochs: float = Field(gt=0)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    warmup_ratio: float = Field(ge=0, lt=1)
    per_device_train_batch_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    max_seq_length: int = Field(gt=0)
    gradient_checkpointing: bool
    max_grad_norm: float = Field(gt=0)
    save_strategy: Literal["steps"]
    save_steps: int = Field(gt=0)
    save_total_limit: int = Field(ge=2)


class LoRASettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    r: int = Field(gt=0)
    alpha: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)
    target_modules: list[str] = Field(min_length=1)


class QuantizationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    bits: Literal[4]
    quant_type: Literal["nf4"]
    double_quant: bool
    compute_dtype: Literal["auto", "bf16", "fp16"]


class StudentSFTExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(min_length=1)
    model: ExperimentModel
    prompt: ExperimentPrompt
    dataset: ExperimentDataset
    seed: int
    training: TrainerSettings
    lora: LoRASettings
    quantization: QuantizationSettings

    @model_validator(mode="after")
    def enforce_r2_06_contract(self) -> "StudentSFTExperimentConfig":
        if self.prompt.version != STUDENT_SFT_PROMPT_VERSION:
            raise ValueError("R2-06 must use immutable student_sft_v1")
        return self


def load_student_sft_config(path: str | Path) -> StudentSFTExperimentConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return StudentSFTExperimentConfig.model_validate(payload)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise TrainingConfigError(
            f"Unable to load Student SFT config {config_path}: {exc}"
        ) from exc
