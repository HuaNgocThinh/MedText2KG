"""Typed configuration for the R2-07 ontology-aware Student KD experiment."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from medtext2kg.student.kd_prompts import STUDENT_KD_PROMPT_VERSION
from medtext2kg.training.config import (
    ExperimentDataset,
    ExperimentModel,
    LoRASettings,
    QuantizationSettings,
    TrainerSettings,
)


class StudentKDConfigError(ValueError):
    """R2-07 training configuration is missing or invalid."""


class StudentKDExperimentPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal["student_kd_v1"]


class StudentKDExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(min_length=1)
    model: ExperimentModel
    prompt: StudentKDExperimentPrompt
    dataset: ExperimentDataset
    seed: int
    training: TrainerSettings
    lora: LoRASettings
    quantization: QuantizationSettings

    @model_validator(mode="after")
    def enforce_r2_07_contract(self) -> "StudentKDExperimentConfig":
        if self.prompt.version != STUDENT_KD_PROMPT_VERSION:
            raise ValueError("R2-07 must use immutable student_kd_v1")
        return self


def load_student_kd_config(path: str | Path) -> StudentKDExperimentConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return StudentKDExperimentConfig.model_validate(payload)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise StudentKDConfigError(
            f"Unable to load Student KD config {config_path}: {exc}"
        ) from exc
