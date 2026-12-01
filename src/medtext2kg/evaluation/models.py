"""Public typed models for the R5-05-04 deterministic scoring harness."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from medtext2kg.evaluation.scoring import (
    AlignmentPair,
    EntityAlignment,
    EvaluationMetric,
    EvaluationReport,
    GraphPairScore,
    MetricCounts,
    MetricResult,
    MetricScore,
    MetricStatus,
    PairedInferenceResult,
    PredictionOutcome,
    RelationAlignment,
    SampleEvaluation,
)
from medtext2kg.schemas.graph import GraphIR


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ModelInputRecord(BaseModel):
    """Permitted model-visible sample representation for inference.

    Exposes ONLY sample identity, document identity, source text or authorized
    source reference, and inference configuration. NEVER contains Gold entities,
    relations, concept mappings, context annotations, evidence annotations,
    or adjudication metadata.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    source_text: str | None = None
    source_text_reference: str | None = None
    inference_config: dict[str, Any] = Field(default_factory=dict)


class EvaluationRunConfig(BaseModel):
    """Configuration and reproducible provenance for an evaluation run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(default_factory=lambda: f"run_{uuid.uuid4().hex[:12]}")
    model_name: str = Field(min_length=1)
    model_revision: str | None = None
    dataset_id: str = Field(min_length=1)
    dataset_version: str = "1.0.0"
    split: Literal["train", "validation", "test"] = "validation"
    eligibility: str = "ELIGIBLE_VALIDATION"
    prompt_version: str | None = None
    inference_config: dict[str, Any] = Field(default_factory=dict)
    allow_sealed: bool = False
    scenario: str | None = None
    stratum: str | None = None
    sample_ids: list[str] | None = None
    created_at: datetime = Field(default_factory=_utc_now)


class NormalizedPredictionRecord(BaseModel):
    """Record preserving raw and normalized model predictions or references."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1)
    outcome: PredictionOutcome
    raw_output: str | None = None
    raw_output_available: bool = False
    raw_reference: str | None = None
    normalized_graph: GraphIR | None = None
    normalized_reference: str | None = None
    generation_success: bool = True
    parse_success: bool = True
    ontology_valid: bool = True


class EvaluationErrorCase(BaseModel):
    """Machine-readable representation of an evaluation failure or discrepancy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1)
    error_category: Literal[
        "inference_failure",
        "entity_mismatch",
        "relation_mismatch",
        "context_mismatch",
        "grounding_mismatch",
        "ontology_invalid",
    ]
    outcome: PredictionOutcome
    description: str = Field(min_length=1)
    details: dict[str, Any] = Field(default_factory=dict)


class RunRecord(BaseModel):
    """Immutable archive record of an evaluation execution and its results."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1)
    config: EvaluationRunConfig
    report: EvaluationReport
    error_cases: list[EvaluationErrorCase] = Field(default_factory=list)
    predictions: list[NormalizedPredictionRecord] = Field(default_factory=list)
    executed_at: datetime = Field(default_factory=_utc_now)


__all__ = [
    "AlignmentPair",
    "EntityAlignment",
    "EvaluationErrorCase",
    "EvaluationMetric",
    "EvaluationReport",
    "EvaluationRunConfig",
    "GraphPairScore",
    "MetricCounts",
    "MetricResult",
    "MetricScore",
    "MetricStatus",
    "ModelInputRecord",
    "NormalizedPredictionRecord",
    "PairedInferenceResult",
    "PredictionOutcome",
    "RelationAlignment",
    "RunRecord",
    "SampleEvaluation",
]
