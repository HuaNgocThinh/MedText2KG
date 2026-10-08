"""Typed R2-08 final-evaluation protocol and default-closed test guard."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from medtext2kg.datasets.loader import load_dataset_jsonl
from medtext2kg.datasets.models import DatasetSample

FINAL_EVALUATION_PROTOCOL_ID = "r2_08_final_evaluation_v1"
DEFAULT_FINAL_EVALUATION_PROTOCOL = Path("configs/experiments/r2_08_final_evaluation_v1.yaml")

MetricName = Literal[
    "generation_success",
    "parse_success",
    "ontology_valid",
    "entity_exact_match",
    "relation_exact_match",
    "semantic_exact_match",
]


class FinalEvaluationProtocolError(ValueError):
    """The frozen final-evaluation protocol is absent or invalid."""


class SealedTestAccessError(PermissionError):
    """The sealed test split was requested without explicit authorization."""


class ProtocolModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AdapterIdentity(ProtocolModel):
    identifier: str = Field(min_length=1)
    status: Literal["frozen", "frozen_checksums_pending", "pending_training"]
    adapter_config_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    adapter_model_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def require_known_frozen_checksums(self) -> Self:
        checksums = (self.adapter_config_sha256, self.adapter_model_sha256)
        if self.status == "frozen" and any(value is None for value in checksums):
            raise ValueError("frozen adapters require both SHA-256 identities")
        if self.status != "frozen" and any(value is not None for value in checksums):
            raise ValueError("only checksum-complete frozen adapters may contain SHA-256 values")
        return self


class GenerationContract(ProtocolModel):
    enable_thinking: Literal[False]
    do_sample: Literal[False]
    max_new_tokens: Literal[1536]
    parser: Literal["strict_graph_ir"]
    repair: Literal[False]


class FinalModelDefinition(ProtocolModel):
    label: Literal["A", "B", "C"]
    terminology: Literal[
        "Direct SFT",
        "Text-only response-level KD",
        "Ontology-aware response-level KD",
    ]
    release_identity: str = Field(min_length=1)
    base_model: Literal["Qwen/Qwen3-1.7B"]
    adapter: AdapterIdentity
    training_dataset_version: Literal["student_sft_v1", "student_kd_text_only_v1", "student_kd_v1"]
    training_dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt_version: Literal["student_sft_v1", "student_kd_text_only_v1", "student_kd_v1"]
    input_contract: Literal["medical_text_only", "medical_text_plus_ontology_context"]
    training_target: Literal[
        "accepted_teacher_final_output_document_id_null",
        "frozen_r2_06_target_contract",
    ]
    ontology_context_visible: bool
    generation: GenerationContract


class MetricDefinition(ProtocolModel):
    name: MetricName
    definition: str = Field(min_length=1)


class FrozenOntologyIndex(ProtocolModel):
    retrieval_input: Literal["dataset_sample_text_only"]
    metadata_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    entities_index_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    entities_document_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    relations_index_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    relations_document_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class EvaluatorPolicy(ProtocolModel):
    implementation: Literal["medtext2kg.student.evaluation.evaluate_validation_predictions"]
    semantic_comparator: Literal["medtext2kg.distillation.semantic.compare_graphs"]
    fuzzy_matching: Literal[False]
    llm_judge: Literal[False]


class ValidatorPolicy(ProtocolModel):
    implementation: Literal["medtext2kg.validation.ontology_validator.OntologyValidator"]
    ontology_path: Literal["configs/ontology.yaml"]
    invalid_output_is_correct: Literal[False]


class TestSplitPolicy(ProtocolModel):
    split: Literal["test"]
    allow_test_default: Literal[False]
    requires_explicit_allow_test: Literal[True]
    required_protocol_id: Literal["r2_08_final_evaluation_v1"]
    model_selection_allowed: Literal[False]
    hyperparameter_tuning_allowed: Literal[False]
    prompt_modification_allowed: Literal[False]
    retraining_from_test_observations_allowed: Literal[False]
    output_repair_allowed: Literal[False]


class ResumePolicy(ProtocolModel):
    checkpoint_per_sample: Literal[True]
    preserve_canonical_order: Literal[True]
    completed_statuses_are_terminal: Literal[True]
    retry_model_quality_failures: Literal[False]


class AblationComparison(ProtocolModel):
    comparison: Literal["A_vs_B", "B_vs_C", "A_vs_C"]
    interpretation: str = Field(min_length=1)
    causal_claim: Literal[False]


class FinalEvaluationProtocol(ProtocolModel):
    protocol_id: Literal["r2_08_final_evaluation_v1"]
    status: Literal["frozen"]
    frozen_at: datetime
    models: list[FinalModelDefinition] = Field(min_length=3, max_length=3)
    evaluator: EvaluatorPolicy
    ontology_validator: ValidatorPolicy
    metrics: list[MetricDefinition] = Field(min_length=6, max_length=6)
    paired_metrics: list[MetricName] = Field(min_length=5, max_length=5)
    ontology_index: FrozenOntologyIndex
    test_split_policy: TestSplitPolicy
    resume_policy: ResumePolicy
    ablations: list[AblationComparison] = Field(min_length=3, max_length=3)

    @model_validator(mode="after")
    def enforce_frozen_design(self) -> Self:
        if self.frozen_at.tzinfo is None or self.frozen_at.utcoffset() is None:
            raise ValueError("frozen_at must be timezone-aware")
        if [model.label for model in self.models] != ["A", "B", "C"]:
            raise ValueError("models must appear in frozen A, B, C order")
        expected_models = {
            "A": (
                "Direct SFT",
                "student_sft_v1",
                "student_sft_v1",
                "medical_text_only",
                False,
            ),
            "B": (
                "Text-only response-level KD",
                "student_kd_text_only_v1",
                "student_kd_text_only_v1",
                "medical_text_only",
                False,
            ),
            "C": (
                "Ontology-aware response-level KD",
                "student_kd_v1",
                "student_kd_v1",
                "medical_text_plus_ontology_context",
                True,
            ),
        }
        for model in self.models:
            observed = (
                model.terminology,
                model.training_dataset_version,
                model.prompt_version,
                model.input_contract,
                model.ontology_context_visible,
            )
            if observed != expected_models[model.label]:
                raise ValueError(f"model {model.label} violates the frozen comparison design")
        expected_metrics = [
            "generation_success",
            "parse_success",
            "ontology_valid",
            "entity_exact_match",
            "relation_exact_match",
            "semantic_exact_match",
        ]
        if [metric.name for metric in self.metrics] != expected_metrics:
            raise ValueError("final metrics or their order differ from the frozen protocol")
        if self.paired_metrics != expected_metrics[1:]:
            raise ValueError("paired metrics differ from the frozen protocol")
        if [item.comparison for item in self.ablations] != ["A_vs_B", "B_vs_C", "A_vs_C"]:
            raise ValueError("ablation comparisons must appear in A_vs_B, B_vs_C, A_vs_C order")
        return self


@dataclass(frozen=True)
class TestAccessAuthorization:
    protocol_id: str
    protocol_path: Path


def load_final_evaluation_protocol(
    path: str | Path = DEFAULT_FINAL_EVALUATION_PROTOCOL,
) -> FinalEvaluationProtocol:
    protocol_path = Path(path)
    try:
        payload = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
        return FinalEvaluationProtocol.model_validate(payload)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise FinalEvaluationProtocolError(
            f"Unable to load frozen final-evaluation protocol {protocol_path}: {exc}"
        ) from exc


def authorize_test_access(
    *,
    allow_test: bool = False,
    protocol_id: str | None = None,
    protocol_path: str | Path = DEFAULT_FINAL_EVALUATION_PROTOCOL,
) -> TestAccessAuthorization:
    """Authorize later test access only after an explicit, frozen protocol match."""
    if not allow_test:
        raise SealedTestAccessError("Test access is sealed: allow_test must be explicitly true")
    if protocol_id != FINAL_EVALUATION_PROTOCOL_ID:
        raise SealedTestAccessError(
            f"Test access requires protocol_id={FINAL_EVALUATION_PROTOCOL_ID!r}"
        )
    protocol = load_final_evaluation_protocol(protocol_path)
    if protocol.protocol_id != protocol_id or protocol.status != "frozen":
        raise SealedTestAccessError("Test access requires the matching frozen protocol")
    return TestAccessAuthorization(protocol.protocol_id, Path(protocol_path))


def load_authorized_test_samples(
    path: str | Path,
    *,
    allow_test: bool = False,
    protocol_id: str | None = None,
    protocol_path: str | Path = DEFAULT_FINAL_EVALUATION_PROTOCOL,
) -> list[DatasetSample]:
    """Load test JSONL only after authorization; never touch the path before the guard."""
    authorize_test_access(
        allow_test=allow_test,
        protocol_id=protocol_id,
        protocol_path=protocol_path,
    )
    samples = list(load_dataset_jsonl(path))
    if not samples:
        raise FinalEvaluationProtocolError("Authorized test dataset is empty")
    if any(sample.split != "test" for sample in samples):
        raise FinalEvaluationProtocolError("Authorized final-evaluation input must be test only")
    return samples
