"""Typed accepted, rejected, repair, and statistics records for R2-05."""

from collections import Counter
from enum import Enum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from medtext2kg.distillation.models import DistillationStatus, TeacherGenerationMetadata
from medtext2kg.distillation.semantic import SemanticComparisonResult
from medtext2kg.retrieval.models import OntologyContext
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.validation.models import ValidationResult


class FilteringModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FilterStatus(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class RejectionReason(str, Enum):
    PROVIDER_ERROR = "provider_error"
    RETRIEVAL_ERROR = "retrieval_error"
    GOLD_GRAPH_MISSING = "gold_graph_missing"
    PARSE_ERROR_UNREPAIRED = "parse_error_unrepaired"
    ONTOLOGY_INVALID_UNREPAIRED = "ontology_invalid_unrepaired"
    SEMANTIC_MISMATCH = "semantic_mismatch"
    REPAIR_PROVIDER_ERROR = "repair_provider_error"
    REPAIR_PARSE_ERROR = "repair_parse_error"
    REPAIR_ONTOLOGY_INVALID = "repair_ontology_invalid"
    REPAIR_SEMANTIC_MISMATCH = "repair_semantic_mismatch"


class RepairAttemptStatus(str, Enum):
    VALID = "valid"
    PROVIDER_ERROR = "provider_error"
    PARSE_ERROR = "parse_error"
    ONTOLOGY_INVALID = "ontology_invalid"


class SafeRepairError(FilteringModel):
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)


class RepairAttempt(FilteringModel):
    attempt_number: int = Field(ge=1)
    prompt_version: str = Field(min_length=1)
    status: RepairAttemptStatus
    teacher_provider: str = Field(min_length=1)
    teacher_model: str | None = None
    latency_ms: float = Field(ge=0, allow_inf_nan=False)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    output: GraphIR | None = None
    validation: ValidationResult | None = None
    error: SafeRepairError | None = None


class AcceptedRecord(FilteringModel):
    status: FilterStatus = FilterStatus.ACCEPTED
    sample_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    text: str = Field(min_length=1)
    ontology_context: OntologyContext
    gold_graph: GraphIR
    final_teacher_output: GraphIR
    original_teacher_status: DistillationStatus
    original_validation: ValidationResult | None = None
    repair_attempts: list[RepairAttempt] = Field(default_factory=list)
    semantic_comparison: SemanticComparisonResult
    teacher_metadata: TeacherGenerationMetadata

    @model_validator(mode="after")
    def require_exact_match(self) -> Self:
        if self.status is not FilterStatus.ACCEPTED:
            raise ValueError("accepted records must use accepted status")
        if not self.semantic_comparison.semantic_exact_match:
            raise ValueError("accepted records require an exact semantic match")
        return self


class RejectedRecord(FilteringModel):
    status: FilterStatus = FilterStatus.REJECTED
    sample_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    text: str = Field(min_length=1)
    ontology_context: OntologyContext | None
    gold_graph: GraphIR | None = None
    original_teacher_status: DistillationStatus
    original_teacher_output: GraphIR | None = None
    original_validation: ValidationResult | None = None
    final_teacher_output: GraphIR | None = None
    semantic_comparison: SemanticComparisonResult | None = None
    repair_attempts: list[RepairAttempt] = Field(default_factory=list)
    rejection_reason: RejectionReason
    teacher_metadata: TeacherGenerationMetadata

    @model_validator(mode="after")
    def require_rejected_status(self) -> Self:
        if self.status is not FilterStatus.REJECTED:
            raise ValueError("rejected records must use rejected status")
        return self


class FilteringStatistics(FilteringModel):
    total_records: int = Field(ge=0)
    accepted_count: int = Field(ge=0)
    rejected_count: int = Field(ge=0)
    acceptance_rate: float = Field(ge=0, le=1, allow_inf_nan=False)
    original_valid_count: int = Field(ge=0)
    original_parse_error_count: int = Field(ge=0)
    original_ontology_invalid_count: int = Field(ge=0)
    original_provider_error_count: int = Field(ge=0)
    original_retrieval_error_count: int = Field(ge=0)
    entity_exact_match_count: int = Field(ge=0)
    relation_exact_match_count: int = Field(ge=0)
    semantic_exact_match_count: int = Field(ge=0)
    semantic_mismatch_count: int = Field(ge=0)
    repair_candidates: int = Field(ge=0)
    repair_attempted_count: int = Field(ge=0)
    repair_generation_count: int = Field(ge=0)
    repair_success_count: int = Field(ge=0)
    repair_failure_count: int = Field(ge=0)
    repair_success_rate: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    repair_prompt_version: str | None = None
    repair_teacher_provider: str | None = None
    repair_teacher_model: str | None = None

    @model_validator(mode="after")
    def validate_totals(self) -> Self:
        if self.accepted_count + self.rejected_count != self.total_records:
            raise ValueError("accepted_count + rejected_count must equal total_records")
        original_total = (
            self.original_valid_count
            + self.original_parse_error_count
            + self.original_ontology_invalid_count
            + self.original_provider_error_count
            + self.original_retrieval_error_count
        )
        if original_total != self.total_records:
            raise ValueError("original status counts must equal total_records")
        expected_acceptance_rate = (
            self.accepted_count / self.total_records if self.total_records else 0
        )
        if abs(self.acceptance_rate - expected_acceptance_rate) > 1e-12:
            raise ValueError("acceptance_rate does not match accepted_count / total_records")
        if self.repair_success_count + self.repair_failure_count != self.repair_attempted_count:
            raise ValueError("repair outcomes must equal repair_attempted_count")
        expected_repair_rate = (
            self.repair_success_count / self.repair_attempted_count
            if self.repair_attempted_count
            else None
        )
        if self.repair_success_rate != expected_repair_rate:
            raise ValueError("repair_success_rate does not match repair outcomes")
        if sum(self.rejection_reasons.values()) != self.rejected_count:
            raise ValueError("rejection reason counts must equal rejected_count")
        return self

    @classmethod
    def from_results(
        cls,
        *,
        original_statuses: list[DistillationStatus],
        accepted: list[AcceptedRecord],
        rejected: list[RejectedRecord],
        repair_candidates: int,
        repair_prompt_version: str | None = None,
        repair_teacher_provider: str | None = None,
        repair_teacher_model: str | None = None,
    ) -> "FilteringStatistics":
        status_counts = Counter(original_statuses)
        attempted = [record for record in [*accepted, *rejected] if record.repair_attempts]
        repaired_successes = [record for record in accepted if record.repair_attempts]
        comparisons = [
            record.semantic_comparison
            for record in [*accepted, *rejected]
            if record.semantic_comparison is not None
        ]
        reason_counts = Counter(record.rejection_reason.value for record in rejected)
        total = len(original_statuses)
        return cls(
            total_records=total,
            accepted_count=len(accepted),
            rejected_count=len(rejected),
            acceptance_rate=len(accepted) / total if total else 0,
            original_valid_count=status_counts[DistillationStatus.VALID],
            original_parse_error_count=status_counts[DistillationStatus.PARSE_ERROR],
            original_ontology_invalid_count=status_counts[DistillationStatus.ONTOLOGY_INVALID],
            original_provider_error_count=status_counts[DistillationStatus.PROVIDER_ERROR],
            original_retrieval_error_count=status_counts[DistillationStatus.RETRIEVAL_ERROR],
            entity_exact_match_count=sum(item.entity_exact_match for item in comparisons),
            relation_exact_match_count=sum(item.relation_exact_match for item in comparisons),
            semantic_exact_match_count=sum(item.semantic_exact_match for item in comparisons),
            semantic_mismatch_count=sum(not item.semantic_exact_match for item in comparisons),
            repair_candidates=repair_candidates,
            repair_attempted_count=len(attempted),
            repair_generation_count=sum(len(record.repair_attempts) for record in attempted),
            repair_success_count=len(repaired_successes),
            repair_failure_count=len(attempted) - len(repaired_successes),
            repair_success_rate=(len(repaired_successes) / len(attempted) if attempted else None),
            rejection_reasons=dict(sorted(reason_counts.items())),
            repair_prompt_version=repair_prompt_version if attempted else None,
            repair_teacher_provider=repair_teacher_provider if attempted else None,
            repair_teacher_model=repair_teacher_model if attempted else None,
        )


class FilteringRunResult(FilteringModel):
    accepted: list[AcceptedRecord] = Field(default_factory=list)
    rejected: list[RejectedRecord] = Field(default_factory=list)
    statistics: FilteringStatistics
