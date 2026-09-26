"""Deterministic R2-05 distillation quality gate with optional safe repair."""

import time
from collections.abc import Callable, Iterable
from typing import Any

from medtext2kg.distillation.filtering_models import (
    AcceptedRecord,
    FilteringRunResult,
    FilteringStatistics,
    RejectedRecord,
    RejectionReason,
    RepairAttempt,
    RepairAttemptStatus,
    SafeRepairError,
)
from medtext2kg.distillation.models import DistillationRecord, DistillationStatus
from medtext2kg.distillation.repair_prompts import (
    TEACHER_REPAIR_PROMPT_VERSION,
    build_repair_system_prompt,
    build_repair_user_prompt,
)
from medtext2kg.distillation.semantic import SemanticComparisonResult, compare_graphs
from medtext2kg.llm.base import (
    TeacherGraphValidationError,
    TeacherOutputError,
    TeacherProviderError,
)
from medtext2kg.llm.models import CompletionResponse
from medtext2kg.llm.teacher import TeacherLLM
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.validation.models import ValidationError, ValidationResult
from medtext2kg.validation.ontology_validator import OntologyValidator

MAX_REPAIR_ATTEMPTS = 2


class DistillationFilteringError(ValueError):
    """The source distillation dataset violates a required quality-gate invariant."""


class DistillationQualityGate:
    """Validate, compare, optionally repair, and classify every input record once."""

    def __init__(
        self,
        *,
        validator: OntologyValidator | None = None,
        teacher: TeacherLLM | None = None,
        enable_repair: bool = False,
        max_repair_attempts: int = MAX_REPAIR_ATTEMPTS,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if max_repair_attempts <= 0:
            raise ValueError("max_repair_attempts must be positive")
        if enable_repair and teacher is None:
            raise ValueError("teacher is required when repair is enabled")
        self.validator = validator or OntologyValidator(
            teacher.ontology if teacher is not None else load_ontology()
        )
        self.teacher = teacher
        self.enable_repair = enable_repair
        self.max_repair_attempts = max_repair_attempts
        self._clock = clock

    def filter(self, records: Iterable[DistillationRecord]) -> FilteringRunResult:
        """Classify every record and return typed results plus aggregate statistics."""
        source_records = list(records)
        sample_ids = [record.sample_id for record in source_records]
        if len(sample_ids) != len(set(sample_ids)):
            raise DistillationFilteringError("input contains duplicate sample_id values")

        accepted: list[AcceptedRecord] = []
        rejected: list[RejectedRecord] = []
        repair_candidates = 0
        for record in source_records:
            if record.status in {
                DistillationStatus.PARSE_ERROR,
                DistillationStatus.ONTOLOGY_INVALID,
            }:
                repair_candidates += 1
            decision = self.filter_record(record)
            if isinstance(decision, AcceptedRecord):
                accepted.append(decision)
            else:
                rejected.append(decision)

        attempted = [record for record in [*accepted, *rejected] if record.repair_attempts]
        first_attempt = attempted[0].repair_attempts[0] if attempted else None
        model_names = {
            attempt.teacher_model
            for record in attempted
            for attempt in record.repair_attempts
            if attempt.teacher_model is not None
        }
        repair_model = next(iter(model_names)) if len(model_names) == 1 else None
        statistics = FilteringStatistics.from_results(
            original_statuses=[record.status for record in source_records],
            accepted=accepted,
            rejected=rejected,
            repair_candidates=repair_candidates,
            repair_prompt_version=TEACHER_REPAIR_PROMPT_VERSION,
            repair_teacher_provider=(
                first_attempt.teacher_provider if first_attempt is not None else None
            ),
            repair_teacher_model=repair_model,
        )
        return FilteringRunResult(
            accepted=accepted,
            rejected=rejected,
            statistics=statistics,
        )

    def filter_record(self, record: DistillationRecord) -> AcceptedRecord | RejectedRecord:
        """Apply the acceptance policy to one R2-04 record."""
        if record.status is DistillationStatus.PROVIDER_ERROR:
            return self._rejected(record, RejectionReason.PROVIDER_ERROR)
        if record.status is DistillationStatus.RETRIEVAL_ERROR:
            return self._rejected(record, RejectionReason.RETRIEVAL_ERROR)
        if record.gold_graph is None:
            return self._rejected(record, RejectionReason.GOLD_GRAPH_MISSING)

        if record.status is DistillationStatus.PARSE_ERROR:
            if not self.enable_repair:
                return self._rejected(record, RejectionReason.PARSE_ERROR_UNREPAIRED)
            return self._repair(record, self._record_parse_errors(record))

        if record.teacher_output is None:
            raise DistillationFilteringError(
                f"{record.sample_id!r} has no Teacher output for status {record.status.value!r}"
            )
        current_validation = self.validator.validate(record.teacher_output)
        if not current_validation.is_valid:
            if not self.enable_repair:
                return self._rejected(
                    record,
                    RejectionReason.ONTOLOGY_INVALID_UNREPAIRED,
                    final_teacher_output=record.teacher_output,
                )
            return self._repair(record, self._ontology_errors(current_validation))

        comparison = compare_graphs(record.teacher_output, record.gold_graph)
        if comparison.semantic_exact_match:
            if record.ontology_context is None:
                raise DistillationFilteringError(
                    f"{record.sample_id!r} has no ontology context after successful retrieval"
                )
            return AcceptedRecord(
                sample_id=record.sample_id,
                source=record.source,
                text=record.text,
                ontology_context=record.ontology_context,
                gold_graph=record.gold_graph,
                final_teacher_output=record.teacher_output,
                original_teacher_status=record.status,
                original_validation=record.validation,
                semantic_comparison=comparison,
                teacher_metadata=record.teacher_metadata,
            )
        return self._rejected(
            record,
            RejectionReason.SEMANTIC_MISMATCH,
            final_teacher_output=record.teacher_output,
            semantic_comparison=comparison,
        )

    def _repair(
        self,
        record: DistillationRecord,
        validation_errors: list[dict[str, Any]],
    ) -> AcceptedRecord | RejectedRecord:
        if self.teacher is None or record.ontology_context is None or record.gold_graph is None:
            raise DistillationFilteringError("repair prerequisites are missing")

        previous_output = self._previous_output(record)
        attempts: list[RepairAttempt] = []
        last_graph: GraphIR | None = record.teacher_output
        for attempt_number in range(1, self.max_repair_attempts + 1):
            completion, provider_error, latency_ms = self._complete_repair(
                record=record,
                previous_output=previous_output,
                validation_errors=validation_errors,
            )
            if provider_error is not None:
                attempts.append(
                    self._attempt(
                        attempt_number=attempt_number,
                        status=RepairAttemptStatus.PROVIDER_ERROR,
                        latency_ms=latency_ms,
                        error=provider_error,
                    )
                )
                continue
            if completion is None:
                raise RuntimeError("repair completion outcome is missing")

            previous_output = completion.content
            try:
                graph = self.teacher.parse_graph(completion.content)
                if graph.document_id is not None:
                    raise TeacherGraphValidationError(
                        "Repair Teacher output must leave document_id null"
                    )
                graph = graph.model_copy(update={"document_id": record.sample_id})
            except TeacherOutputError as exc:
                validation_errors = [{"code": type(exc).__name__, "message": str(exc)}]
                attempts.append(
                    self._attempt(
                        attempt_number=attempt_number,
                        status=RepairAttemptStatus.PARSE_ERROR,
                        latency_ms=latency_ms,
                        completion=completion,
                        error=exc,
                    )
                )
                continue

            last_graph = graph
            validation = self.validator.validate(graph)
            if not validation.is_valid:
                validation_errors = self._ontology_errors(validation)
                attempts.append(
                    self._attempt(
                        attempt_number=attempt_number,
                        status=RepairAttemptStatus.ONTOLOGY_INVALID,
                        latency_ms=latency_ms,
                        completion=completion,
                        graph=graph,
                        validation=validation,
                        error=ValueError("Repaired GraphIR violates the configured ontology"),
                    )
                )
                continue

            attempts.append(
                self._attempt(
                    attempt_number=attempt_number,
                    status=RepairAttemptStatus.VALID,
                    latency_ms=latency_ms,
                    completion=completion,
                    graph=graph,
                    validation=validation,
                )
            )
            comparison = compare_graphs(graph, record.gold_graph)
            if comparison.semantic_exact_match:
                return AcceptedRecord(
                    sample_id=record.sample_id,
                    source=record.source,
                    text=record.text,
                    ontology_context=record.ontology_context,
                    gold_graph=record.gold_graph,
                    final_teacher_output=graph,
                    original_teacher_status=record.status,
                    original_validation=record.validation,
                    repair_attempts=attempts,
                    semantic_comparison=comparison,
                    teacher_metadata=record.teacher_metadata,
                )
            return self._rejected(
                record,
                RejectionReason.REPAIR_SEMANTIC_MISMATCH,
                repair_attempts=attempts,
                final_teacher_output=graph,
                semantic_comparison=comparison,
            )

        reason = self._exhausted_repair_reason(attempts)
        return self._rejected(
            record,
            reason,
            repair_attempts=attempts,
            final_teacher_output=last_graph,
        )

    def _complete_repair(
        self,
        *,
        record: DistillationRecord,
        previous_output: str,
        validation_errors: list[dict[str, Any]],
    ) -> tuple[CompletionResponse | None, TeacherProviderError | None, float]:
        if self.teacher is None or record.ontology_context is None:
            raise DistillationFilteringError("repair Teacher or ontology context is missing")
        started_at = self._clock()
        try:
            completion = self.teacher.complete_prompt(
                system_prompt=build_repair_system_prompt(record.ontology_context),
                user_prompt=build_repair_user_prompt(
                    medical_text=record.text,
                    previous_teacher_output=previous_output,
                    validation_errors=validation_errors,
                ),
                response_schema=GraphIR.model_json_schema(),
                response_schema_name="graph_ir",
            )
        except TeacherProviderError as exc:
            return None, exc, max(0.0, self._clock() - started_at) * 1000
        return completion, None, max(0.0, self._clock() - started_at) * 1000

    def _attempt(
        self,
        *,
        attempt_number: int,
        status: RepairAttemptStatus,
        latency_ms: float,
        completion: CompletionResponse | None = None,
        graph: GraphIR | None = None,
        validation: ValidationResult | None = None,
        error: Exception | None = None,
    ) -> RepairAttempt:
        if self.teacher is None:
            raise DistillationFilteringError("repair Teacher is missing")
        configured_model = getattr(self.teacher.provider, "model", None)
        model = completion.model if completion is not None else configured_model
        return RepairAttempt(
            attempt_number=attempt_number,
            prompt_version=TEACHER_REPAIR_PROMPT_VERSION,
            status=status,
            teacher_provider=self.teacher.provider.provider_name,
            teacher_model=model if isinstance(model, str) else None,
            latency_ms=latency_ms,
            input_tokens=completion.input_tokens if completion is not None else None,
            output_tokens=completion.output_tokens if completion is not None else None,
            total_tokens=completion.total_tokens if completion is not None else None,
            output=graph,
            validation=validation,
            error=(
                SafeRepairError(code=type(error).__name__, message=str(error))
                if error is not None
                else None
            ),
        )

    @staticmethod
    def _ontology_errors(validation: ValidationResult) -> list[dict[str, Any]]:
        return [
            DistillationQualityGate._safe_validation_error(error) for error in validation.errors
        ]

    @staticmethod
    def _safe_validation_error(error: ValidationError) -> dict[str, Any]:
        return error.model_dump(
            mode="json",
            include={
                "code",
                "message",
                "entity_id",
                "entity_index",
                "relation_id",
                "relation_index",
                "property_name",
            },
            exclude_none=True,
        )

    @staticmethod
    def _record_parse_errors(record: DistillationRecord) -> list[dict[str, str]]:
        if record.error is None:
            raise DistillationFilteringError("parse_error record has no error details")
        return [{"code": record.error.code, "message": record.error.message}]

    @staticmethod
    def _previous_output(record: DistillationRecord) -> str:
        if record.raw_teacher_response is not None and record.raw_teacher_response.strip():
            return record.raw_teacher_response
        if record.teacher_output is not None:
            return record.teacher_output.model_dump_json(exclude_none=False)
        raise DistillationFilteringError("repair candidate has no previous Teacher output")

    @staticmethod
    def _exhausted_repair_reason(attempts: list[RepairAttempt]) -> RejectionReason:
        if not attempts:
            raise DistillationFilteringError("repair ended without any attempts")
        final_status = attempts[-1].status
        if final_status is RepairAttemptStatus.PROVIDER_ERROR:
            return RejectionReason.REPAIR_PROVIDER_ERROR
        if final_status is RepairAttemptStatus.PARSE_ERROR:
            return RejectionReason.REPAIR_PARSE_ERROR
        return RejectionReason.REPAIR_ONTOLOGY_INVALID

    @staticmethod
    def _rejected(
        record: DistillationRecord,
        reason: RejectionReason,
        *,
        repair_attempts: list[RepairAttempt] | None = None,
        final_teacher_output: GraphIR | None = None,
        semantic_comparison: SemanticComparisonResult | None = None,
    ) -> RejectedRecord:
        return RejectedRecord(
            sample_id=record.sample_id,
            source=record.source,
            text=record.text,
            ontology_context=record.ontology_context,
            gold_graph=record.gold_graph,
            original_teacher_status=record.status,
            original_teacher_output=record.teacher_output,
            original_validation=record.validation,
            final_teacher_output=final_teacher_output,
            semantic_comparison=semantic_comparison,
            repair_attempts=repair_attempts or [],
            rejection_reason=reason,
            teacher_metadata=record.teacher_metadata,
        )
