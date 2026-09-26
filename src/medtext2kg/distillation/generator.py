"""Reproducible retrieval-grounded Teacher distillation generation."""

import time
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from itertools import islice
from typing import Protocol

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.distillation.models import (
    DistillationError,
    DistillationRecord,
    DistillationStatus,
    GenerationStatistics,
    TeacherGenerationMetadata,
)
from medtext2kg.distillation.prompts import (
    TEACHER_DISTILLATION_PROMPT_VERSION,
    build_distillation_system_prompt,
    build_distillation_user_prompt,
)
from medtext2kg.distillation.storage import (
    DistillationRecordStore,
    write_generation_statistics,
)
from medtext2kg.llm.base import (
    TeacherConnectionError,
    TeacherGraphValidationError,
    TeacherOutputError,
    TeacherProviderError,
    TeacherProviderHTTPError,
)
from medtext2kg.llm.models import CompletionResponse
from medtext2kg.llm.teacher import TeacherLLM
from medtext2kg.retrieval.models import OntologyContext
from medtext2kg.retrieval.retriever import OntologyRetrievalError
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.validation.ontology_validator import OntologyValidator


class OntologyContextRetriever(Protocol):
    """The narrow R2-03 retrieval contract used by distillation."""

    def retrieve(self, text: str) -> OntologyContext: ...


class DistillationDatasetGenerator:
    """Retrieve schema, call the existing Teacher, parse, validate, and checkpoint."""

    def __init__(
        self,
        *,
        teacher: TeacherLLM,
        retriever: OntologyContextRetriever,
        validator: OntologyValidator | None = None,
        max_provider_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
        timestamp: Callable[[], datetime] | None = None,
        retrieval_embedding_model: str | None = None,
    ) -> None:
        if max_provider_retries < 0:
            raise ValueError("max_provider_retries must be non-negative")
        if retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must be non-negative")

        inferred_model = getattr(getattr(retriever, "config", None), "embedding_model", None)
        embedding_model = retrieval_embedding_model or inferred_model
        if not isinstance(embedding_model, str) or not embedding_model.strip():
            raise ValueError("retrieval_embedding_model is required")

        self.teacher = teacher
        self.retriever = retriever
        self.validator = validator or OntologyValidator(teacher.ontology)
        self.max_provider_retries = max_provider_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self._sleep = sleep
        self._clock = clock
        self._timestamp = timestamp or (lambda: datetime.now(timezone.utc))
        self.retrieval_embedding_model = embedding_model

    def generate_record(
        self,
        sample: DatasetSample,
        *,
        previous_attempt_count: int = 0,
    ) -> DistillationRecord:
        """Generate one record without exposing gold labels or source metadata."""
        if sample.split not in (None, "train"):
            raise ValueError(f"Distillation accepts only train samples, received {sample.split!r}")

        try:
            context = self.retriever.retrieve(sample.text)
        except OntologyRetrievalError as exc:
            return self._failure_record(
                sample,
                status=DistillationStatus.RETRIEVAL_ERROR,
                context=None,
                code=type(exc).__name__,
                message=str(exc),
                attempt_count=previous_attempt_count,
            )

        system_prompt = build_distillation_system_prompt(context)
        user_prompt = build_distillation_user_prompt(sample.text)
        completion, provider_error, attempts, latency_ms = self._complete_with_retries(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        attempt_count = previous_attempt_count + attempts

        if provider_error is not None:
            details = {}
            if isinstance(provider_error, TeacherProviderHTTPError):
                details["status_code"] = provider_error.status_code
                if provider_error.request_id is not None:
                    details["request_id"] = provider_error.request_id
            return self._failure_record(
                sample,
                status=DistillationStatus.PROVIDER_ERROR,
                context=context,
                code=type(provider_error).__name__,
                message=str(provider_error),
                attempt_count=attempt_count,
                latency_ms=latency_ms,
                details=details,
            )

        if completion is None:
            raise RuntimeError("Teacher completion outcome is missing")

        try:
            graph = self.teacher.parse_graph(completion.content)
            if graph.document_id is not None:
                raise TeacherGraphValidationError(
                    "Distillation Teacher output must leave document_id null"
                )
            graph = graph.model_copy(update={"document_id": sample.id})
        except TeacherOutputError as exc:
            return self._failure_record(
                sample,
                status=DistillationStatus.PARSE_ERROR,
                context=context,
                code=type(exc).__name__,
                message=str(exc),
                attempt_count=attempt_count,
                latency_ms=latency_ms,
                completion=completion,
                raw_teacher_response=completion.content,
            )

        validation = self.validator.validate(graph)
        status = (
            DistillationStatus.VALID if validation.is_valid else DistillationStatus.ONTOLOGY_INVALID
        )
        error = None
        if not validation.is_valid:
            error = DistillationError(
                code="ONTOLOGY_INVALID",
                message="Teacher GraphIR violates the configured ontology.",
                details={"validation_error_count": len(validation.errors)},
            )
        return DistillationRecord(
            sample_id=sample.id,
            source=sample.source,
            text=sample.text,
            ontology_context=context,
            gold_graph=sample.gold_graph,
            teacher_output=graph,
            validation=validation,
            status=status,
            raw_teacher_response=completion.content,
            teacher_metadata=self._metadata(
                context=context,
                attempt_count=attempt_count,
                latency_ms=latency_ms,
                completion=completion,
            ),
            error=error,
        )

    def generate(
        self,
        samples: Iterable[DatasetSample],
        *,
        store: DistillationRecordStore,
        statistics_path: str | None = None,
        limit: int | None = None,
        resume: bool = False,
        retry_failed: bool = False,
    ) -> GenerationStatistics:
        """Process a bounded input prefix and persist every outcome incrementally."""
        if limit is not None and limit <= 0:
            raise ValueError("limit must be a positive integer")
        if retry_failed and not resume:
            raise ValueError("retry_failed requires resume=True")
        if len(store) and not resume:
            raise ValueError("output already contains records; use resume=True")

        selected = list(islice(samples, limit)) if limit is not None else list(samples)
        sample_ids = [sample.id for sample in selected]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("input contains duplicate sample_id values")
        for sample in selected:
            if sample.split not in (None, "train"):
                raise ValueError(
                    f"Distillation accepts only train samples, received {sample.split!r}"
                )

        output_statistics = statistics_path or str(store.path.parent / "generation_statistics.json")
        statistics = self._statistics(selected, store)
        write_generation_statistics(statistics, output_statistics)

        for sample in selected:
            existing = store.get(sample.id)
            if existing is not None:
                should_retry = retry_failed and existing.status is DistillationStatus.PROVIDER_ERROR
                if not should_retry:
                    continue
                previous_attempt_count = existing.teacher_metadata.attempt_count
            else:
                previous_attempt_count = 0

            record = self.generate_record(
                sample,
                previous_attempt_count=previous_attempt_count,
            )
            store.upsert(record)
            statistics = self._statistics(selected, store)
            write_generation_statistics(statistics, output_statistics)

        return statistics

    def _complete_with_retries(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[CompletionResponse | None, TeacherProviderError | None, int, float]:
        attempts = 0
        latency_seconds = 0.0
        while True:
            attempts += 1
            started_at = self._clock()
            try:
                completion = self.teacher.complete_prompt(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_schema=GraphIR.model_json_schema(),
                    response_schema_name="graph_ir",
                )
            except TeacherProviderError as exc:
                latency_seconds += max(0.0, self._clock() - started_at)
                can_retry = attempts <= self.max_provider_retries and self._is_transient(exc)
                if not can_retry:
                    return None, exc, attempts, latency_seconds * 1000
                delay = self.retry_backoff_seconds * (2 ** (attempts - 1))
                self._sleep(delay)
                continue
            latency_seconds += max(0.0, self._clock() - started_at)
            return completion, None, attempts, latency_seconds * 1000

    @staticmethod
    def _is_transient(error: TeacherProviderError) -> bool:
        if isinstance(error, TeacherProviderHTTPError):
            return error.status_code in {408, 409, 425, 429} or error.status_code >= 500
        if isinstance(error, TeacherConnectionError):
            return True
        return True

    def _failure_record(
        self,
        sample: DatasetSample,
        *,
        status: DistillationStatus,
        context: OntologyContext | None,
        code: str,
        message: str,
        attempt_count: int,
        latency_ms: float | None = None,
        completion: CompletionResponse | None = None,
        raw_teacher_response: str | None = None,
        details: dict[str, object] | None = None,
    ) -> DistillationRecord:
        return DistillationRecord(
            sample_id=sample.id,
            source=sample.source,
            text=sample.text,
            ontology_context=context,
            gold_graph=sample.gold_graph,
            status=status,
            raw_teacher_response=raw_teacher_response,
            teacher_metadata=self._metadata(
                context=context,
                attempt_count=attempt_count,
                latency_ms=latency_ms,
                completion=completion,
            ),
            error=DistillationError(code=code, message=message, details=details or {}),
        )

    def _metadata(
        self,
        *,
        context: OntologyContext | None,
        attempt_count: int,
        latency_ms: float | None,
        completion: CompletionResponse | None = None,
    ) -> TeacherGenerationMetadata:
        configured_model = getattr(self.teacher.provider, "model", None)
        teacher_model = completion.model if completion is not None else configured_model
        if not isinstance(teacher_model, str):
            teacher_model = None
        retrieval_model = (
            context.retrieval_metadata.model
            if context is not None
            else self.retrieval_embedding_model
        )
        return TeacherGenerationMetadata(
            teacher_provider=self.teacher.provider.provider_name,
            teacher_model=teacher_model,
            prompt_version=TEACHER_DISTILLATION_PROMPT_VERSION,
            ontology_version=self.teacher.ontology.version,
            retrieval_embedding_model=retrieval_model,
            generation_timestamp=self._timestamp(),
            attempt_count=attempt_count,
            latency_ms=latency_ms,
            input_tokens=completion.input_tokens if completion is not None else None,
            output_tokens=completion.output_tokens if completion is not None else None,
            total_tokens=completion.total_tokens if completion is not None else None,
        )

    def _statistics(
        self,
        selected: list[DatasetSample],
        store: DistillationRecordStore,
    ) -> GenerationStatistics:
        records = [record for sample in selected if (record := store.get(sample.id)) is not None]
        counts = Counter(record.status for record in records)
        latencies = [
            record.teacher_metadata.latency_ms
            for record in records
            if record.teacher_metadata.latency_ms is not None
        ]
        generated_models = {
            record.teacher_metadata.teacher_model
            for record in records
            if record.teacher_metadata.teacher_model is not None
        }
        if len(generated_models) == 1:
            teacher_model = next(iter(generated_models))
        else:
            configured_model = getattr(self.teacher.provider, "model", None)
            teacher_model = configured_model if isinstance(configured_model, str) else None

        def token_total(field_name: str) -> int | None:
            values = [
                getattr(record.teacher_metadata, field_name)
                for record in records
                if getattr(record.teacher_metadata, field_name) is not None
            ]
            return sum(values) if values else None

        processed = len(records)
        valid_count = counts[DistillationStatus.VALID]
        return GenerationStatistics(
            total_input_samples=len(selected),
            processed_samples=processed,
            valid_count=valid_count,
            ontology_invalid_count=counts[DistillationStatus.ONTOLOGY_INVALID],
            parse_error_count=counts[DistillationStatus.PARSE_ERROR],
            provider_error_count=counts[DistillationStatus.PROVIDER_ERROR],
            retrieval_error_count=counts[DistillationStatus.RETRIEVAL_ERROR],
            valid_rate=valid_count / processed if processed else 0,
            prompt_version=TEACHER_DISTILLATION_PROMPT_VERSION,
            teacher_provider=self.teacher.provider.provider_name,
            teacher_model=teacher_model,
            average_latency_ms=sum(latencies) / len(latencies) if latencies else None,
            total_input_tokens=token_total("input_tokens"),
            total_output_tokens=token_total("output_tokens"),
            total_tokens=token_total("total_tokens"),
        )
