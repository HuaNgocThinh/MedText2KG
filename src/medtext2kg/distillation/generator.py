"""Reproducible retrieval-grounded Teacher distillation generation."""

import math
import random
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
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


@dataclass(frozen=True)
class ProviderCallOutcome:
    completion: CompletionResponse | None
    error: TeacherProviderError | None
    attempts: int
    latency_ms: float
    retry_delays_seconds: tuple[float, ...] = ()
    retry_delay_sources: tuple[str, ...] = ()


MAX_RETRY_BACKOFF_SECONDS = 60.0
DEFAULT_HTTP_503_RETRIES = 1
DEFAULT_HTTP_503_RETRY_DELAY_SECONDS = 10.0
DEFAULT_HTTP_503_JITTER_SECONDS = 1.0
DEFAULT_CONSECUTIVE_429_THRESHOLD = 10
CIRCUIT_BREAKER_STOP_REASON = "consecutive_http_429_limit"
PROVIDER_ATTEMPT_BUDGET_STOP_REASON = "provider_attempt_budget"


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
        request_interval_seconds: float = 0.0,
        consecutive_429_threshold: int = DEFAULT_CONSECUTIVE_429_THRESHOLD,
        max_provider_attempts: int | None = None,
        max_http_503_retries: int = DEFAULT_HTTP_503_RETRIES,
        http_503_retry_delay_seconds: float = DEFAULT_HTTP_503_RETRY_DELAY_SECONDS,
        http_503_jitter_seconds: float = DEFAULT_HTTP_503_JITTER_SECONDS,
        jitter: Callable[[], float] = random.random,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
        timestamp: Callable[[], datetime] | None = None,
        retrieval_embedding_model: str | None = None,
    ) -> None:
        if max_provider_retries < 0:
            raise ValueError("max_provider_retries must be non-negative")
        if not math.isfinite(retry_backoff_seconds) or retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must be finite and non-negative")
        if not math.isfinite(request_interval_seconds) or request_interval_seconds < 0:
            raise ValueError("request_interval_seconds must be finite and non-negative")
        if consecutive_429_threshold <= 0:
            raise ValueError("consecutive_429_threshold must be positive")
        if max_provider_attempts is not None and max_provider_attempts <= 0:
            raise ValueError("max_provider_attempts must be positive when provided")
        if max_http_503_retries < 0:
            raise ValueError("max_http_503_retries must be non-negative")
        if not math.isfinite(http_503_retry_delay_seconds) or http_503_retry_delay_seconds < 0:
            raise ValueError("http_503_retry_delay_seconds must be finite and non-negative")
        if not math.isfinite(http_503_jitter_seconds) or http_503_jitter_seconds < 0:
            raise ValueError("http_503_jitter_seconds must be finite and non-negative")

        inferred_model = getattr(getattr(retriever, "config", None), "embedding_model", None)
        embedding_model = retrieval_embedding_model or inferred_model
        if not isinstance(embedding_model, str) or not embedding_model.strip():
            raise ValueError("retrieval_embedding_model is required")

        self.teacher = teacher
        self.retriever = retriever
        self.validator = validator or OntologyValidator(teacher.ontology)
        self.max_provider_retries = max_provider_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.request_interval_seconds = request_interval_seconds
        self.consecutive_429_threshold = consecutive_429_threshold
        self.max_provider_attempts = max_provider_attempts
        self.max_http_503_retries = max_http_503_retries
        self.http_503_retry_delay_seconds = http_503_retry_delay_seconds
        self.http_503_jitter_seconds = http_503_jitter_seconds
        self._jitter = jitter
        self._sleep = sleep
        self._clock = clock
        self._last_request_started_at: float | None = None
        self._provider_attempt_count = 0
        self._retry_attempt_count = 0
        self._http_status_counts: Counter[int] = Counter()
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
        provider_outcome = self._complete_with_retries(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        completion = provider_outcome.completion
        provider_error = provider_outcome.error
        attempt_count = previous_attempt_count + provider_outcome.attempts

        if provider_error is not None:
            details = {}
            if isinstance(provider_error, TeacherProviderHTTPError):
                details["status_code"] = provider_error.status_code
                if provider_error.request_id is not None:
                    details["request_id"] = provider_error.request_id
                if provider_error.retry_after_seconds is not None:
                    details["retry_after_seconds"] = provider_error.retry_after_seconds
                if provider_error.response_error is not None:
                    details["response_error"] = provider_error.response_error
            if provider_outcome.retry_delays_seconds:
                details["retry_delays_seconds"] = list(provider_outcome.retry_delays_seconds)
                details["retry_delay_sources"] = list(provider_outcome.retry_delay_sources)
            if self.request_interval_seconds:
                details["request_interval_seconds"] = self.request_interval_seconds
            return self._failure_record(
                sample,
                status=DistillationStatus.PROVIDER_ERROR,
                context=context,
                code=type(provider_error).__name__,
                message=str(provider_error),
                attempt_count=attempt_count,
                latency_ms=provider_outcome.latency_ms,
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
                latency_ms=provider_outcome.latency_ms,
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
                latency_ms=provider_outcome.latency_ms,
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
        self._reset_run_counters()
        statistics = self._statistics(selected, store)
        write_generation_statistics(statistics, output_statistics)

        consecutive_final_429_failures = 0
        for sample_index, sample in enumerate(selected):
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

            if self._is_final_429(record):
                consecutive_final_429_failures += 1
            else:
                consecutive_final_429_failures = 0

            statistics = self._statistics(
                selected,
                store,
                consecutive_429_failures=consecutive_final_429_failures,
            )
            has_pending_work = self._has_pending_work(
                selected[sample_index + 1 :],
                store,
                retry_failed=retry_failed,
            )
            stop_reason = None
            if self._provider_attempt_budget_reached() and has_pending_work:
                stop_reason = PROVIDER_ATTEMPT_BUDGET_STOP_REASON
            elif (
                consecutive_final_429_failures >= self.consecutive_429_threshold
                and has_pending_work
            ):
                stop_reason = CIRCUIT_BREAKER_STOP_REASON
            if stop_reason is not None:
                statistics = statistics.model_copy(
                    update={
                        "stopped_early": True,
                        "stop_reason": stop_reason,
                    }
                )
            write_generation_statistics(statistics, output_statistics)
            if stop_reason is not None:
                break

        return statistics

    def _complete_with_retries(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> ProviderCallOutcome:
        attempts = 0
        latency_seconds = 0.0
        retry_delays: list[float] = []
        retry_sources: list[str] = []
        http_503_retry_count = 0
        while True:
            attempts += 1
            started_at = self._wait_for_request_slot()
            self._provider_attempt_count += 1
            if attempts > 1:
                self._retry_attempt_count += 1
            try:
                completion = self.teacher.complete_prompt(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_schema=GraphIR.model_json_schema(),
                    response_schema_name="graph_ir",
                )
            except TeacherProviderError as exc:
                latency_seconds += max(0.0, self._clock() - started_at)
                if isinstance(exc, TeacherProviderHTTPError):
                    self._http_status_counts[exc.status_code] += 1
                can_retry = (
                    attempts <= self.max_provider_retries
                    and self._is_transient(exc)
                    and not self._provider_attempt_budget_reached()
                )
                if isinstance(exc, TeacherProviderHTTPError) and exc.status_code == 503:
                    can_retry = can_retry and http_503_retry_count < self.max_http_503_retries
                if not can_retry:
                    return ProviderCallOutcome(
                        completion=None,
                        error=exc,
                        attempts=attempts,
                        latency_ms=latency_seconds * 1000,
                        retry_delays_seconds=tuple(retry_delays),
                        retry_delay_sources=tuple(retry_sources),
                    )
                delay, source = self._retry_delay(exc, attempts)
                if isinstance(exc, TeacherProviderHTTPError) and exc.status_code == 503:
                    http_503_retry_count += 1
                retry_delays.append(delay)
                retry_sources.append(source)
                self._sleep(delay)
                continue
            latency_seconds += max(0.0, self._clock() - started_at)
            return ProviderCallOutcome(
                completion=completion,
                error=None,
                attempts=attempts,
                latency_ms=latency_seconds * 1000,
                retry_delays_seconds=tuple(retry_delays),
                retry_delay_sources=tuple(retry_sources),
            )

    def _wait_for_request_slot(self) -> float:
        """Enforce minimum spacing between provider request start times."""
        now = self._clock()
        if self._last_request_started_at is not None and self.request_interval_seconds:
            next_start_at = self._last_request_started_at + self.request_interval_seconds
            while now < next_start_at:
                self._sleep(next_start_at - now)
                now = self._clock()
        self._last_request_started_at = now
        return now

    def _retry_delay(
        self,
        error: TeacherProviderError,
        attempts: int,
    ) -> tuple[float, str]:
        if (
            isinstance(error, TeacherProviderHTTPError)
            and error.status_code == 429
            and error.retry_after_seconds is not None
        ):
            return error.retry_after_seconds, "retry_after"
        if isinstance(error, TeacherProviderHTTPError) and error.status_code == 503:
            jitter_fraction = min(1.0, max(0.0, self._jitter()))
            return (
                self.http_503_retry_delay_seconds + jitter_fraction * self.http_503_jitter_seconds,
                "http_503_backoff",
            )
        if self.retry_backoff_seconds == 0:
            return 0.0, "exponential_backoff"
        try:
            exponential_delay = math.ldexp(
                self.retry_backoff_seconds,
                attempts - 1,
            )
        except OverflowError:
            exponential_delay = MAX_RETRY_BACKOFF_SECONDS
        return min(exponential_delay, MAX_RETRY_BACKOFF_SECONDS), "exponential_backoff"

    def _provider_attempt_budget_reached(self) -> bool:
        return (
            self.max_provider_attempts is not None
            and self._provider_attempt_count >= self.max_provider_attempts
        )

    def _reset_run_counters(self) -> None:
        self._provider_attempt_count = 0
        self._retry_attempt_count = 0
        self._http_status_counts.clear()

    @staticmethod
    def _has_pending_work(
        samples: list[DatasetSample],
        store: DistillationRecordStore,
        *,
        retry_failed: bool,
    ) -> bool:
        return any(
            (existing := store.get(sample.id)) is None
            or (retry_failed and existing.status is DistillationStatus.PROVIDER_ERROR)
            for sample in samples
        )

    @staticmethod
    def _is_transient(error: TeacherProviderError) -> bool:
        if isinstance(error, TeacherProviderHTTPError):
            return error.status_code in {408, 409, 425, 429} or error.status_code >= 500
        if isinstance(error, TeacherConnectionError):
            return True
        return True

    @staticmethod
    def _is_final_429(record: DistillationRecord) -> bool:
        return (
            record.status is DistillationStatus.PROVIDER_ERROR
            and record.error is not None
            and record.error.details.get("status_code") == 429
        )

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
        *,
        consecutive_429_failures: int = 0,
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
            provider_attempt_count=self._provider_attempt_count,
            retry_attempt_count=self._retry_attempt_count,
            http_status_counts=dict(sorted(self._http_status_counts.items())),
            consecutive_429_failures=consecutive_429_failures,
        )
