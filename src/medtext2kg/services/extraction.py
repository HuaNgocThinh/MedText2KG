"""Validated medical extraction orchestration without database side effects."""

from collections.abc import Callable
from enum import Enum
from time import perf_counter
from types import TracebackType
from typing import NoReturn, Self

import httpx
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from medtext2kg.config import Settings
from medtext2kg.llm.base import (
    TeacherCypherOutputError,
    TeacherGraphValidationError,
    TeacherMalformedJSONError,
    TeacherOutputError,
    TeacherProviderError,
    TeacherProviderHTTPError,
    TeacherTimeoutError,
)
from medtext2kg.llm.models import TeacherExtractionResult
from medtext2kg.llm.prompts import TEACHER_PROMPT_VERSION
from medtext2kg.llm.teacher import TeacherLLM, create_teacher
from medtext2kg.ontology.models import Ontology
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.validation.models import ValidationResult
from medtext2kg.validation.ontology_validator import OntologyValidator


class ExtractionFailureCode(str, Enum):
    """Stable error categories for API, CLI, and future repair workflows."""

    PROVIDER_FAILURE = "PROVIDER_FAILURE"
    TIMEOUT = "TIMEOUT"
    MALFORMED_JSON = "MALFORMED_JSON"
    INVALID_GRAPH_IR = "INVALID_GRAPH_IR"
    CYPHER_OUTPUT_NOT_ALLOWED = "CYPHER_OUTPUT_NOT_ALLOWED"
    ONTOLOGY_VIOLATION = "ONTOLOGY_VIOLATION"


class ExtractionModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TeacherMetadata(ExtractionModel):
    """Operational metadata only; generated reasoning is never retained."""

    provider: str = Field(min_length=1)
    model: str | None = None
    latency_ms: float = Field(ge=0, allow_inf_nan=False)
    prompt_version: str = Field(min_length=1)
    finish_reason: str | None = None


class ExtractionResult(ExtractionModel):
    """Ontology-valid Graph IR and the metadata needed to trace its extraction."""

    graph: GraphIR
    validation: ValidationResult
    teacher_metadata: TeacherMetadata


class ExtractionFailure(ExtractionModel):
    """Serializable failure details safe to return from an API or CLI."""

    code: ExtractionFailureCode
    message: str = Field(min_length=1)
    teacher_metadata: TeacherMetadata
    validation: ValidationResult | None = None
    graph: GraphIR | None = None
    details: dict[str, JsonValue] = Field(default_factory=dict)


class ExtractionServiceError(RuntimeError):
    """Raised when extraction fails at a known boundary."""

    def __init__(self, failure: ExtractionFailure) -> None:
        super().__init__(failure.message)
        self.failure = failure

    @property
    def code(self) -> ExtractionFailureCode:
        return self.failure.code

    @property
    def teacher_metadata(self) -> TeacherMetadata:
        return self.failure.teacher_metadata

    @property
    def validation(self) -> ValidationResult | None:
        return self.failure.validation


class MedicalExtractionService:
    """Run Teacher output through Graph IR parsing and deterministic validation."""

    def __init__(
        self,
        teacher: TeacherLLM,
        *,
        validator: OntologyValidator | None = None,
        clock: Callable[[], float] = perf_counter,
    ) -> None:
        self.teacher = teacher
        self.validator = validator or OntologyValidator(teacher.ontology)
        self._clock = clock

    def extract(
        self,
        medical_text: str,
        *,
        document_id: str | None = None,
    ) -> ExtractionResult:
        """Extract one document and reject every non-ontology-valid result."""
        started_at = self._clock()
        try:
            teacher_result = self.teacher.extract_with_metadata(
                medical_text,
                document_id=document_id,
            )
        except TeacherTimeoutError as exc:
            self._raise_failure(
                ExtractionFailureCode.TIMEOUT,
                "Teacher provider request timed out.",
                started_at,
                cause=exc,
            )
        except TeacherMalformedJSONError as exc:
            self._raise_failure(
                ExtractionFailureCode.MALFORMED_JSON,
                "Teacher returned malformed JSON.",
                started_at,
                cause=exc,
            )
        except TeacherCypherOutputError as exc:
            self._raise_failure(
                ExtractionFailureCode.CYPHER_OUTPUT_NOT_ALLOWED,
                "Teacher output contained forbidden Cypher content.",
                started_at,
                cause=exc,
            )
        except TeacherGraphValidationError as exc:
            self._raise_failure(
                ExtractionFailureCode.INVALID_GRAPH_IR,
                "Teacher JSON does not satisfy the Graph IR schema.",
                started_at,
                cause=exc,
            )
        except TeacherOutputError as exc:
            self._raise_failure(
                ExtractionFailureCode.INVALID_GRAPH_IR,
                "Teacher output could not be accepted as Graph IR.",
                started_at,
                cause=exc,
            )
        except TeacherProviderError as exc:
            details: dict[str, JsonValue] = {}
            if isinstance(exc, TeacherProviderHTTPError):
                details["status_code"] = exc.status_code
                if exc.request_id is not None:
                    details["request_id"] = exc.request_id
            self._raise_failure(
                ExtractionFailureCode.PROVIDER_FAILURE,
                "Teacher provider failed to produce a response.",
                started_at,
                cause=exc,
                details=details,
            )

        teacher_metadata = self._build_metadata(started_at, teacher_result)
        validation = self.validator.validate(teacher_result.graph)
        if not validation.is_valid:
            raise ExtractionServiceError(
                ExtractionFailure(
                    code=ExtractionFailureCode.ONTOLOGY_VIOLATION,
                    message="Teacher Graph IR violates the configured ontology.",
                    teacher_metadata=teacher_metadata,
                    validation=validation,
                    graph=teacher_result.graph,
                    details={"validation_error_count": len(validation.errors)},
                )
            )

        return ExtractionResult(
            graph=teacher_result.graph,
            validation=validation,
            teacher_metadata=teacher_metadata,
        )

    def _raise_failure(
        self,
        code: ExtractionFailureCode,
        message: str,
        started_at: float,
        *,
        cause: Exception,
        details: dict[str, JsonValue] | None = None,
    ) -> NoReturn:
        failure = ExtractionFailure(
            code=code,
            message=message,
            teacher_metadata=self._build_metadata(started_at),
            details=details or {},
        )
        raise ExtractionServiceError(failure) from cause

    def _build_metadata(
        self,
        started_at: float,
        result: TeacherExtractionResult | None = None,
    ) -> TeacherMetadata:
        configured_model = getattr(self.teacher.provider, "model", None)
        model = result.provider_model if result is not None else configured_model
        if not isinstance(model, str):
            model = None
        return TeacherMetadata(
            provider=self.teacher.provider.provider_name,
            model=model,
            latency_ms=max(0.0, (self._clock() - started_at) * 1000),
            prompt_version=(result.prompt_version if result else TEACHER_PROMPT_VERSION),
            finish_reason=result.finish_reason if result else None,
        )

    def close(self) -> None:
        self.teacher.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


ExtractionService = MedicalExtractionService


def create_extraction_service(
    settings: Settings | None = None,
    *,
    ontology: Ontology | None = None,
    http_client: httpx.Client | None = None,
) -> MedicalExtractionService:
    """Build the environment-configured Teacher and matching ontology validator."""
    teacher = create_teacher(settings, ontology=ontology, http_client=http_client)
    return MedicalExtractionService(
        teacher,
        validator=OntologyValidator(teacher.ontology),
    )
