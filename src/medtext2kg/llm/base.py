"""Provider-neutral interfaces and errors for Teacher LLM completion."""

from abc import ABC, abstractmethod
from types import TracebackType
from typing import Self

from medtext2kg.llm.models import CompletionRequest, CompletionResponse


class TeacherError(RuntimeError):
    """Base error for teacher configuration, provider, and output failures."""


class TeacherConfigurationError(TeacherError):
    """Teacher provider settings are missing or unsupported."""


class TeacherProviderError(TeacherError):
    """The configured provider did not return a usable completion."""


class TeacherConnectionError(TeacherProviderError):
    """The provider could not be reached within the configured network policy."""


class TeacherTimeoutError(TeacherConnectionError):
    """The provider did not respond within the configured timeout."""


class TeacherProviderHTTPError(TeacherProviderError):
    """The provider returned a non-success HTTP status without exposing secrets."""

    def __init__(
        self,
        status_code: int,
        request_id: str | None = None,
        *,
        retry_after_seconds: float | None = None,
        response_error: dict[str, str | int | float | bool] | None = None,
    ) -> None:
        message = f"Teacher provider returned HTTP {status_code}"
        if request_id:
            message = f"{message} (request_id={request_id})"
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id
        self.retry_after_seconds = retry_after_seconds
        self.response_error = response_error


class TeacherOutputError(TeacherError):
    """Provider output is not valid Graph IR JSON."""


class TeacherMalformedJSONError(TeacherOutputError):
    """Provider output could not be decoded as JSON."""


class TeacherGraphValidationError(TeacherOutputError):
    """Decoded provider JSON does not satisfy the Graph IR schema."""


class TeacherCypherOutputError(TeacherOutputError):
    """Provider output contains forbidden Cypher content."""


class LLMProvider(ABC):
    """Minimal interface that keeps teacher business logic vendor-neutral."""

    @property
    def provider_name(self) -> str:
        """Stable provider label for non-secret operational metadata."""
        return type(self).__name__

    @abstractmethod
    def complete(self, request: CompletionRequest) -> CompletionResponse:
        """Return one normalized completion for the provider-neutral request."""

    def close(self) -> None:
        """Release provider resources when applicable."""

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


BaseTeacherProvider = LLMProvider
