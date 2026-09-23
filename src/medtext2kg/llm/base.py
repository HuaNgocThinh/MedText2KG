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


class TeacherProviderHTTPError(TeacherProviderError):
    """The provider returned a non-success HTTP status without exposing secrets."""

    def __init__(self, status_code: int, request_id: str | None = None) -> None:
        message = f"Teacher provider returned HTTP {status_code}"
        if request_id:
            message = f"{message} (request_id={request_id})"
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id


class TeacherOutputError(TeacherError):
    """Provider output is not valid Graph IR JSON."""


class LLMProvider(ABC):
    """Minimal interface that keeps teacher business logic vendor-neutral."""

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
