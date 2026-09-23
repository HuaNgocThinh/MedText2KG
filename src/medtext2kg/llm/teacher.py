"""Medical Teacher LLM orchestration and OpenAI-compatible HTTP provider."""

import json
from types import TracebackType
from typing import Any, Self

import httpx
from pydantic import ValidationError

from medtext2kg.config import Settings, get_settings, load_teacher_config
from medtext2kg.llm.base import (
    LLMProvider,
    TeacherConfigurationError,
    TeacherConnectionError,
    TeacherCypherOutputError,
    TeacherGraphValidationError,
    TeacherMalformedJSONError,
    TeacherOutputError,
    TeacherProviderError,
    TeacherProviderHTTPError,
    TeacherTimeoutError,
)
from medtext2kg.llm.models import (
    CompletionRequest,
    CompletionResponse,
    TeacherExtractionResult,
)
from medtext2kg.llm.prompts import (
    TEACHER_PROMPT_VERSION,
    build_system_prompt,
    build_user_prompt,
)
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.ontology.models import Ontology
from medtext2kg.schemas.graph import GraphIR


class OpenAICompatibleProvider(LLMProvider):
    """Synchronous Chat Completions provider implemented with plain HTTP."""

    @property
    def provider_name(self) -> str:
        return "openai_compatible"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not base_url.strip():
            raise TeacherConfigurationError("TEACHER_BASE_URL is required")
        if not api_key.strip():
            raise TeacherConfigurationError("TEACHER_API_KEY is required")
        if not model.strip():
            raise TeacherConfigurationError("TEACHER_MODEL is required")
        if timeout <= 0:
            raise TeacherConfigurationError("TEACHER_TIMEOUT must be greater than zero")

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._api_key = api_key
        self._http_client = http_client or httpx.Client()
        self._owns_http_client = http_client is None
        self._closed = False

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        if self._closed:
            raise RuntimeError("Teacher provider is closed")

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "response_format": {"type": "json_object"},
        }
        try:
            response = self._http_client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.timeout,
            )
        except httpx.TimeoutException as exc:
            raise TeacherTimeoutError("Teacher provider request timed out") from exc
        except httpx.RequestError as exc:
            raise TeacherConnectionError("Unable to connect to the teacher provider") from exc

        if not 200 <= response.status_code < 300:
            request_id = response.headers.get("x-request-id")
            raise TeacherProviderHTTPError(response.status_code, request_id=request_id)

        return self._parse_response(response)

    @staticmethod
    def _parse_response(response: httpx.Response) -> CompletionResponse:
        try:
            data = response.json()
        except ValueError as exc:
            raise TeacherProviderError("Teacher provider returned a non-JSON response") from exc

        if not isinstance(data, dict):
            raise TeacherProviderError("Teacher provider response must be a JSON object")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise TeacherProviderError("Teacher provider response contains no completion choice")

        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        if finish_reason in {"length", "content_filter"}:
            raise TeacherProviderError(
                f"Teacher provider returned incomplete output: {finish_reason}"
            )
        message = choice.get("message")
        if not isinstance(message, dict):
            raise TeacherProviderError("Teacher provider response contains no message")
        if message.get("refusal"):
            raise TeacherProviderError("Teacher provider refused the extraction request")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise TeacherProviderError("Teacher provider returned empty completion content")

        model = data.get("model")
        return CompletionResponse(
            content=content,
            model=model if isinstance(model, str) else None,
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
        )

    def close(self) -> None:
        if self._closed:
            return
        if self._owns_http_client:
            self._http_client.close()
        self._closed = True


class TeacherLLM:
    """Provider-neutral medical extraction service returning validated Graph IR shape."""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        ontology: Ontology | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> None:
        self.provider = provider
        self.ontology = ontology or load_ontology()
        self.temperature = temperature
        self.max_tokens = max_tokens

    def extract(
        self,
        medical_text: str,
        *,
        document_id: str | None = None,
    ) -> GraphIR:
        """Extract medical text into Graph IR without producing database commands."""
        return self.extract_with_metadata(medical_text, document_id=document_id).graph

    def extract_json(
        self,
        medical_text: str,
        *,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        """Return the extracted Graph IR as a JSON-compatible dictionary."""
        graph = self.extract(medical_text, document_id=document_id)
        return graph.model_dump(mode="json", exclude_none=True)

    def extract_with_metadata(
        self,
        medical_text: str,
        *,
        document_id: str | None = None,
    ) -> TeacherExtractionResult:
        if not medical_text.strip():
            raise ValueError("medical_text must not be empty")

        request = CompletionRequest(
            system_prompt=build_system_prompt(self.ontology),
            user_prompt=build_user_prompt(medical_text, document_id=document_id),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        completion = self.provider.complete(request)
        graph = self._parse_graph(completion.content)
        if document_id is not None:
            if graph.document_id not in (None, document_id):
                raise TeacherOutputError("Teacher output changed the requested document_id")
            graph = graph.model_copy(update={"document_id": document_id})

        return TeacherExtractionResult(
            graph=graph,
            prompt_version=TEACHER_PROMPT_VERSION,
            provider_model=completion.model,
            finish_reason=completion.finish_reason,
        )

    @staticmethod
    def _parse_graph(content: str) -> GraphIR:
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            raise TeacherMalformedJSONError("Teacher output is not valid JSON") from exc
        if TeacherLLM._contains_cypher_key(payload):
            raise TeacherCypherOutputError("Teacher output must not contain Cypher")
        try:
            return GraphIR.model_validate(payload)
        except ValidationError as exc:
            raise TeacherGraphValidationError("Teacher output does not match Graph IR") from exc

    @staticmethod
    def _contains_cypher_key(value: Any) -> bool:
        if isinstance(value, dict):
            return any(
                "cypher" in str(key).casefold() or TeacherLLM._contains_cypher_key(item)
                for key, item in value.items()
            )
        if isinstance(value, list):
            return any(TeacherLLM._contains_cypher_key(item) for item in value)
        return False

    def close(self) -> None:
        self.provider.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


Teacher = TeacherLLM


def create_teacher(
    settings: Settings | None = None,
    *,
    ontology: Ontology | None = None,
    http_client: httpx.Client | None = None,
) -> TeacherLLM:
    """Build the configured teacher without exposing provider details to business code."""
    settings = settings or get_settings()
    provider_name = settings.teacher_provider.strip().casefold()
    if provider_name != "openai_compatible":
        raise TeacherConfigurationError(
            f"Unsupported TEACHER_PROVIDER: {settings.teacher_provider!r}"
        )

    base_url = settings.teacher_base_url or ""
    model = settings.teacher_model or ""
    api_key = (
        settings.teacher_api_key.get_secret_value() if settings.teacher_api_key is not None else ""
    )
    provider = OpenAICompatibleProvider(
        base_url=base_url,
        api_key=api_key,
        model=model,
        timeout=settings.teacher_timeout,
        http_client=http_client,
    )
    teacher_config = load_teacher_config()
    defaults = teacher_config.get("defaults", {})
    return TeacherLLM(
        provider,
        ontology=ontology,
        temperature=float(defaults.get("temperature", 0.0)),
        max_tokens=int(defaults.get("max_tokens", 4096)),
    )
