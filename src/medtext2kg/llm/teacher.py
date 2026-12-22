"""Medical Teacher LLM orchestration and OpenAI-compatible HTTP provider."""

import json
import math
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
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
        self._http_client = (
            http_client if http_client is not None else httpx.Client(trust_env=False)
        )
        self._owns_http_client = http_client is None
        self._closed = False

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        if self._closed:
            raise RuntimeError("Teacher provider is closed")

        response_format: dict[str, Any] = {"type": "json_object"}
        if request.response_schema is not None:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": request.response_schema_name,
                    "strict": True,
                    "schema": request.response_schema,
                },
            }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "response_format": response_format,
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
            retry_after = response.headers.get("Retry-After") or response.headers.get("retry-after")
            raise TeacherProviderHTTPError(
                response.status_code,
                request_id=request_id,
                retry_after_seconds=self._parse_retry_after(retry_after),
                response_error=self._safe_response_error(response),
            )

        return self._parse_response(response)

    @staticmethod
    def _parse_retry_after(value: str | None) -> float | None:
        """Parse Retry-After delta seconds or an HTTP date into a non-negative delay."""
        if value is None or not value.strip():
            return None
        try:
            seconds = float(value)
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(value)
            except (TypeError, ValueError, OverflowError):
                return None
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
        if not math.isfinite(seconds):
            return None
        return max(0.0, seconds)

    def _safe_response_error(
        self,
        response: httpx.Response,
    ) -> dict[str, str | int | float | bool] | None:
        """Keep only allowlisted scalar error fields and redact credential-like text."""
        try:
            payload = response.json()
        except ValueError:
            return None
        if not isinstance(payload, dict):
            return None
        error = payload.get("error")
        if isinstance(error, str):
            return {"message": self._redact_provider_text(error)}
        if not isinstance(error, dict):
            return None

        safe_error: dict[str, str | int | float | bool] = {}
        for key in ("code", "status", "type", "message"):
            value = error.get(key)
            if isinstance(value, str):
                safe_error[key] = self._redact_provider_text(value)
            elif type(value) in (int, float, bool):
                safe_error[key] = value
        return safe_error or None

    def _redact_provider_text(self, value: str) -> str:
        redacted = value.replace(self._api_key, "[REDACTED]") if self._api_key else value
        redacted = re.sub(
            r"(?i)authorization\s*[:=]\s*bearer\s+[^\s,;]+",
            "[REDACTED]",
            redacted,
        )
        redacted = re.sub(
            r"(?i)\b(api[-_ ]?key|access[-_ ]?token|secret|password)\s*[:=]\s*[^\s,;]+",
            r"\1=[REDACTED]",
            redacted,
        )
        return redacted[:1000]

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
        usage = data.get("usage")
        usage = usage if isinstance(usage, dict) else {}

        def token_count(*keys: str) -> int | None:
            for key in keys:
                value = usage.get(key)
                if type(value) is int and value >= 0:
                    return value
            return None

        return CompletionResponse(
            content=content,
            model=model if isinstance(model, str) else None,
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
            input_tokens=token_count("prompt_tokens", "input_tokens"),
            output_tokens=token_count("completion_tokens", "output_tokens"),
            total_tokens=token_count("total_tokens"),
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

        completion = self.complete_prompt(
            system_prompt=build_system_prompt(self.ontology),
            user_prompt=build_user_prompt(medical_text, document_id=document_id),
        )
        graph = self.parse_graph(completion.content)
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

    def complete_prompt(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, Any] | None = None,
        response_schema_name: str = "graph_ir",
    ) -> CompletionResponse:
        """Run one provider-neutral prompt with this Teacher's generation settings."""
        request = CompletionRequest(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            response_schema=response_schema,
            response_schema_name=response_schema_name,
        )
        return self.provider.complete(request)

    @staticmethod
    def parse_graph(content: str) -> GraphIR:
        """Parse untrusted completion text through the existing GraphIR boundary."""
        return TeacherLLM._parse_graph(content)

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
            diagnostics = TeacherLLM._format_graph_validation_errors(exc)
            raise TeacherGraphValidationError(
                f"Teacher output does not match Graph IR: {diagnostics}"
            ) from exc

    @staticmethod
    def _format_graph_validation_errors(error: ValidationError) -> str:
        """Summarize field paths and failure types without echoing input values."""
        issues = error.errors(
            include_url=False,
            include_context=False,
            include_input=False,
        )
        summaries = []
        for issue in issues[:8]:
            path = "$"
            for part in issue["loc"]:
                path += f"[{part}]" if isinstance(part, int) else f".{part}"
            summaries.append(f"{path}: {issue['msg']} ({issue['type']})")
        if len(issues) > len(summaries):
            summaries.append(f"{len(issues) - len(summaries)} additional error(s)")
        return "; ".join(summaries)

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
