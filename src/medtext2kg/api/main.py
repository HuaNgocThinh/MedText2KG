"""FastAPI entrypoint for the Release 1 MedText2KG pipeline."""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager

from fastapi import FastAPI, HTTPException, status
from neo4j.exceptions import GqlError
from pydantic import BaseModel

from medtext2kg.api.models import ExtractRequest, ProcessRequest
from medtext2kg.cypher.generator import CypherGenerationError
from medtext2kg.graph.client import Neo4jClient, Neo4jConfigurationError
from medtext2kg.llm.base import TeacherConfigurationError
from medtext2kg.services.extraction import (
    ExtractionFailureCode,
    ExtractionResult,
    ExtractionServiceError,
    MedicalExtractionService,
    create_extraction_service,
)
from medtext2kg.services.text2kg import (
    PersistenceNotConfiguredError,
    Text2KGResult,
    Text2KGService,
    create_text2kg_service,
)


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str
    service: str


ExtractionServiceFactory = Callable[[], AbstractContextManager[MedicalExtractionService]]
Text2KGServiceFactory = Callable[[bool], AbstractContextManager[Text2KGService]]


@contextmanager
def default_extraction_service_factory() -> Iterator[MedicalExtractionService]:
    with create_extraction_service() as service:
        yield service


@contextmanager
def default_text2kg_service_factory(persist: bool) -> Iterator[Text2KGService]:
    if not persist:
        with create_text2kg_service() as service:
            yield service
        return

    with Neo4jClient.from_settings() as client:
        with create_text2kg_service(neo4j_client=client) as service:
            yield service


def _extraction_http_error(exc: ExtractionServiceError) -> HTTPException:
    status_code = {
        ExtractionFailureCode.TIMEOUT: status.HTTP_504_GATEWAY_TIMEOUT,
        ExtractionFailureCode.PROVIDER_FAILURE: status.HTTP_502_BAD_GATEWAY,
        ExtractionFailureCode.MALFORMED_JSON: status.HTTP_502_BAD_GATEWAY,
        ExtractionFailureCode.INVALID_GRAPH_IR: status.HTTP_502_BAD_GATEWAY,
        ExtractionFailureCode.CYPHER_OUTPUT_NOT_ALLOWED: status.HTTP_502_BAD_GATEWAY,
        ExtractionFailureCode.ONTOLOGY_VIOLATION: status.HTTP_502_BAD_GATEWAY,
    }[exc.code]
    return HTTPException(
        status_code=status_code,
        detail=exc.failure.model_dump(mode="json", exclude_none=True),
    )


def _service_unavailable(code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={"code": code, "message": message},
    )


def create_app(
    *,
    extraction_service_factory: ExtractionServiceFactory = default_extraction_service_factory,
    text2kg_service_factory: Text2KGServiceFactory = default_text2kg_service_factory,
) -> FastAPI:
    """Build an API app with replaceable service factories for isolated E2E tests."""
    application = FastAPI(
        title="MedText2KG API",
        description="Medical Ontology-Aware Text-to-Knowledge-Graph API",
        version="1.0.0",
    )

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Service health check endpoint."""
        return HealthResponse(status="ok", service="medtext2kg")

    @application.post("/api/v1/extract", response_model=ExtractionResult)
    def extract(request: ExtractRequest) -> ExtractionResult:
        """Extract and validate Graph IR without generating database commands."""
        try:
            with extraction_service_factory() as service:
                return service.extract(request.text, document_id=request.document_id)
        except ExtractionServiceError as exc:
            raise _extraction_http_error(exc) from exc
        except TeacherConfigurationError as exc:
            raise _service_unavailable(
                "TEACHER_CONFIGURATION_ERROR",
                "Teacher service is not configured.",
            ) from exc

    @application.post("/api/v1/process", response_model=Text2KGResult)
    def process(request: ProcessRequest) -> Text2KGResult:
        """Run extraction through deterministic Cypher and optional persistence."""
        try:
            with text2kg_service_factory(request.persist) as service:
                return service.process(
                    request.text,
                    persist=request.persist,
                    document_id=request.document_id,
                )
        except ExtractionServiceError as exc:
            raise _extraction_http_error(exc) from exc
        except TeacherConfigurationError as exc:
            raise _service_unavailable(
                "TEACHER_CONFIGURATION_ERROR",
                "Teacher service is not configured.",
            ) from exc
        except (PersistenceNotConfiguredError, Neo4jConfigurationError) as exc:
            raise _service_unavailable(
                "PERSISTENCE_NOT_CONFIGURED",
                "Neo4j persistence is not configured.",
            ) from exc
        except GqlError as exc:
            raise _service_unavailable(
                "NEO4J_UNAVAILABLE",
                "Neo4j persistence is unavailable.",
            ) from exc
        except CypherGenerationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "code": "CYPHER_GENERATION_FAILED",
                    "message": "Validated Graph IR could not be converted to Cypher.",
                },
            ) from exc

    return application


app = create_app()
