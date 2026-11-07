"""FastAPI entrypoint for the MedText2KG pipeline and Clinical Workstation."""

import os
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import redis
from fastapi import Depends, FastAPI, HTTPException, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from neo4j.exceptions import GqlError
from pydantic import BaseModel

from medtext2kg.api.models import ExtractRequest, ProcessRequest
from medtext2kg.api.routes_v4 import router as router_v4
from medtext2kg.api.security import AuthenticatedUser, UserRole, get_current_user
from medtext2kg.config import Settings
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
    """Build API app with replaceable service factories for isolated E2E tests."""
    application = FastAPI(
        title="MedText2KG API",
        description="Medical Ontology-Aware Text-to-Knowledge-Graph API & Clinical Workstation",
        version="1.0.0",
    )

    # Enable CORS for frontend workstation
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Legacy Health check
    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Service health check endpoint."""
        return HealthResponse(status="ok", service="medtext2kg")

    # Kubernetes / Docker Liveness probe
    @application.get("/health/live")
    def health_live() -> dict[str, str]:
        """Liveness probe indicating API server process is alive."""
        return {"status": "live", "service": "medtext2kg"}

    # Kubernetes / Docker Readiness probe with actual connectivity checks
    @application.get("/health/ready")
    def health_ready(response: Response) -> dict[str, Any]:
        """Readiness probe verifying actual connectivity to Neo4j and Redis."""
        settings = Settings()
        components: dict[str, dict[str, Any]] = {}
        is_ready = True

        # Check Neo4j
        t0 = time.perf_counter()
        try:
            with Neo4jClient.from_settings() as client:
                client.verify_connectivity()
            components["neo4j"] = {
                "status": "ok",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        except Exception as exc:
            is_ready = False
            components["neo4j"] = {
                "status": "error",
                "error": str(exc),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        # Check Redis
        t0 = time.perf_counter()
        try:
            r_client = redis.Redis.from_url(settings.redis_url, socket_timeout=2.0)
            r_client.ping()
            components["redis"] = {
                "status": "ok",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        except Exception as exc:
            is_ready = False
            components["redis"] = {
                "status": "error",
                "error": str(exc),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        if not is_ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

        return {
            "status": "ready" if is_ready else "not_ready",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "components": components,
        }

    # Legacy V1 endpoints
    @application.post("/api/v1/extract", response_model=ExtractionResult)
    def extract(
        request: ExtractRequest,
        user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    ) -> ExtractionResult:
        """Extract and validate Graph IR without generating database commands."""
        if not user.has_role(UserRole.CLINICIAN, UserRole.SYSTEM_ADMIN):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "code": "FORBIDDEN_INSUFFICIENT_PERMISSIONS",
                    "message": "Clinician or administrator privileges required.",
                },
            )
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
    def process(
        request: ProcessRequest,
        user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    ) -> Text2KGResult:
        """Run extraction through deterministic Cypher and optional persistence."""
        if not user.has_role(UserRole.CLINICIAN, UserRole.SYSTEM_ADMIN):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "code": "FORBIDDEN_INSUFFICIENT_PERMISSIONS",
                    "message": "Clinician or administrator privileges required.",
                },
            )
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

    # Mount V4 API Routes (10 endpoints)
    application.include_router(router_v4)

    # Mount Static Web Workstation (SPA Frontend)
    frontend_dir: Path | None = None
    env_frontend = os.getenv("FRONTEND_DIR")
    if env_frontend and Path(env_frontend).is_dir():
        frontend_dir = Path(env_frontend).resolve()
    else:
        candidate_frontend = Path(__file__).resolve().parents[3] / "frontend"
        if candidate_frontend.is_dir():
            frontend_dir = candidate_frontend
        else:
            legacy_static = Path(__file__).resolve().parent / "static"
            if legacy_static.is_dir():
                frontend_dir = legacy_static

    if frontend_dir and frontend_dir.is_dir():
        application.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")
        application.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return application


app = create_app()
