"""FastAPI entrypoint for the MedText2KG pipeline and Clinical Workstation."""

import asyncio
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager
from datetime import datetime, timezone
from typing import Annotated, Any

import redis
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from neo4j.exceptions import GqlError
from pydantic import BaseModel

from medtext2kg.api.models import ExtractRequest, ProcessRequest
from medtext2kg.api.request_limits import BatchPayloadLimitMiddleware
from medtext2kg.api.routes_batch import router as router_batch
from medtext2kg.api.routes_quarantine import router as router_quarantine
from medtext2kg.api.routes_rag import router as router_rag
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


@asynccontextmanager
async def lifespan(application: FastAPI):
    from medtext2kg.api import routes_batch, routes_quarantine, routes_rag, routes_v4
    from medtext2kg.auth.jwt_validator import get_jwt_validator
    from medtext2kg.batch.job_store import get_job_store, reset_job_store
    from medtext2kg.pipeline.engine_factory import (
        get_shared_student_model,
        reset_shared_student_model,
    )

    try:
        get_jwt_validator()
        _, mode = await asyncio.to_thread(get_shared_student_model)
        application.state.engine_mode = mode
        store = get_job_store()
        store.start()
        store.mark_interrupted_jobs_failed()
        yield
    finally:
        await asyncio.to_thread(routes_batch.close_shared_resources)
        routes_quarantine.reset_adjudicator()
        routes_v4.close_shared_resources()
        routes_rag.close_shared_resources()
        reset_job_store()
        reset_shared_student_model()


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str
    service: str
    demo_mode: bool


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
        lifespan=lifespan,
    )

    @application.exception_handler(RequestValidationError)
    async def validate_clinical_request(request: Request, exc: RequestValidationError):
        if request.url.path.startswith(
            ("/api/v1/batch/", "/api/v1/quarantine/")
        ) or request.url.path in {"/api/v1/batch", "/api/v1/jobs/submit"}:
            return JSONResponse(
                status_code=400,
                content={
                    "detail": {
                        "code": "VALIDATION_FAILED",
                        "message": "Clinical request was rejected.",
                    }
                },
            )
        return await request_validation_exception_handler(request, exc)

    @application.exception_handler(redis.RedisError)
    async def redis_unavailable(_request, _exc):
        return JSONResponse(
            status_code=503,
            content={
                "detail": {
                    "code": "REDIS_UNAVAILABLE",
                    "message": "Job storage is temporarily unavailable.",
                }
            },
        )

    # Keep CORS outermost so early middleware responses, including 413 payload
    # rejections, retain the same cross-origin response headers as routes.
    application.add_middleware(BatchPayloadLimitMiddleware)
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
        return HealthResponse(status="ok", service="medtext2kg", demo_mode=Settings().demo_mode)

    # Kubernetes / Docker Liveness probe
    @application.get("/health/live")
    def health_live() -> dict[str, str | bool]:
        """Liveness probe indicating API server process is alive."""
        return {"status": "live", "service": "medtext2kg", "demo_mode": Settings().demo_mode}

    # Kubernetes / Docker Readiness probe with actual connectivity checks
    @application.get("/health/ready")
    def health_ready(response: Response) -> dict[str, Any]:
        """Readiness probe verifying connectivity and required schema invariants."""
        settings = Settings()
        components: dict[str, dict[str, Any]] = {}
        is_ready = True

        # Check Neo4j
        t0 = time.perf_counter()
        try:
            with Neo4jClient.from_settings() as client:
                client.verify_connectivity()
                client.verify_required_schema(include_indexes=True)
            components["neo4j"] = {
                "status": "ok",
                "schema_validated": True,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        except Exception:
            is_ready = False
            components["neo4j"] = {
                "status": "error",
                "error": "Service connectivity check failed.",
                "schema_validated": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        # Check Redis
        t0 = time.perf_counter()
        try:
            with redis.Redis.from_url(
                settings.redis_url, socket_timeout=2.0, socket_connect_timeout=2.0
            ) as r_client:
                r_client.ping()
            components["redis"] = {
                "status": "ok",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        except Exception:
            is_ready = False
            components["redis"] = {
                "status": "error",
                "error": "Service connectivity check failed.",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        if not is_ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

        return {
            "status": "ready" if is_ready else "not_ready",
            "demo_mode": settings.demo_mode,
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

    # Mount R5 Clinical GraphRAG Routes (R5-03)
    application.include_router(router_rag)

    # Mount R5 Batch Ingestion Telemetry & Quarantine HITL Routes (R5-04)
    application.include_router(router_batch)
    application.include_router(router_quarantine)

    return application


app = create_app()
