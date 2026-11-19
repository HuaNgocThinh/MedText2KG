"""Batch ingestion telemetry API (R5-04).

Security and correctness rules:
* Strict authentication + RBAC (no anonymous fallback).
* Tenant is resolved from the principal; cross-tenant jobs are reported as 404 so
  job identifiers cannot be enumerated.
* Upload size and document count limits map to 413 / 400 with stable error codes.
* Job telemetry is stored in Redis (24h TTL) and shared by every worker.
* SSE validates tenant access before the response starts, enforces a timeout and
  cleans up on client disconnect.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from redis.exceptions import RedisError

from medtext2kg.auth.dependencies import require_role
from medtext2kg.auth.models import AuthenticatedUser, UserRole
from medtext2kg.batch.batch_processor import (
    BatchDocumentItem,
    BatchInputError,
    ClinicalBatchProcessor,
    build_items_from_texts,
    sanitize_filename,
)
from medtext2kg.batch.job_store import BatchTelemetry, get_job_store, utc_now_iso
from medtext2kg.common.status import (
    TERMINAL_JOB_STATUSES,
    ErrorCode,
    JobStatus,
    TelemetryLogLevel,
)
from medtext2kg.config import get_settings
from medtext2kg.pipeline.engine_factory import EngineConfigurationError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/batch", tags=["batch-ingestion"])

_JOB_EXECUTOR: ThreadPoolExecutor | None = None
_processor: ClinicalBatchProcessor | None = None
_processor_lock = threading.Lock()
_JOB_SLOTS = threading.BoundedSemaphore(8)

CLINICAL_SAMPLE_DATA: list[dict[str, str]] = [
    {
        "doc_id": "SAMPLE-001",
        "text": (
            "Patient with acute bronchitis and productive sputum. Prescribed Amoxicillin 500mg TID."
        ),
    },
    {
        "doc_id": "SAMPLE-002",
        "text": "Individual reporting ambiguous respiratory wheezing and dyspnea.",
    },
    {
        "doc_id": "SAMPLE-003",
        "text": "Type 2 Diabetes Mellitus confirmed by HbA1c. Started on Metformin.",
    },
    {
        "doc_id": "SAMPLE-004",
        "text": "Essential hypertension managed with Lisinopril and Amlodipine.",
    },
    {
        "doc_id": "SAMPLE-005",
        "text": "Acute migraine episode treated with Sumatriptan 50mg.",
    },
]


class BatchSubmitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    texts: list[str] = Field(min_length=1)


class BatchUploadResponse(BaseModel):
    job_id: str
    status: JobStatus
    total_docs: int
    filename: str
    message: str
    tenant_id: str
    demo_mode: bool = False


class BatchTelemetryResponse(BaseModel):
    job_id: str
    tenant_id: str
    status: JobStatus
    filename: str | None = None
    total_docs: int = Field(default=0, description="Document count in the submitted batch.")
    processed_docs: int = Field(default=0, description="Documents that finished processing.")
    failed_docs: int = Field(default=0, description="Documents that failed processing.")
    committed_docs: int = Field(default=0, description="Documents with committed entities.")
    quarantined_docs: int = Field(
        default=0, description="Documents containing one or more quarantined entities."
    )
    committed_entities: int = Field(
        default=0, description="Entity count committed to the main graph."
    )
    quarantined_entities: int = Field(default=0, description="Entity count routed to quarantine.")
    success_count: int = Field(
        default=0, description="Backward-compatible alias measured in documents."
    )
    quarantine_count: int = Field(
        default=0, description="Backward-compatible alias measured in documents."
    )
    error_count: int = Field(
        default=0, description="Backward-compatible alias measured in documents."
    )
    speed_docs_per_sec: float = 0.0
    progress_percent: float = 0.0
    duration_seconds: float = 0.0
    logs: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None


class BatchJobListResponse(BaseModel):
    total_count: int
    items: list[BatchTelemetryResponse]


def http_error(status_code: int, code: ErrorCode | str, message: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"code": str(code), "message": message})


def get_processor() -> ClinicalBatchProcessor:
    global _processor
    if _processor is None:
        with _processor_lock:
            if _processor is None:
                try:
                    from medtext2kg.api.routes_v4 import get_neo4j_sink

                    _processor = ClinicalBatchProcessor(neo4j_sink=get_neo4j_sink())
                except EngineConfigurationError as exc:
                    logger.error("Batch processor unavailable: engine not configured")
                    raise http_error(
                        503,
                        ErrorCode.ENGINE_NOT_CONFIGURED,
                        "Clinical inference engine is not configured.",
                    ) from exc
    return _processor


def resolve_tenant(user: AuthenticatedUser, x_tenant_id: str | None = None) -> str:
    """Resolve the effective tenant without any wildcard escape hatch."""
    requested = (x_tenant_id or "").strip()
    if requested.upper() in {"ALL", "SYSTEM"}:
        raise http_error(400, ErrorCode.TENANT_REQUIRED, "A concrete tenant is required.")
    if user.has_role(UserRole.SYSTEM_ADMIN) and not requested:
        raise http_error(400, ErrorCode.TENANT_REQUIRED, "An explicit tenant is required.")
    if requested:
        if not user.has_tenant_access(requested):
            raise http_error(
                403,
                ErrorCode.FORBIDDEN_INSUFFICIENT_PERMISSIONS,
                "Access to the requested tenant was denied.",
            )
        return requested
    tenant = (user.tenant_id or "").strip()
    if not tenant:
        raise http_error(
            400, ErrorCode.TENANT_REQUIRED, "A tenant identifier is required for batch jobs."
        )
    return tenant


def _new_job_id() -> str:
    return f"job-{uuid4().hex}"


def _to_response(job: BatchTelemetry) -> BatchTelemetryResponse:
    return BatchTelemetryResponse(
        **job.model_dump(mode="json"),
    )


async def enforce_json_payload_limit(request: Request) -> None:
    """Reject JSON bodies over the configured limit, including chunked requests."""
    limit = get_settings().batch_max_upload_bytes
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > limit:
                raise http_error(
                    413,
                    ErrorCode.PAYLOAD_TOO_LARGE,
                    f"Payload exceeds the maximum size of {limit} bytes.",
                )
        except ValueError:
            pass
    body = await request.body()
    if len(body) > limit:
        raise http_error(
            413,
            ErrorCode.PAYLOAD_TOO_LARGE,
            f"Payload exceeds the maximum size of {limit} bytes.",
        )


def _execute_in_background(
    processor: ClinicalBatchProcessor,
    job_id: str,
    items: list[BatchDocumentItem],
    tenant_id: str,
) -> None:
    store = get_job_store()

    def runner() -> None:
        try:
            processor.execute_job(job_id, items, tenant_id=tenant_id, store=store)
        except Exception:
            logger.error("Batch job %s terminated unexpectedly", job_id)
            store.update(
                job_id,
                status=JobStatus.FAILED,
                completed_at=utc_now_iso(),
            )
            store.append_log(
                job_id,
                "Worker pool terminated unexpectedly; see service logs.",
                TelemetryLogLevel.ERROR,
            )
        finally:
            _JOB_SLOTS.release()

    global _JOB_EXECUTOR
    with _processor_lock:
        if _JOB_EXECUTOR is None:
            _JOB_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="batch-runner")
        _JOB_EXECUTOR.submit(runner)


def create_job(
    items: list[BatchDocumentItem],
    *,
    tenant_id: str,
    filename: str | None,
    user: AuthenticatedUser,
) -> BatchTelemetry:
    processor = get_processor()
    store = get_job_store()
    job_id = _new_job_id()
    telemetry = BatchTelemetry(
        job_id=job_id,
        tenant_id=tenant_id,
        status=JobStatus.PENDING,
        filename=filename,
        total_docs=len(items),
    )
    if not _JOB_SLOTS.acquire(blocking=False):
        raise http_error(503, "BATCH_QUEUE_FULL", "Batch worker capacity is exhausted.")
    try:
        store.create(telemetry)
        store.append_log(job_id, f"Job accepted: {len(items)} documents queued.")
        _execute_in_background(processor, job_id, items, tenant_id)
    except Exception:
        _JOB_SLOTS.release()
        store.update(job_id, status=JobStatus.FAILED, completed_at=utc_now_iso())
        raise
    return telemetry


def _authorize_job_access(job: BatchTelemetry | None, tenant_id: str) -> BatchTelemetry:
    if job is None or job.tenant_id != tenant_id:
        raise http_error(404, ErrorCode.JOB_NOT_FOUND, "Batch job not found.")
    return job


@router.get("/sample")
def download_sample(
    user: Annotated[AuthenticatedUser, Depends(require_role(UserRole.CLINICIAN))],
) -> dict[str, Any]:
    """Return the synthetic sample batch payload (requires clinical role)."""
    return {
        "filename": "clinical_batch_sample.json",
        "demo_mode": get_settings().demo_mode,
        "records": CLINICAL_SAMPLE_DATA,
        "requested_by": user.user_id,
    }


@router.post("/submit", response_model=BatchUploadResponse, status_code=202)
async def submit_narratives(
    payload: BatchSubmitRequest,
    request: Request,
    user: Annotated[AuthenticatedUser, Depends(require_role(UserRole.CLINICIAN))],
) -> BatchUploadResponse:
    """Submit a JSON array of clinical narratives as a batch job."""
    settings = get_settings()
    await enforce_json_payload_limit(request)
    tenant_id = resolve_tenant(user, request.headers.get("X-Tenant-ID"))
    if len(payload.texts) > settings.batch_max_documents:
        raise http_error(
            400,
            ErrorCode.BATCH_LIMIT_EXCEEDED,
            f"Batch exceeds the maximum of {settings.batch_max_documents} documents.",
        )
    try:
        items = build_items_from_texts(payload.texts)
    except BatchInputError as exc:
        raise http_error(400, exc.code, "Batch payload was rejected.") from exc

    telemetry = create_job(items, tenant_id=tenant_id, filename=None, user=user)
    return BatchUploadResponse(
        job_id=telemetry.job_id,
        status=telemetry.status,
        total_docs=telemetry.total_docs,
        filename="narrative-payload.json",
        message="Batch job accepted and queued for processing.",
        tenant_id=tenant_id,
        demo_mode=settings.demo_mode,
    )


@router.post("/upload", response_model=BatchUploadResponse, status_code=202)
async def upload_batch_file(
    request: Request,
    user: Annotated[AuthenticatedUser, Depends(require_role(UserRole.CLINICIAN))],
    file: Annotated[UploadFile, File()],
) -> BatchUploadResponse:
    """Upload a .json/.jsonl/.csv clinical batch file."""
    settings = get_settings()
    tenant_id = resolve_tenant(user, request.headers.get("X-Tenant-ID"))
    safe_name = sanitize_filename(file.filename)

    content = await file.read(settings.batch_max_upload_bytes + 1)
    if len(content) > settings.batch_max_upload_bytes:
        raise http_error(
            413,
            ErrorCode.PAYLOAD_TOO_LARGE,
            f"Upload exceeds the maximum size of {settings.batch_max_upload_bytes} bytes.",
        )

    processor = await asyncio.to_thread(get_processor)
    try:
        items = await asyncio.to_thread(processor.parse_input_file, content, safe_name)
    except BatchInputError as exc:
        status_code = 413 if exc.code == ErrorCode.PAYLOAD_TOO_LARGE.value else 400
        raise http_error(status_code, exc.code, "Batch file was rejected.") from exc

    telemetry = await asyncio.to_thread(
        create_job, items, tenant_id=tenant_id, filename=safe_name, user=user
    )
    return BatchUploadResponse(
        job_id=telemetry.job_id,
        status=telemetry.status,
        total_docs=telemetry.total_docs,
        filename=safe_name,
        message="Batch file accepted and queued for processing.",
        tenant_id=tenant_id,
        demo_mode=settings.demo_mode,
    )


@router.get("/status/{job_id}", response_model=BatchTelemetryResponse)
def get_batch_status(
    job_id: str,
    request: Request,
    user: Annotated[AuthenticatedUser, Depends(require_role(UserRole.CLINICIAN))],
) -> BatchTelemetryResponse:
    tenant_id = resolve_tenant(user, request.headers.get("X-Tenant-ID"))
    job = _authorize_job_access(get_job_store().get(job_id), tenant_id)
    return _to_response(job)


@router.get("/jobs", response_model=BatchJobListResponse)
def list_batch_jobs(
    request: Request,
    user: Annotated[AuthenticatedUser, Depends(require_role(UserRole.CLINICIAN))],
    limit: int = Query(default=20, ge=1, le=100),
) -> BatchJobListResponse:
    tenant_id = resolve_tenant(user, request.headers.get("X-Tenant-ID"))
    store = get_job_store()
    jobs = [
        job
        for job_id in store.list_job_ids(tenant_id=tenant_id, limit=None)
        if (job := store.get(job_id)) is not None
    ]
    jobs.sort(key=lambda j: j.created_at, reverse=True)
    return BatchJobListResponse(
        total_count=len(jobs), items=[_to_response(j) for j in jobs[:limit]]
    )


@router.get("/stream/{job_id}")
async def stream_batch_telemetry(
    job_id: str,
    request: Request,
    user: Annotated[AuthenticatedUser, Depends(require_role(UserRole.CLINICIAN))],
) -> StreamingResponse:
    """Server-Sent Events telemetry stream with tenant check and bounded lifetime."""
    settings = get_settings()
    tenant_id = resolve_tenant(user, request.headers.get("X-Tenant-ID"))
    store = get_job_store()
    _authorize_job_access(await asyncio.to_thread(store.get, job_id), tenant_id)

    timeout_seconds = settings.sse_stream_timeout_seconds
    poll_interval = 0.5

    async def event_generator():
        deadline = time.monotonic() + timeout_seconds
        last_payload: str | None = None
        try:
            while True:
                if await request.is_disconnected():
                    logger.debug("SSE client disconnected for job %s", job_id)
                    break
                job = await asyncio.to_thread(store.get, job_id)
                if job is None or job.tenant_id != tenant_id:
                    yield _sse(
                        "error",
                        {"code": ErrorCode.JOB_NOT_FOUND.value, "message": "Job not found."},
                    )
                    break
                payload = json.dumps(job.model_dump(mode="json"), default=str)
                if payload != last_payload:
                    last_payload = payload
                    yield _sse("progress", job.model_dump(mode="json"))
                if str(job.status) in TERMINAL_JOB_STATUSES:
                    yield _sse("complete", job.model_dump(mode="json"))
                    break
                if time.monotonic() > deadline:
                    yield _sse(
                        "timeout",
                        {
                            "code": "STREAM_TIMEOUT",
                            "message": "Telemetry stream reached its time limit.",
                        },
                    )
                    break
                await asyncio.sleep(poll_interval)
        except RedisError:
            yield _sse(
                "error",
                {"code": "REDIS_UNAVAILABLE", "message": "Telemetry storage is unavailable."},
            )
        finally:
            logger.debug("SSE stream closed for job %s", job_id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def close_shared_resources() -> None:
    global _JOB_EXECUTOR, _processor
    with _processor_lock:
        executor = _JOB_EXECUTOR
        _JOB_EXECUTOR = None
        _processor = None
    if executor is not None:
        executor.shutdown(wait=True)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"
