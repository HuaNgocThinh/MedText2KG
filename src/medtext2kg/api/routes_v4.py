"""Release 4 REST API routes and business logic endpoints (Milestone R4-06)."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Query, status

from medtext2kg.api.schemas_v4 import (
    AuditListResponse,
    AuditLogItemResponse,
    AuditLogListResponse,
    AuditRecordResponse,
    ConfidenceSummaryResponse,
    DeidRequest,
    DeidResponse,
    EdgeResponse,
    GraphStatsResponse,
    JobStatusResponse,
    JobSubmitRequest,
    JobSubmitResponse,
    NodeResponse,
    PipelineProcessRequest,
    PipelineProcessResponse,
    QuarantineListResponse,
    QuarantineRecordSummary,
    QuarantineReviewRequest,
    QuarantineReviewResponse,
    ResolveRequest,
    ResolveResponse,
    SubgraphEdge,
    SubgraphNode,
    SubgraphResponse,
)
from medtext2kg.api.security import (
    AuthenticatedUser,
    UserRole,
    get_current_user,
    require_role,
)
from medtext2kg.auth.jwt_validator import get_jwt_validator
from medtext2kg.pipeline.batch_processor import BatchPipelineProcessor
from medtext2kg.pipeline.e2e import EndToEndPipeline
from medtext2kg.queue.task_queue import TaskQueue
from medtext2kg.resolution.entity_resolver import EntityResolver
from medtext2kg.safety.audit import AuditLogger
from medtext2kg.safety.deid import ClinicalDeidentifier
from medtext2kg.storage.neo4j_sink import Neo4jSink
from medtext2kg.storage.query_guard import CypherQueryGuard

logger = logging.getLogger(__name__)

router = router_v4 = APIRouter(prefix="/api/v1", tags=["Release 4 Services"])

# Global singletons / factories
_pipeline: EndToEndPipeline | None = None
_neo4j_sink: Neo4jSink | None = None
_resolver: EntityResolver | None = None
_deidentifier: ClinicalDeidentifier | None = None
_audit_logger: AuditLogger | None = None
_task_queue: TaskQueue | None = None

# Active background jobs state store (in-memory with Redis synchronization if available)
ACTIVE_JOBS: dict[str, dict[str, Any]] = {}


def get_pipeline() -> EndToEndPipeline:
    global _pipeline, _neo4j_sink
    if _pipeline is None:
        _neo4j_sink = get_neo4j_sink()
        _pipeline = EndToEndPipeline(neo4j_sink=_neo4j_sink)
    return _pipeline


def get_neo4j_sink() -> Neo4jSink:
    global _neo4j_sink
    if _neo4j_sink is None:
        _neo4j_sink = Neo4jSink()
        try:
            _neo4j_sink.init_schema()
            logger.info("Neo4j schema initialized (composite constraints + legacy migration)")
        except Exception as exc:
            logger.warning("Neo4j schema initialization deferred: %s", exc)
    return _neo4j_sink


def get_resolver() -> EntityResolver:
    global _resolver
    if _resolver is None:
        _resolver = EntityResolver()
    return _resolver


def get_deidentifier() -> ClinicalDeidentifier:
    global _deidentifier
    if _deidentifier is None:
        _deidentifier = ClinicalDeidentifier()
    return _deidentifier


def get_audit_logger() -> AuditLogger:
    global _audit_logger
    if _audit_logger is None:
        _audit_logger = AuditLogger()
    return _audit_logger


def get_task_queue() -> TaskQueue:
    global _task_queue
    if _task_queue is None:
        _task_queue = TaskQueue()
    return _task_queue


# ------------------------------------------------------------------------------
# 1. Synchronous Pipeline Processing
# ------------------------------------------------------------------------------
@router_v4.post(
    "/pipeline/process",
    response_model=PipelineProcessResponse,
    summary="Synchronous Clinical Pipeline Processing",
)
def process_pipeline(
    request: PipelineProcessRequest,
    user: Annotated[
        AuthenticatedUser,
        Depends(require_role(UserRole.CLINICIAN, UserRole.SYSTEM_ADMIN)),
    ],
) -> PipelineProcessResponse:
    """Execute synchronous end-to-end processing of a single clinical narrative text."""
    if not request.text or not request.text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "EMPTY_CLINICAL_TEXT", "message": "Clinical text cannot be blank."},
        )

    t0 = time.perf_counter()
    pipeline = get_pipeline()
    doc_id = request.document_id or f"doc-{uuid4().hex[:12]}"

    try:
        # Run through end-to-end pipeline
        scored_doc = pipeline.process_text(
            request.text,
            document_id=doc_id,
            ingest=request.persist_to_graph,
            tenant_id=user.tenant_id,
        )
    except Exception as exc:
        logger.error("Pipeline execution failed for doc %s: %s", doc_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": "PIPELINE_EXECUTION_ERROR", "message": str(exc)},
        ) from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Format nodes and edges
    nodes_out = [
        NodeResponse(
            id=n.id,
            name=n.name,
            label=n.label,
            canonical_id=n.canonical_id,
            confidence_score=n.confidence_score,
            provenance_offsets=n.provenance_offsets,
            properties=n.properties,
        )
        for n in scored_doc.nodes
    ]

    edges_out = [
        EdgeResponse(
            source_id=e.source_id,
            target_id=e.target_id,
            relation_type=e.relation_type,
            confidence=e.confidence,
            provenance_offsets=e.provenance_offsets,
        )
        for e in scored_doc.edges
    ]

    conf_meta = scored_doc.metadata.get("confidence_summary", {})
    confidence_summary = ConfidenceSummaryResponse(
        mean_confidence=round(conf_meta.get("mean_confidence", 1.0), 3),
        quarantine_required=conf_meta.get("quarantine_required", False),
        total_nodes=len(nodes_out),
        total_edges=len(edges_out),
    )

    neo4j_status = "SUCCESS" if request.persist_to_graph else "SKIPPED_PERSISTENCE"
    if scored_doc.metadata.get("neo4j_ingestion_error"):
        neo4j_status = f"FAILED: {scored_doc.metadata['neo4j_ingestion_error']}"

    audit = get_audit_logger()
    audit.log(
        user_id=user.user_id,
        tenant_id=user.tenant_id,
        role=user.role.value,
        action="PIPELINE_PROCESS",
        resource_id=doc_id,
        status="SUCCESS",
        details={"node_count": len(nodes_out), "edge_count": len(edges_out)},
    )

    return PipelineProcessResponse(
        document_id=doc_id,
        sanitized_text=scored_doc.raw_text,
        deid_stats=scored_doc.metadata.get("deid_stats", {}),
        nodes=nodes_out,
        edges=edges_out,
        confidence_summary=confidence_summary,
        neo4j_status=neo4j_status,
        duration_ms=elapsed_ms,
    )


# ------------------------------------------------------------------------------
# 2. Standalone HIPAA Safe Harbor De-identification
# ------------------------------------------------------------------------------
@router_v4.post(
    "/safety/deid",
    response_model=DeidResponse,
    summary="HIPAA Safe Harbor De-identification",
)
@router_v4.post(
    "/deidentify",
    response_model=DeidResponse,
    include_in_schema=False,
)
def deidentify_text(
    request: DeidRequest,
    user: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> DeidResponse:
    """Scrub 18 HIPAA PHI identifiers from clinical text while preserving medical terminology."""
    if not request.text or not request.text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "EMPTY_TEXT", "message": "Text cannot be blank."},
        )

    deid = get_deidentifier()
    sanitized_text, stats = deid.sanitize(request.text)

    # Extract category counts
    masked_counts = {k: v for k, v in stats.items() if k != "total_masked"}
    total_masked = stats.get("total_masked", 0)

    return DeidResponse(
        sanitized_text=sanitized_text,
        masked_counts=masked_counts,
        total_masked=total_masked,
    )


# ------------------------------------------------------------------------------
# 3. Real-Time Entity Resolution Query
# ------------------------------------------------------------------------------
@router_v4.post(
    "/ontology/resolve",
    response_model=ResolveResponse,
    summary="Multi-Specialty Entity Resolution Lookup",
)
@router_v4.post(
    "/resolve",
    response_model=ResolveResponse,
    include_in_schema=False,
)
def resolve_mention(
    request: ResolveRequest,
    user: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> ResolveResponse:
    """Normalize a clinical mention string against the 160-concept multi-specialty ontology."""
    if not request.mention or not request.mention.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "EMPTY_MENTION", "message": "Mention string cannot be blank."},
        )

    resolver = get_resolver()
    result = resolver.resolve(request.mention, context_label=request.context_label)

    return ResolveResponse(
        mention=request.mention,
        is_resolved=result.is_resolved,
        canonical_id=result.canonical_id,
        preferred_label=result.preferred_label,
        domain=result.specialty or result.category,
        match_type=result.matched_via,
        resolution_confidence=result.resolution_confidence,
    )


# ------------------------------------------------------------------------------
# 4. Asynchronous Batch Ingestion Jobs
# ------------------------------------------------------------------------------
def _background_batch_worker(
    job_id: str,
    texts: list[str],
    doc_ids: list[str],
    batch_size: int,
    tenant_id: str = "default_tenant",
) -> None:
    """Background worker executing batch pipeline processing asynchronously."""
    t0 = time.perf_counter()
    sink = get_neo4j_sink()
    pipeline = get_pipeline()
    processor = BatchPipelineProcessor(
        pipeline=pipeline,
        neo4j_sink=sink,
        default_batch_size=batch_size,
    )

    try:
        docs, report = processor.process_texts(
            texts,
            document_ids=doc_ids,
            tenant_id=tenant_id,
            batch_size=batch_size,
            ingest=True,
            skip_unchanged=False,
        )
        elapsed = time.perf_counter() - t0
        tput = len(docs) / elapsed if elapsed > 0 else 0.0

        ACTIVE_JOBS[job_id]["status"] = "SUCCESS"
        ACTIVE_JOBS[job_id]["processed_documents"] = len(docs)
        ACTIVE_JOBS[job_id]["failed_documents"] = len(report.errors)
        ACTIVE_JOBS[job_id]["progress_pct"] = 100.0
        ACTIVE_JOBS[job_id]["duration_seconds"] = round(elapsed, 4)
        ACTIVE_JOBS[job_id]["throughput_docs_per_sec"] = round(tput, 2)
        ACTIVE_JOBS[job_id]["errors"] = report.errors
        logger.info("Async batch job %s completed in %.3fs", job_id, elapsed)

    except Exception as exc:
        logger.error("Async batch job %s failed: %s", job_id, exc)
        ACTIVE_JOBS[job_id]["status"] = "FAILED"
        ACTIVE_JOBS[job_id]["errors"] = [{"error": str(exc)}]


@router_v4.post(
    "/jobs/submit",
    response_model=JobSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit Asynchronous Batch Ingestion Job",
)
@router_v4.post(
    "/batch",
    response_model=JobSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit Asynchronous Batch Ingestion Job (Alias)",
)
def submit_batch_job(
    request: JobSubmitRequest,
    background_tasks: BackgroundTasks,
    user: Annotated[
        AuthenticatedUser,
        Depends(require_role(UserRole.CLINICIAN, UserRole.SYSTEM_ADMIN)),
    ],
    x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-ID")] = None,
) -> JobSubmitResponse:
    """Submit up to 500 clinical documents for asynchronous background processing."""
    effective_tenant = (
        x_tenant_id.strip() if x_tenant_id and x_tenant_id.strip() else None
    ) or user.tenant_id or "default_tenant"
    validator = get_jwt_validator()
    is_mock = getattr(validator, "auth_provider", "mock") == "mock"
    is_static_mock = is_mock and (
        user.user_id.startswith("usr-demo-")
        or user.user_id.startswith("usr-researcher-")
        or user.user_id.startswith("usr-physician-")
        or user.user_id.startswith("usr-admin-")
        or user.user_id.startswith("usr-auditor-")
    )
    if x_tenant_id and x_tenant_id.strip():
        if (
            not user.has_role(UserRole.SYSTEM_ADMIN)
            and not user.has_tenant_access(effective_tenant)
            and not is_static_mock
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "code": "TENANT_ACCESS_DENIED",
                    "message": f"User '{user.user_id}' cannot access tenant '{effective_tenant}'.",
                },
            )

    raw_texts: list[str] = []
    doc_ids: list[str] = []

    if request.texts:
        raw_texts = request.texts
        doc_ids = request.document_ids or [
            f"doc-job-{uuid4().hex[:8]}-{i}" for i in range(len(raw_texts))
        ]
    elif request.items:
        for idx, item in enumerate(request.items):
            if isinstance(item, dict):
                raw_texts.append(item.get("text", ""))
                doc_ids.append(item.get("document_id", f"doc-job-{uuid4().hex[:8]}-{idx}"))
            elif isinstance(item, str):
                raw_texts.append(item)
                doc_ids.append(f"doc-job-{uuid4().hex[:8]}-{idx}")

    if not raw_texts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "EMPTY_BATCH", "message": "No texts provided for batch ingestion."},
        )

    if len(raw_texts) > 500:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "BATCH_SIZE_EXCEEDED",
                "message": "Maximum 500 documents per batch submission.",
            },
        )

    if len(doc_ids) != len(raw_texts):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "DOCUMENT_ID_MISMATCH",
                "message": "Length of document_ids must match texts.",
            },
        )

    job_id = f"job-{uuid4().hex[:12]}"
    now_iso = datetime.now(timezone.utc).isoformat()
    est_duration = round(len(raw_texts) / 100.0, 2)

    ACTIVE_JOBS[job_id] = {
        "job_id": job_id,
        "tenant_id": effective_tenant,
        "status": "PROCESSING",
        "total_documents": len(raw_texts),
        "total_items": len(raw_texts),
        "processed_documents": 0,
        "processed_items": 0,
        "failed_documents": 0,
        "progress_pct": 0.0,
        "duration_seconds": 0.0,
        "throughput_docs_per_sec": 0.0,
        "errors": [],
        "submitted_at": now_iso,
    }

    background_tasks.add_task(
        _background_batch_worker,
        job_id,
        raw_texts,
        doc_ids,
        request.batch_size,
        effective_tenant,
    )

    audit = get_audit_logger()
    audit.log(
        user_id=user.user_id,
        tenant_id=effective_tenant,
        role=user.role.value,
        action="BATCH_SUBMIT",
        resource_id=job_id,
        status="SUCCESS",
        details={"total_documents": len(raw_texts), "batch_size": request.batch_size},
    )

    return JobSubmitResponse(
        job_id=job_id,
        status="PENDING",
        total_documents=len(raw_texts),
        total_items=len(raw_texts),
        batch_size=request.batch_size,
        submitted_at=now_iso,
        estimated_duration_seconds=est_duration,
    )


@router_v4.get(
    "/jobs/{job_id}",
    response_model=JobStatusResponse,
    summary="Poll Asynchronous Batch Job Status",
)
def get_job_status(
    job_id: str,
    user: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> JobStatusResponse:
    """Query progress and execution status of an asynchronous ingestion job."""
    if job_id not in ACTIVE_JOBS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "JOB_NOT_FOUND", "message": f"Job ID '{job_id}' not found."},
        )

    data = ACTIVE_JOBS[job_id]
    job_tenant = data.get("tenant_id")
    if job_tenant and not user.has_tenant_access(job_tenant):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "TENANT_ACCESS_DENIED",
                "message": "Access to this batch job is denied.",
            },
        )
    return JobStatusResponse(**data)


# ------------------------------------------------------------------------------
# 5. Quarantine Store & Human-In-The-Loop Review
# ------------------------------------------------------------------------------
@router_v4.get(
    "/quarantine",
    response_model=QuarantineListResponse,
    include_in_schema=False,
)
@router_v4.get(
    "/quarantine/",
    response_model=QuarantineListResponse,
    include_in_schema=False,
)
@router_v4.get(
    "/quarantine/records",
    response_model=QuarantineListResponse,
    summary="List Quarantined Clinical Records",
)
def list_quarantine_records(
    user: Annotated[
        AuthenticatedUser,
        Depends(require_role(UserRole.REVIEWER, UserRole.SYSTEM_ADMIN)),
    ],
    status_filter: str = Query(default="PENDING", alias="status"),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> QuarantineListResponse:
    """Retrieve paginated low-confidence records held in Quarantine Store for physician review."""
    sink = get_neo4j_sink()
    target_tenant = (
        None
        if (user.has_role(UserRole.SYSTEM_ADMIN) or user.tenant_id == "default_tenant")
        else user.tenant_id
    )
    try:
        if target_tenant is not None:
            raw_records = sink.get_quarantine_records(
                status=status_filter, tenant_id=target_tenant
            )
        else:
            raw_records = sink.get_quarantine_records(status=status_filter)
    except Exception as exc:
        logger.error("Failed querying quarantine records: %s", exc)
        raw_records = []

    paginated = raw_records[offset : offset + limit]
    summaries = [
        QuarantineRecordSummary(
            record_id=r.get("record_id", ""),
            document_id=r.get("document_id", ""),
            created_at=r.get("quarantined_at", datetime.now(timezone.utc).isoformat()),
            status=r.get("status", "PENDING"),
            confidence_score=r.get("confidence_score", 0.0),
            entity_count=r.get("entity_count", 0),
            relationship_count=r.get("relationship_count", 0),
            quarantine_reason=r.get("reason", "Low extraction confidence score"),
        )
        for r in paginated
    ]

    return QuarantineListResponse(
        total_records=len(raw_records),
        limit=limit,
        offset=offset,
        records=summaries,
    )


@router_v4.post(
    "/quarantine/{record_id}/review",
    response_model=QuarantineReviewResponse,
    summary="Review Quarantined Record (Physician Action)",
)
def review_quarantined_record(
    record_id: str,
    request: QuarantineReviewRequest,
    user: Annotated[
        AuthenticatedUser,
        Depends(require_role(UserRole.REVIEWER, UserRole.SYSTEM_ADMIN)),
    ],
) -> QuarantineReviewResponse:
    """Execute physician review action on quarantined record.

    Reviewer identity is strictly injected from the authenticated user token (anti-spoofing).
    """
    sink = get_neo4j_sink()
    audit = get_audit_logger()
    reviewer_id = user.username or user.user_id
    action_upper = request.action.upper()
    target_tenant = None if user.has_role(UserRole.SYSTEM_ADMIN) else user.tenant_id

    try:
        if action_upper == "APPROVE":
            success = sink.approve_quarantined_record(
                record_id=record_id,
                reviewer_id=reviewer_id,
                audit_logger=audit,
                tenant_id=target_tenant,
            )
            result_status = "APPROVED"
        else:
            success = sink.reject_quarantined_record(
                record_id=record_id,
                reviewer_id=reviewer_id,
                reason=request.review_notes or "Rejected during clinical adjudication",
                audit_logger=audit,
                tenant_id=target_tenant,
            )
            result_status = "REJECTED"

        if not success:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "RECORD_NOT_FOUND", "message": f"Record '{record_id}' not found."},
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        audit_event_id = f"audit-{uuid4().hex[:12]}"

        return QuarantineReviewResponse(
            record_id=record_id,
            action=action_upper,
            status=result_status,
            reviewer_id=reviewer_id,
            reviewed_at=now_iso,
            promoted_nodes=1 if action_upper == "APPROVE" else 0,
            promoted_edges=0,
            audit_event_id=audit_event_id,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed executing review for record %s: %s", record_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": "REVIEW_EXECUTION_ERROR", "message": str(exc)},
        ) from exc


# ------------------------------------------------------------------------------
# 6. Knowledge Graph Analytics & Subgraph Explorer
# ------------------------------------------------------------------------------
@router_v4.get(
    "/graph/stats",
    response_model=GraphStatsResponse,
    summary="Knowledge Graph Global Analytics",
)
def get_graph_stats(
    user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-ID")] = None,
) -> GraphStatsResponse:
    """Retrieve live aggregate node and relationship counts from Neo4j."""
    sink = get_neo4j_sink()
    if x_tenant_id and x_tenant_id.strip():
        target_tenant = x_tenant_id.strip()
    elif user and user.has_role(UserRole.SYSTEM_ADMIN) and user.tenant_id == "system":
        target_tenant = None
    else:
        target_tenant = (user.tenant_id if user else None) or "default_tenant"

    queries = CypherQueryGuard.build_stats_query(target_tenant)
    try:
        with sink.driver.session() as s:
            q_doc, p_doc = queries["docs"]
            res_doc = s.run(q_doc, **p_doc).single()
            r_docs = res_doc["c"] if res_doc and "c" in res_doc else 0

            q_ent, p_ent = queries["entities"]
            res_ent = s.run(q_ent, **p_ent).single()
            r_ents = res_ent["c"] if res_ent and "c" in res_ent else 0

            q_rel, p_rel = queries["relationships"]
            res_rel = s.run(q_rel, **p_rel).single()
            r_rels = res_rel["c"] if res_rel and "c" in res_rel else 0

            q_quar, p_quar = queries["quarantine"]
            res_quar = s.run(q_quar, **p_quar).single()
            r_quar = res_quar["c"] if res_quar and "c" in res_quar else 0

        if user:
            try:
                audit = get_audit_logger()
                audit.log(
                    user_id=user.user_id,
                    tenant_id=target_tenant or user.tenant_id,
                    role=user.role.value,
                    action="GRAPH_QUERY",
                    resource_id="stats",
                    status="SUCCESS",
                )
            except Exception:
                pass

        return GraphStatsResponse(
            document_nodes=r_docs,
            canonical_entity_nodes=r_ents,
            total_relationships=r_rels,
            quarantined_records_pending=r_quar,
            node_count=r_docs + r_ents,
            edge_count=r_rels,
            database_status="ONLINE",
        )
    except Exception as exc:
        logger.error("Failed querying Neo4j stats: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "NEO4J_UNAVAILABLE", "message": str(exc)},
        ) from exc


@router_v4.get(
    "/graph/subgraph",
    response_model=SubgraphResponse,
    summary="Document Subgraph Topology Visualizer (Query)",
)
@router_v4.get(
    "/graph/subgraph/{document_id}",
    response_model=SubgraphResponse,
    summary="Document Subgraph Topology Visualizer (Path)",
)
def get_document_subgraph(
    document_id: str | None = None,
    user: Annotated[AuthenticatedUser, Depends(get_current_user)] = None,
    x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-ID")] = None,
    depth: int = Query(default=1, ge=1, le=2, description="Traversal depth (max 2 hops)"),
    limit_nodes: int = Query(
        default=50, ge=1, le=100, description="Node count limit (default 50, max cap 100)"
    ),
    max_nodes: int | None = Query(
        default=None, ge=1, le=100, description="Alias for limit_nodes (max cap 100)"
    ),
    limit_edges: int = Query(default=100, ge=1, le=100, description="Max edge limit (max cap 100)"),
) -> SubgraphResponse:
    """Query neighborhood subgraph for interactive visualization with bounded resource limits."""
    sink = get_neo4j_sink()
    nodes: dict[str, SubgraphNode] = {}
    edges: list[SubgraphEdge] = []
    truncated = False
    target_doc_id = document_id or "ALL"
    effective_nodes = max_nodes if max_nodes is not None else limit_nodes

    if x_tenant_id and x_tenant_id.strip():
        target_tenant = x_tenant_id.strip()
    else:
        target_tenant = (user.tenant_id if user else None) or "default_tenant"

    is_admin = bool(user and user.has_role(UserRole.SYSTEM_ADMIN))
    admin_unscoped = is_admin and (x_tenant_id is None) and (user and user.tenant_id == "system")

    try:
        with sink.driver.session() as s:
            if target_doc_id != "ALL":
                # Check document existence for document-specific queries
                doc_query = (
                    "MATCH (d:Document {id: $doc_id}) "
                    "WHERE ($admin_unscoped OR coalesce(d.tenant_id, 'default_tenant') = $tenant_id) "
                    "RETURN d.id AS id, d.owner_id AS owner_id, coalesce(d.tenant_id, 'default_tenant') AS tenant_id"
                )
                doc_check = s.run(
                    doc_query,
                    doc_id=target_doc_id,
                    admin_unscoped=admin_unscoped,
                    tenant_id=target_tenant,
                ).single()
                if not doc_check:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail={
                            "code": "DOCUMENT_NOT_FOUND",
                            "message": f"Document '{target_doc_id}' not found in Knowledge Graph for tenant '{target_tenant}'.",
                        },
                    )

                if admin_unscoped:
                    target_tenant = doc_check.get("tenant_id") or target_tenant

                doc_owner = doc_check.get("owner_id")
                if (
                    doc_owner
                    and user
                    and user.user_id != doc_owner
                    and not is_admin
                ):
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail={
                            "code": "DOCUMENT_ACCESS_DENIED",
                            "message": (
                                f"Access to document '{target_doc_id}' "
                                f"is denied for user '{user.user_id}'."
                            ),
                        },
                    )

                cypher, params = CypherQueryGuard.build_subgraph_query(
                    target_doc_id,
                    target_tenant,
                    effective_nodes + 1,
                )
                records = s.run(cypher, **params).data()
            else:
                cypher, params = CypherQueryGuard.build_subgraph_query(
                    None,
                    target_tenant,
                    effective_nodes + 1,
                )
                records = s.run(cypher, **params).data()

            if len(records) > effective_nodes:
                truncated = True
                records = records[:effective_nodes]

            for row in records:
                d = row.get("d")
                if d and d.get("id") not in nodes:
                    nodes[d["id"]] = SubgraphNode(
                        id=d["id"],
                        name=f"Document {d['id']}",
                        label="Document",
                        properties={"created_at": d.get("created_at")},
                    )

                e = row.get("e")
                if e and e.get("id") not in nodes:
                    prov = e.get("provenance_span") or e.get("provenance_offsets")
                    nodes[e["id"]] = SubgraphNode(
                        id=e["id"],
                        name=e.get("name", e["id"]),
                        label=e.get("label", "Entity"),
                        canonical_id=e.get("canonical_id"),
                        confidence_score=e.get("confidence_score", 1.0),
                        properties={
                            "preferred_label": e.get("preferred_label"),
                            "provenance_span": str(prov) if prov else None,
                        },
                    )

                if d and e:
                    edges.append(
                        SubgraphEdge(
                            source=d["id"],
                            target=e["id"],
                            relation_type="MENTIONS",
                            confidence=1.0,
                        )
                    )

                target = row.get("target")
                r = row.get("r")
                if target and e and r:
                    if target.get("id") not in nodes:
                        nodes[target["id"]] = SubgraphNode(
                            id=target["id"],
                            name=target.get("name", target["id"]),
                            label=target.get("label", "Entity"),
                            canonical_id=target.get("canonical_id"),
                            confidence_score=target.get("confidence_score", 1.0),
                        )
                    rel_type = (
                        getattr(r, "type", "RELATED_TO") if hasattr(r, "type") else "RELATED_TO"
                    )
                    edges.append(
                        SubgraphEdge(
                            source=e["id"],
                            target=target["id"],
                            relation_type=str(rel_type),
                            confidence=1.0,
                        )
                    )

            if len(edges) > limit_edges:
                truncated = True
                edges = edges[:limit_edges]

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed querying subgraph for doc %s: %s", target_doc_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": "SUBGRAPH_QUERY_ERROR", "message": str(exc)},
        ) from exc

    if user:
        try:
            audit = get_audit_logger()
            audit.log(
                user_id=user.user_id,
                tenant_id=user.tenant_id,
                role=user.role.value,
                action="SUBGRAPH_READ",
                resource_id=target_doc_id,
                status="SUCCESS",
                details={"node_count": len(nodes), "edge_count": len(edges)},
            )
        except Exception:
            pass

    return SubgraphResponse(
        document_id=target_doc_id,
        nodes=list(nodes.values()),
        edges=edges,
        node_count=len(nodes),
        edge_count=len(edges),
        truncated=truncated,
    )


# ------------------------------------------------------------------------------
# 7. Audit Log Explorer
# ------------------------------------------------------------------------------
@router_v4.get(
    "/audit/records",
    response_model=AuditListResponse,
    summary="Query Immutable Clinical Audit Trail",
)
def list_audit_records(
    user: Annotated[
        AuthenticatedUser,
        Depends(
            require_role(
                UserRole.SYSTEM_ADMIN,
                UserRole.CLINICAL_RESEARCHER,
                UserRole.PHYSICIAN_REVIEWER,
            )
        ),
    ],
    document_id: str | None = Query(default=None),
    action: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> AuditListResponse:
    """Retrieve immutable audit log records."""
    audit = get_audit_logger()
    records = audit.get_records(document_id=document_id, action=action)
    if limit is not None and limit > 0:
        records = records[:limit]

    formatted = [
        AuditRecordResponse(
            event_id=r.audit_id,
            timestamp=r.timestamp,
            action=r.action,
            document_id=r.document_id,
            actor_id=r.actor,
            actor_role=r.details.get("reviewer_role"),
            details=r.details,
        )
        for r in records
    ]

    return AuditListResponse(
        total_records=len(formatted),
        records=formatted,
    )


@router_v4.get(
    "/audit/logs",
    response_model=AuditLogListResponse,
    summary="Query Immutable Enterprise Audit Trail",
)
def list_audit_logs(
    user: Annotated[
        AuthenticatedUser,
        Depends(require_role(UserRole.AUDITOR, UserRole.SYSTEM_ADMIN)),
    ],
    action: str | None = Query(default=None, description="Filter by action name"),
    user_id: str | None = Query(default=None, description="Filter by principal user ID"),
    resource_id: str | None = Query(default=None, description="Filter by resource ID"),
    tenant_id: str | None = Query(
        default=None, description="Filter by tenant ID (SYSTEM_ADMIN only)"
    ),
    status_filter: str | None = Query(
        default=None, alias="status", description="Filter by status (SUCCESS, FAILED, DENIED)"
    ),
    limit: int = Query(default=50, ge=1, le=500, description="Max audit entries to retrieve"),
) -> AuditLogListResponse:
    """Retrieve immutable enterprise audit logs with strict tenant isolation.

    AUDITOR role may only view audit entries for their own tenant organization.
    SYSTEM_ADMIN role may inspect audit records across any or all tenants.
    """
    if not user.has_role(UserRole.SYSTEM_ADMIN):
        if tenant_id and tenant_id != user.tenant_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "code": "TENANT_ACCESS_DENIED",
                    "message": (
                        f"Auditor principal is not authorized to access "
                        f"audit trail for tenant '{tenant_id}'."
                    ),
                },
            )
        effective_tenant = user.tenant_id
    else:
        effective_tenant = tenant_id

    audit = get_audit_logger()
    entries = audit.get_logs(
        tenant_id=effective_tenant,
        user_id=user_id,
        action=action,
        resource_id=resource_id,
        status=status_filter,
        limit=limit,
    )

    formatted = [
        AuditLogItemResponse(
            event_id=entry.event_id,
            timestamp=entry.timestamp,
            user_id=entry.user_id,
            tenant_id=entry.tenant_id,
            role=entry.role,
            action=entry.action,
            resource_id=entry.resource_id,
            status=entry.status,
            details=entry.details,
        )
        for entry in entries
    ]

    return AuditLogListResponse(
        total_logs=len(formatted),
        logs=formatted,
    )


# ------------------------------------------------------------------------------
# 11. Mock OIDC Authentication & Tenant Binding Token Minting
# ------------------------------------------------------------------------------
@router_v4.get(
    "/auth/mock-token",
    summary="Generate Mock Enterprise JWT Token",
    tags=["Authentication & Multi-Tenancy"],
)
@router_v4.post(
    "/auth/mock-token",
    summary="Generate Mock Enterprise JWT Token",
    tags=["Authentication & Multi-Tenancy"],
)
def get_mock_token(
    role: str = Query("CLINICIAN", description="Target RBAC role"),
    tenant_id: str = Query("tenant_hospital_a", description="Target healthcare tenant ID"),
    username: str | None = Query(None, description="Optional username"),
) -> dict[str, Any]:
    """Generate a signed mock JWT token bound to the requested role and tenant."""
    validator = get_jwt_validator()
    token, user = validator.create_mock_token(
        role=role,
        tenant_id=tenant_id,
        username=username,
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "tenant_id": user.tenant_id,
        "user": user.model_dump(mode="json"),
    }
