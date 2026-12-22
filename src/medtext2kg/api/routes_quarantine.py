"""Quarantine HITL adjudication API (R5-04).

* Reads require a clinical role; adjudication writes require REVIEWER (or admin).
* Tenant scoping is explicit: admins may pass ``tenant=ALL`` for reads only, while
  writes always carry the reviewer's concrete tenant.
* Errors use stable codes: 400 validation, 404 unknown item, 409 already adjudicated.
"""

from __future__ import annotations

import logging
import threading
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from medtext2kg.auth.dependencies import require_role
from medtext2kg.auth.models import AuthenticatedUser, UserRole
from medtext2kg.common.status import (
    AdjudicationAction,
    ErrorCode,
    ReviewStatus,
    normalize_review_status,
)
from medtext2kg.config import get_settings
from medtext2kg.pipeline.engine_factory import EngineConfigurationError
from medtext2kg.quarantine.adjudicator import (
    AdjudicationError,
    QuarantineAdjudicator,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/quarantine", tags=["quarantine-hitl"])

_adjudicator: QuarantineAdjudicator | None = None
_adjudicator_lock = threading.Lock()


class QuarantineItemModel(BaseModel):
    item_id: str
    document_ids: list[str] = Field(default_factory=list)
    entity_mention: str
    suggested_label: str
    suggested_code: str
    confidence_score: float
    context_span: str = ""
    quarantine_reason: str
    status: ReviewStatus
    created_at: Any | None = None
    tenant_id: str
    reviewed_by: str | None = None
    reviewed_at: str | None = None
    remapped_from: str | None = None
    merged_into: str | None = None
    rejection_reason: str | None = None


class QuarantineItemListResponse(BaseModel):
    total_count: int
    items: list[QuarantineItemModel]
    status_filter: str
    limit: int
    offset: int
    demo_mode: bool = False


class AdjudicateRequest(BaseModel):
    item_id: str = Field(min_length=1)
    action: AdjudicationAction
    new_concept_code: str | None = None
    rationale: str | None = Field(default=None, max_length=2000)
    tenant_id: str | None = None


class AdjudicateResponse(BaseModel):
    success: bool
    item_id: str
    action: AdjudicationAction
    status: ReviewStatus
    message: str
    tenant_id: str
    reviewed_by: str
    audit_event_id: str
    reviewed_at: str | None = None
    merged_into: str | None = None
    remapped_from: str | None = None
    promoted_edges: int = 0
    skipped_edges: list[dict[str, str]] = Field(default_factory=list)


def http_error(status_code: int, code: ErrorCode | str, message: str):
    from fastapi import HTTPException

    return HTTPException(status_code=status_code, detail={"code": str(code), "message": message})


def get_adjudicator() -> QuarantineAdjudicator:
    """Process-wide adjudicator sharing one Neo4j driver."""
    global _adjudicator
    if _adjudicator is None:
        with _adjudicator_lock:
            if _adjudicator is None:
                try:
                    from medtext2kg.api.routes_v4 import get_neo4j_sink

                    _adjudicator = QuarantineAdjudicator(neo4j_sink=get_neo4j_sink())
                except EngineConfigurationError as exc:
                    raise http_error(
                        503,
                        ErrorCode.ENGINE_NOT_CONFIGURED,
                        "Clinical inference engine is not configured.",
                    ) from exc
    return _adjudicator


def reset_adjudicator() -> None:
    global _adjudicator
    with _adjudicator_lock:
        _adjudicator = None


def read_tenant(user: AuthenticatedUser, request: Request) -> str:
    """Tenant resolution for reads; SYSTEM_ADMIN may request ALL."""
    requested = (request.headers.get("X-Tenant-ID") or "").strip()
    if requested and requested.upper() == "ALL":
        if not user.has_role(UserRole.SYSTEM_ADMIN):
            raise http_error(
                403,
                ErrorCode.FORBIDDEN_INSUFFICIENT_PERMISSIONS,
                "Only system administrators may query all tenants.",
            )
        return "ALL"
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
        raise http_error(400, ErrorCode.TENANT_REQUIRED, "A tenant identifier is required.")
    return tenant


def write_tenant(user: AuthenticatedUser, request: Request, payload_tenant: str | None) -> str:
    """Tenant resolution for writes; wildcards are rejected."""
    header_tenant = (request.headers.get("X-Tenant-ID") or "").strip()
    payload_tenant = (payload_tenant or "").strip()
    if header_tenant and payload_tenant and header_tenant != payload_tenant:
        raise http_error(400, ErrorCode.TENANT_REQUIRED, "Tenant header and payload must match.")
    explicit = payload_tenant or header_tenant
    if user.has_role(UserRole.SYSTEM_ADMIN) and not explicit:
        raise http_error(400, ErrorCode.TENANT_REQUIRED, "An explicit tenant is required.")
    candidate = (explicit or user.tenant_id or "").strip()
    if not candidate or candidate.upper() in {"ALL", "SYSTEM"}:
        raise http_error(
            400,
            ErrorCode.TENANT_REQUIRED,
            "Adjudication requires an explicit tenant identifier.",
        )
    if not user.has_tenant_access(candidate):
        raise http_error(
            403,
            ErrorCode.FORBIDDEN_INSUFFICIENT_PERMISSIONS,
            "Access to the requested tenant was denied.",
        )
    return candidate


@router.get("/items", response_model=QuarantineItemListResponse)
def list_quarantine_items(
    request: Request,
    user: Annotated[AuthenticatedUser, Depends(require_role(UserRole.CLINICIAN))],
    status_filter: str = Query(default=ReviewStatus.PENDING_REVIEW.value, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> QuarantineItemListResponse:
    tenant_id = read_tenant(user, request)
    try:
        result = get_adjudicator().list_items(
            tenant_id, status=status_filter, limit=limit, offset=offset
        )
    except AdjudicationError as exc:
        raise http_error(exc.http_status, exc.code, exc.message) from exc
    except HTTPException:
        raise
    except Exception:
        logger.error("Quarantine listing failed")
        raise http_error(
            503, ErrorCode.NEO4J_UNAVAILABLE, "Quarantine queue is temporarily unavailable."
        ) from None

    return QuarantineItemListResponse(
        total_count=result["total_count"],
        items=[QuarantineItemModel(**item) for item in result["items"]],
        status_filter=result["status_filter"],
        limit=result["limit"],
        offset=result["offset"],
        demo_mode=get_settings().demo_mode,
    )


@router.get("/history", response_model=QuarantineItemListResponse)
def list_quarantine_history(
    request: Request,
    user: Annotated[AuthenticatedUser, Depends(require_role(UserRole.CLINICIAN))],
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> QuarantineItemListResponse:
    tenant_id = read_tenant(user, request)
    try:
        result = get_adjudicator().list_history(tenant_id, limit=limit, offset=offset)
    except HTTPException:
        raise
    except Exception:
        logger.error("Quarantine history listing failed")
        raise http_error(
            503, ErrorCode.NEO4J_UNAVAILABLE, "Quarantine history is temporarily unavailable."
        ) from None

    return QuarantineItemListResponse(
        total_count=result["total_count"],
        items=[QuarantineItemModel(**item) for item in result["items"]],
        status_filter="ADJUDICATED",
        limit=result["limit"],
        offset=result["offset"],
        demo_mode=get_settings().demo_mode,
    )


@router.get("/items/{item_id}", response_model=QuarantineItemModel)
def get_quarantine_item(
    item_id: str,
    request: Request,
    user: Annotated[AuthenticatedUser, Depends(require_role(UserRole.CLINICIAN))],
) -> QuarantineItemModel:
    tenant_id = read_tenant(user, request)
    try:
        item = get_adjudicator().get_item(item_id, tenant_id)
    except HTTPException:
        raise
    except Exception:
        logger.error("Quarantine item lookup failed")
        raise http_error(
            503, ErrorCode.NEO4J_UNAVAILABLE, "Quarantine item is temporarily unavailable."
        ) from None
    if item is None:
        raise http_error(404, ErrorCode.QUARANTINE_ITEM_NOT_FOUND, "Quarantine item not found.")
    return QuarantineItemModel(**item)


@router.post("/adjudicate", response_model=AdjudicateResponse)
def adjudicate_item(
    payload: AdjudicateRequest,
    request: Request,
    user: Annotated[AuthenticatedUser, Depends(require_role(UserRole.REVIEWER))],
) -> AdjudicateResponse:
    tenant_id = write_tenant(user, request, payload.tenant_id)
    reviewer_role = user.role.value if user.roles else UserRole.REVIEWER.value
    try:
        result = get_adjudicator().adjudicate(
            item_id=payload.item_id,
            action=payload.action,
            reviewer_id=user.user_id,
            reviewer_role=reviewer_role,
            tenant_id=tenant_id,
            new_concept_code=payload.new_concept_code,
            rationale=payload.rationale,
        )
    except AdjudicationError as exc:
        raise http_error(exc.http_status, exc.code, exc.message) from exc
    except HTTPException:
        raise
    except Exception:
        logger.error("Quarantine adjudication failed")
        raise http_error(
            503,
            ErrorCode.NEO4J_UNAVAILABLE,
            "Quarantine adjudication is temporarily unavailable.",
        ) from None

    return AdjudicateResponse(
        success=bool(result.get("success")),
        item_id=result["item_id"],
        action=result["action"],
        status=normalize_review_status(result["status"]),
        message=f"Adjudication {result['action']} completed for item {result['item_id']}.",
        tenant_id=tenant_id,
        reviewed_by=result.get("reviewed_by", user.user_id),
        audit_event_id=result["audit_event_id"],
        reviewed_at=result.get("reviewed_at"),
        merged_into=result.get("merged_into"),
        remapped_from=result.get("remapped_from"),
        promoted_edges=int(result.get("promoted_edges", 0)),
        skipped_edges=result.get("skipped_edges", []),
    )
