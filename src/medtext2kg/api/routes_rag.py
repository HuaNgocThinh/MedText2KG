"""Clinical GraphRAG & Safe Text2Cypher API routes (Milestone R5-03)."""

from __future__ import annotations

import logging
import time
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel, Field

from medtext2kg.api.security import AuthenticatedUser, UserRole, get_current_user
from medtext2kg.audit.audit_trail import AuditLogger
from medtext2kg.auth.dependencies import require_role
from medtext2kg.cypher.sandbox import UnsafeCypherException
from medtext2kg.rag.graphrag_pipeline import ClinicalGraphRAGPipeline
from medtext2kg.rag.prompt_guard import UnsafePromptException, validate_clinical_query_prompt
from medtext2kg.rag.text2cypher import ClinicalText2CypherEngine
from medtext2kg.storage.neo4j_sink import Neo4jSink

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/rag", tags=["Clinical GraphRAG"])

_neo4j_sink: Neo4jSink | None = None
_audit_logger: AuditLogger | None = None
_rag_pipeline: ClinicalGraphRAGPipeline | None = None
_text2cypher_engine: ClinicalText2CypherEngine | None = None


def get_neo4j_sink() -> Neo4jSink:
    global _neo4j_sink
    if _neo4j_sink is None:
        _neo4j_sink = Neo4jSink()
    return _neo4j_sink


def get_audit_logger() -> AuditLogger:
    global _audit_logger
    if _audit_logger is None:
        _audit_logger = AuditLogger()
    return _audit_logger


def get_text2cypher_engine() -> ClinicalText2CypherEngine:
    global _text2cypher_engine
    if _text2cypher_engine is None:
        _text2cypher_engine = ClinicalText2CypherEngine()
    return _text2cypher_engine


def get_rag_pipeline() -> ClinicalGraphRAGPipeline:
    global _rag_pipeline
    if _rag_pipeline is None:
        sink = get_neo4j_sink()
        engine = get_text2cypher_engine()
        _rag_pipeline = ClinicalGraphRAGPipeline(driver=sink.driver, text2cypher_engine=engine)
    return _rag_pipeline


# ------------------------------------------------------------------------------
# Request & Response Schemas
# ------------------------------------------------------------------------------
class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Clinical question or narrative query")
    max_hops: int = Field(default=1, ge=1, le=2, description="Graph traversal hop limit (1 or 2)")
    include_subgraph: bool = Field(default=True, description="Whether to include Cytoscape evidence graph")


class RAGQueryResponse(BaseModel):
    answer: str
    cypher_query: str
    citations: list[str]
    evidence_graph: dict[str, Any]
    execution_time_ms: float


class Text2CypherRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Clinical question to convert to Cypher")


class Text2CypherResponse(BaseModel):
    cypher_query: str
    sanitized_query: str
    parameters: dict[str, Any]
    execution_time_ms: float = 0.0


# ------------------------------------------------------------------------------
# 1. POST /api/v1/rag/query
# ------------------------------------------------------------------------------
@router.post(
    "/query",
    response_model=RAGQueryResponse,
    summary="Clinical GraphRAG Question Answering",
    dependencies=[
        Depends(
            require_role(
                UserRole.CLINICIAN,
                UserRole.CLINICAL_RESEARCHER,
                UserRole.PHYSICIAN_REVIEWER,
                UserRole.REVIEWER,
                UserRole.SYSTEM_ADMIN,
            )
        )
    ],
)
def rag_query(
    request: RAGQueryRequest,
    user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-ID")] = None,
) -> RAGQueryResponse:
    """Execute hybrid Clinical GraphRAG query with multi-tenant isolation and grounded citations."""
    t0 = time.perf_counter()
    target_tenant = x_tenant_id or user.tenant_id or "default_tenant"

    if (
        x_tenant_id
        and not user.has_role(UserRole.SYSTEM_ADMIN)
        and user.tenant_id != "default_tenant"
        and x_tenant_id != user.tenant_id
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "TENANT_ACCESS_DENIED",
                "message": f"User cannot access requested tenant '{x_tenant_id}'",
            },
        )

    pipeline = get_rag_pipeline()
    audit_logger = get_audit_logger()

    # Pre-execution prompt injection check
    try:
        validate_clinical_query_prompt(request.query)
    except UnsafePromptException as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": exc.code, "message": exc.message},
        ) from exc

    try:
        result = pipeline.query(
            query=request.query,
            tenant_id=target_tenant,
            max_hops=request.max_hops,
            include_subgraph=request.include_subgraph,
        )
    except (UnsafeCypherException, UnsafePromptException) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": exc.code, "message": exc.message},
        ) from exc
    except Exception as exc:
        logger.error("RAG query failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": "RAG_PROCESSING_ERROR", "message": str(exc)},
        ) from exc

    # Record Zero-PHI audit trail
    audit_logger.log(
        user_id=user.user_id,
        tenant_id=target_tenant,
        role=user.roles[0].value if user.roles else "CLINICIAN",
        action="RAG_QUERY",
        resource_id="graphrag",
        status="SUCCESS",
        details={
            "query_length": len(request.query),
            "max_hops": request.max_hops,
            "nodes_returned": len(result["evidence_graph"]["nodes"]),
            "edges_returned": len(result["evidence_graph"]["edges"]),
            "tenant_id": target_tenant,
        },
    )

    return RAGQueryResponse(
        answer=result["answer"],
        cypher_query=result["cypher_query"],
        citations=result["citations"],
        evidence_graph=result["evidence_graph"],
        execution_time_ms=result["execution_time_ms"],
    )


# ------------------------------------------------------------------------------
# 2. POST /api/v1/rag/text2cypher
# ------------------------------------------------------------------------------
@router.post(
    "/text2cypher",
    response_model=Text2CypherResponse,
    summary="Preview Safe Text2Cypher Translation",
    dependencies=[
        Depends(
            require_role(
                UserRole.CLINICIAN,
                UserRole.CLINICAL_RESEARCHER,
                UserRole.PHYSICIAN_REVIEWER,
                UserRole.REVIEWER,
                UserRole.SYSTEM_ADMIN,
            )
        )
    ],
)
def text2cypher_preview(
    request: Text2CypherRequest,
    user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-ID")] = None,
) -> Text2CypherResponse:
    """Preview sanitized, tenant-bound Cypher statement for a clinical query."""
    t0 = time.perf_counter()
    target_tenant = x_tenant_id or user.tenant_id or "default_tenant"

    if (
        x_tenant_id
        and not user.has_role(UserRole.SYSTEM_ADMIN)
        and user.tenant_id != "default_tenant"
        and x_tenant_id != user.tenant_id
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "TENANT_ACCESS_DENIED",
                "message": f"User cannot access requested tenant '{x_tenant_id}'",
            },
        )

    engine = get_text2cypher_engine()
    audit_logger = get_audit_logger()

    # Pre-execution prompt injection check
    try:
        validate_clinical_query_prompt(request.query)
    except UnsafePromptException as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": exc.code, "message": exc.message},
        ) from exc

    try:
        sanitized_cypher, params = engine.translate_to_cypher(request.query, tenant_id=target_tenant)
    except (UnsafeCypherException, UnsafePromptException) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": exc.code, "message": exc.message},
        ) from exc

    exec_ms = round((time.perf_counter() - t0) * 1000, 2)

    # Zero-PHI audit trail
    audit_logger.log(
        user_id=user.user_id,
        tenant_id=target_tenant,
        role=user.roles[0].value if user.roles else "CLINICIAN",
        action="TEXT2CYPHER_PREVIEW",
        resource_id="text2cypher",
        status="SUCCESS",
        details={
            "query_length": len(request.query),
            "tenant_id": target_tenant,
        },
    )

    return Text2CypherResponse(
        cypher_query=sanitized_cypher,
        sanitized_query=sanitized_cypher,
        parameters=params,
        execution_time_ms=exec_ms,
    )
