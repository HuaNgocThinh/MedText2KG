"""Pydantic v2 schemas and models for Release 4 REST API (Milestone R4-06)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field


# ------------------------------------------------------------------------------
# 1. Pipeline Processing Schemas
# ------------------------------------------------------------------------------
class PipelineProcessRequest(BaseModel):
    """Request payload for synchronous clinical text processing."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Raw clinical text input (max 10,000 characters)",
    )
    document_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional unique clinical document identifier",
    )
    enable_deid: bool = Field(
        default=True,
        description="Whether to run HIPAA Safe Harbor de-identification before extraction",
        validation_alias=AliasChoices("enable_deid", "deidentify"),
    )
    persist_to_graph: bool = Field(
        default=True,
        description="Whether to commit extracted entities and edges to Neo4j",
        validation_alias=AliasChoices("persist_to_graph", "persist"),
    )


class NodeResponse(BaseModel):
    """Serialized GraphIR node representation."""

    id: str
    name: str
    label: str
    canonical_id: str | None = None
    confidence_score: float = 1.0
    provenance_offsets: tuple[int, int] | None = None
    properties: dict[str, Any] = Field(default_factory=dict)


class EdgeResponse(BaseModel):
    """Serialized GraphIR relationship representation."""

    source_id: str
    target_id: str
    relation_type: str
    confidence: float = 1.0
    provenance_offsets: tuple[int, int] | None = None


class ConfidenceSummaryResponse(BaseModel):
    """Summary of multi-dimensional confidence and quarantine routing."""

    mean_confidence: float
    quarantine_required: bool
    total_nodes: int = 0
    total_edges: int = 0


class PipelineProcessResponse(BaseModel):
    """Response payload for synchronous clinical text processing."""

    document_id: str
    sanitized_text: str
    deid_stats: dict[str, Any]
    nodes: list[NodeResponse]
    edges: list[EdgeResponse]
    confidence_summary: ConfidenceSummaryResponse
    neo4j_status: str
    duration_ms: float = 0.0
    deidentified_text: str | None = None
    entities: list[NodeResponse] | None = None
    relations: list[EdgeResponse] | None = None

    def model_post_init(self, __context: Any) -> None:
        if self.deidentified_text is None:
            self.deidentified_text = self.sanitized_text
        if self.entities is None:
            self.entities = self.nodes
        if self.relations is None:
            self.relations = self.edges


# ------------------------------------------------------------------------------
# 2. Standalone De-identification Schemas
# ------------------------------------------------------------------------------
class DeidRequest(BaseModel):
    """Request payload for standalone HIPAA Safe Harbor de-identification."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=20000,
        description="Clinical narrative text to sanitize (max 20,000 characters)",
    )


class DeidResponse(BaseModel):
    """Response containing scrubbed text and masked category counts."""

    sanitized_text: str
    masked_counts: dict[str, int]
    total_masked: int
    masked_text: str | None = None
    phi_detected: bool = False
    direct_identifiers_count: int = 0

    def model_post_init(self, __context: Any) -> None:
        if self.masked_text is None:
            self.masked_text = self.sanitized_text
        if self.total_masked > 0:
            self.phi_detected = True
        self.direct_identifiers_count = self.total_masked


# ------------------------------------------------------------------------------
# 3. Ontology & Entity Resolution Schemas
# ------------------------------------------------------------------------------
class ResolveRequest(BaseModel):
    """Request payload to normalize a clinical mention."""

    mention: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Clinical symptom, disease, or treatment mention string",
        validation_alias=AliasChoices("mention", "surface_form"),
    )
    context_label: str | None = Field(
        default=None,
        description="Optional clinical concept domain/label (e.g. Disease, Symptom)",
        validation_alias=AliasChoices("context_label", "entity_type"),
    )


class ResolveResponse(BaseModel):
    """Normalized medical concept details."""

    mention: str
    is_resolved: bool
    canonical_id: str | None = None
    preferred_label: str | None = None
    domain: str | None = None
    match_type: str = "none"
    resolution_confidence: float = 0.0
    surface_form: str | None = None
    confidence_score: float | None = None

    def model_post_init(self, __context: Any) -> None:
        if self.surface_form is None:
            self.surface_form = self.mention
        if self.confidence_score is None:
            self.confidence_score = self.resolution_confidence


# ------------------------------------------------------------------------------
# 4. Asynchronous Batch Job Schemas
# ------------------------------------------------------------------------------
class JobSubmitRequest(BaseModel):
    """Request payload to submit a batch of documents for async processing."""

    texts: list[str] | None = Field(
        default=None,
        description="List of clinical texts to ingest (max 500 documents per batch)",
    )
    items: list[Any] | None = Field(
        default=None,
        description="Alternative list of items (strings or dicts)",
    )
    priority: str | None = Field(
        default="normal",
        description="Job priority queue level (low, normal, high)",
    )
    document_ids: list[str] | None = Field(
        default=None,
        description="Optional list of unique IDs matching the texts list length",
    )
    batch_size: int = Field(
        default=32,
        ge=1,
        le=128,
        description="Cypher UNWIND chunk size (default: 32)",
    )


class JobSubmitResponse(BaseModel):
    """Response returned upon accepting a batch job."""

    job_id: str
    status: str = "PENDING"
    total_documents: int = 0
    total_items: int = 0
    batch_size: int = 32
    submitted_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    estimated_duration_seconds: float = 0.0

    def model_post_init(self, __context: Any) -> None:
        if self.total_items == 0:
            self.total_items = self.total_documents
        if self.total_documents == 0:
            self.total_documents = self.total_items


class JobStatusResponse(BaseModel):
    """Status and execution progress of an async batch ingestion task."""

    job_id: str
    status: str
    total_documents: int = 0
    processed_documents: int = 0
    failed_documents: int = 0
    progress_pct: float = 0.0
    duration_seconds: float = 0.0
    throughput_docs_per_sec: float = 0.0
    errors: list[dict[str, Any]] = Field(default_factory=list)
    total_items: int = 0
    processed_items: int = 0

    def model_post_init(self, __context: Any) -> None:
        if self.total_items == 0:
            self.total_items = self.total_documents
        if self.processed_items == 0:
            self.processed_items = self.processed_documents


# ------------------------------------------------------------------------------
# 5. Quarantine & HITL Review Schemas
# ------------------------------------------------------------------------------
class QuarantineRecordSummary(BaseModel):
    """Summary of a single quarantined clinical record."""

    record_id: str
    document_id: str
    created_at: str
    status: str
    confidence_score: float
    entity_count: int = 0
    relationship_count: int = 0
    quarantine_reason: str = ""
    reason: str | None = None

    def model_post_init(self, __context: Any) -> None:
        if self.reason is None:
            self.reason = self.quarantine_reason


class QuarantineListResponse(BaseModel):
    """Paginated list of quarantined clinical records."""

    total_records: int
    limit: int
    offset: int
    records: list[QuarantineRecordSummary]


class QuarantineReviewRequest(BaseModel):
    """Physician review action request.

    Note: reviewer_id is NOT accepted here; it is strictly injected from the authenticated token.
    """

    action: Literal["APPROVE", "REJECT", "approve", "reject"] = Field(
        ...,
        description="Clinical review decision: APPROVE to promote to Main Graph, REJECT to prune",
    )
    review_notes: str | None = Field(
        default=None,
        max_length=1000,
        description="Optional clinical review rationale or notes",
        validation_alias=AliasChoices("review_notes", "notes"),
    )


class QuarantineReviewResponse(BaseModel):
    """Response returned upon completing a quarantine review action."""

    record_id: str
    action: str
    status: str
    reviewer_id: str
    reviewed_at: str
    promoted_nodes: int = 0
    promoted_edges: int = 0
    audit_event_id: str


# ------------------------------------------------------------------------------
# 6. Knowledge Graph Analytics & Subgraph Explorer Schemas
# ------------------------------------------------------------------------------
class GraphStatsResponse(BaseModel):
    """Aggregated statistics of the Neo4j Knowledge Graph."""

    document_nodes: int = 0
    canonical_entity_nodes: int = 0
    total_relationships: int = 0
    quarantined_records_pending: int = 0
    database_status: str = "ONLINE"
    node_count: int = 0
    edge_count: int = 0
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def model_post_init(self, __context: Any) -> None:
        if self.node_count == 0:
            self.node_count = self.canonical_entity_nodes + self.document_nodes
        if self.edge_count == 0:
            self.edge_count = self.total_relationships


class SubgraphNode(BaseModel):
    """Visualizer node element."""

    id: str
    name: str
    label: str
    canonical_id: str | None = None
    confidence_score: float = 1.0
    provenance_offsets: tuple[int, int] | None = None
    properties: dict[str, Any] = Field(default_factory=dict)


class SubgraphEdge(BaseModel):
    """Visualizer relationship element."""

    source: str
    target: str
    relation_type: str
    confidence: float = 1.0
    provenance_offsets: tuple[int, int] | None = None


class SubgraphResponse(BaseModel):
    """Document subgraph topology payload for the interactive canvas."""

    document_id: str
    nodes: list[SubgraphNode]
    edges: list[SubgraphEdge]
    node_count: int
    edge_count: int
    truncated: bool = False


# ------------------------------------------------------------------------------
# 7. Audit Log Explorer Schemas
# ------------------------------------------------------------------------------
class AuditRecordResponse(BaseModel):
    """Immutable audit trail event entry."""

    event_id: str
    timestamp: str
    action: str
    document_id: str
    actor_id: str
    actor_role: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class AuditListResponse(BaseModel):
    """Paginated list of immutable audit records."""

    total_records: int
    records: list[AuditRecordResponse]


class AuditLogItemResponse(BaseModel):
    """Immutable enterprise audit log record."""

    event_id: str
    timestamp: str
    user_id: str
    tenant_id: str
    role: str
    action: str
    resource_id: str
    status: str
    details: dict[str, Any] = Field(default_factory=dict)


class AuditLogListResponse(BaseModel):
    """Paginated list of enterprise audit logs."""

    total_logs: int
    logs: list[AuditLogItemResponse]
