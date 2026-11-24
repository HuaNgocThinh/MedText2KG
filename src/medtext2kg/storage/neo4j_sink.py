"""Idempotent Neo4j Knowledge Graph Sink for GraphIR documents."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from types import TracebackType
from typing import Any, Self

from neo4j import Driver, GraphDatabase, ManagedTransaction
from pydantic import SecretStr

from medtext2kg.common.status import ReviewStatus, normalize_review_status
from medtext2kg.config import Settings, get_settings
from medtext2kg.graph.client import (
    SCHEMA_METADATA_QUERY,
    Neo4jConfigurationError,
    validate_required_schema_rows,
)
from medtext2kg.graphir.models import GraphIRDocument

logger = logging.getLogger(__name__)

IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")
RESERVED_PROPERTIES = frozenset(
    {
        "id",
        "tenant_id",
        "name",
        "label",
        "canonical_id",
        "original_type",
        "confidence",
        "confidence_score",
        "confidence_level",
        "resolution_confidence",
        "extraction_confidence",
        "review_status",
        "provenance_span",
        "aliases_observed",
        "created_at",
        "updated_at",
        "reviewer_id",
        "reviewed_by",
        "reviewed_at",
        "adjudicated_by",
        "adjudicated_at",
        "quarantined",
        "quarantine_reason",
        "document_ids",
        "remapped_from",
        "merged_into",
        "rejected",
        "rejection_reason",
        "clinical_rationale_sha256",
        "clinical_rationale_len",
        "_adjudication_lock",
        "audit_event_id",
        "source_document_id",
    }
)

# Instance-level entities: model ids like ``patient_1`` are document-local, so merging them by
# id would fuse every patient of a tenant into one node.
DOCUMENT_SCOPED_LABELS = frozenset({"Patient"})


class Neo4jSchemaError(RuntimeError):
    """Required Neo4j schema invariants could not be initialized."""


def is_document_scoped(label: str) -> bool:
    return sanitize_label(label) in DOCUMENT_SCOPED_LABELS


def entity_identity(node: Any, document_id: str, tenant_id: str | None) -> str:
    """Graph identity of a GraphIR node within its tenant."""
    if is_document_scoped(node.label):
        raw_id = f"{document_id}:{node.id}"
    else:
        raw_id = node.canonical_id or node.id
    if tenant_id and tenant_id != "default_tenant":
        return f"{tenant_id}:{raw_id}"
    return raw_id


def entity_properties(node: Any, document_id: str) -> dict[str, Any]:
    properties = serialize_properties(node.properties)
    if is_document_scoped(node.label):
        properties["source_document_id"] = document_id
    return properties


def is_quarantine_candidate(value: Any) -> bool:
    """True when a persisted review status still requires human adjudication."""
    return normalize_review_status(value) == ReviewStatus.PENDING_REVIEW.value


def sanitize_label(label: str) -> str:
    """Sanitize Cypher label to prevent injection while preserving valid characters."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", label.strip())
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"E_{cleaned}" if cleaned else "Entity"
    return cleaned


def sanitize_relation_type(rel_type: str) -> str:
    """Sanitize Cypher relationship type to valid UPPERCASE identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", rel_type.strip()).upper()
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"REL_{cleaned}" if cleaned else "RELATED_TO"
    return cleaned


def serialize_properties(properties: dict[str, Any]) -> dict[str, Any]:
    """Ensure all property values are valid Neo4j primitives or JSON strings."""
    sanitized: dict[str, Any] = {}
    for key, value in properties.items():
        clean_key = re.sub(r"[^A-Za-z0-9_]", "_", str(key).strip())
        if not clean_key or clean_key in RESERVED_PROPERTIES:
            continue
        if isinstance(value, (str, int, float, bool)):
            sanitized[clean_key] = value
        elif value is None:
            continue
        elif isinstance(value, list) and all(isinstance(x, (str, int, float, bool)) for x in value):
            sanitized[clean_key] = value
        else:
            try:
                sanitized[clean_key] = json.dumps(value, default=str)
            except Exception:
                sanitized[clean_key] = str(value)
    return sanitized


class Neo4jSink:
    """Production Neo4j sink enforcing unique constraints and idempotent MERGE operations."""

    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        *,
        database: str | None = None,
        driver: Driver | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._database = database
        self._owns_driver = driver is None

        if driver is not None:
            self._driver = driver
        else:
            app_settings = settings or get_settings()
            target_uri = uri or app_settings.neo4j_uri
            target_user = user or app_settings.neo4j_username

            raw_password = password
            if raw_password is None and app_settings.neo4j_password is not None:
                pw = app_settings.neo4j_password
                raw_password = pw.get_secret_value() if isinstance(pw, SecretStr) else str(pw)
            if not isinstance(raw_password, str) or not raw_password.strip():
                raise Neo4jConfigurationError("NEO4J_PASSWORD is required")

            self._driver = GraphDatabase.driver(
                target_uri,
                auth=(target_user, raw_password),
            )

        self._closed = False

    @property
    def driver(self) -> Driver:
        return self._driver

    @property
    def database(self) -> str | None:
        return self._database

    def verify_required_schema_on_driver(self) -> None:
        """Verify required constraints through this sink without performing writes."""
        self._ensure_open()
        with self._driver.session(**self._session_options()) as session:
            rows = [record.data() for record in session.run(SCHEMA_METADATA_QUERY)]
        validate_required_schema_rows(rows)

    def init_constraints(self) -> None:
        """Create uniqueness constraints for Entity and Document nodes.

        Uses composite (tenant_id, id) uniqueness for Document nodes to support
        multi-tenancy: the same document_id can exist independently under
        different tenants without constraint violations.
        """
        self._ensure_open()
        constraints = [
            (
                "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS "
                "FOR (n:Entity) REQUIRE n.id IS UNIQUE"
            ),
            (
                "CREATE CONSTRAINT document_tenant_id_unique IF NOT EXISTS "
                "FOR (d:Document) REQUIRE (d.tenant_id, d.id) IS UNIQUE"
            ),
        ]
        with self._driver.session(**self._session_options()) as session:
            # Drop legacy single-property Document.id constraint if it exists,
            # since it conflicts with composite (tenant_id, id) uniqueness.
            try:
                session.run("DROP CONSTRAINT document_id_unique IF EXISTS").consume()
                logger.info("Dropped legacy single-property constraint document_id_unique")
            except Exception as exc:
                raise Neo4jSchemaError(
                    "Failed to inspect or remove the legacy Document uniqueness constraint."
                ) from exc

            for query in constraints:
                try:
                    session.run(query).consume()
                    logger.info("Executed Neo4j constraint: %s", query)
                except Exception as exc:
                    raise Neo4jSchemaError(
                        "Failed to initialize a required Neo4j uniqueness constraint."
                    ) from exc

    def init_tenant_constraints(self) -> None:
        """Create multi-tenant uniqueness constraints for enterprise partition isolation.

        Note: The composite Document constraint is now created in init_constraints().
        This method is retained for backward compatibility and is a no-op for Documents.
        """
        self._ensure_open()
        # The composite document constraint is already created by init_constraints().
        # This method only logs for backward compatibility.
        logger.info("Tenant constraints verified (Document composite constraint is initialized)")

    def init_indexes(self) -> None:
        """Create indexes for multi-tenant query performance optimization."""
        self._ensure_open()
        indexes = [
            (
                "CREATE INDEX document_content_hash IF NOT EXISTS "
                "FOR (d:Document) ON (d.content_sha256)"
            ),
            (
                "CREATE INDEX entity_canonical_tenant IF NOT EXISTS "
                "FOR (e:Entity) ON (e.canonical_id, e.tenant_id)"
            ),
            (
                "CREATE INDEX quarantine_tenant_status_created IF NOT EXISTS "
                "FOR (q:QuarantineEntity) ON (q.tenant_id, q.review_status, q.created_at)"
            ),
            ("CREATE INDEX document_tenant_idx IF NOT EXISTS FOR (d:Document) ON (d.tenant_id)"),
        ]
        with self._driver.session(**self._session_options()) as session:
            for query in indexes:
                try:
                    session.run(query).consume()
                    logger.info("Executed Neo4j index: %s", query)
                except Exception as exc:
                    logger.warning("Failed executing index %r: %s", query, exc)

    def init_quarantine_constraints(self) -> None:
        """Create uniqueness constraints for QuarantineEntity nodes."""
        self._ensure_open()
        constraints = [
            (
                "CREATE CONSTRAINT quarantine_tenant_unique IF NOT EXISTS "
                "FOR (q:QuarantineEntity) REQUIRE (q.id, q.tenant_id) IS UNIQUE"
            ),
        ]
        with self._driver.session(**self._session_options()) as session:
            for query in constraints:
                try:
                    session.run(query).consume()
                    logger.info("Executed Neo4j quarantine constraint: %s", query)
                except Exception as exc:
                    raise Neo4jSchemaError(
                        "Failed to initialize the required quarantine uniqueness constraint."
                    ) from exc

    def init_schema(self) -> None:
        """Initialize all constraints and indexes for Main Graph, Quarantine, and Multi-Tenancy."""
        self.migrate_legacy_tenant_data()
        self.init_constraints()
        self.init_tenant_constraints()
        self.init_indexes()
        self.init_quarantine_constraints()

    def migrate_legacy_tenant_data(self) -> None:
        """Backfill tenant_id='default_tenant' on legacy Document and Entity nodes.

        Legacy nodes created before multi-tenancy may have NULL tenant_id.
        This migration must run BEFORE composite uniqueness constraints are
        created, otherwise constraint creation fails on nodes lacking tenant_id.
        """
        self._ensure_open()
        migration_queries = [
            (
                "MATCH (d:Document) WHERE d.tenant_id IS NULL "
                "SET d.tenant_id = 'default_tenant' "
                "RETURN count(d) AS migrated"
            ),
            (
                "MATCH (e:Entity) WHERE e.tenant_id IS NULL "
                "SET e.tenant_id = 'default_tenant' "
                "RETURN count(e) AS migrated"
            ),
            (
                "MATCH (q:QuarantineEntity) WHERE q.tenant_id IS NULL "
                "SET q.tenant_id = 'default_tenant' "
                "RETURN count(q) AS migrated"
            ),
        ]

        def migrate(tx: ManagedTransaction) -> None:
            for query in migration_queries:
                try:
                    result = tx.run(query).single()
                    migrated = result["migrated"] if result else 0
                    if migrated > 0:
                        logger.info(
                            "Legacy tenant migration: %d nodes updated — %s",
                            migrated,
                            query.split("(")[1].split(")")[0] if "(" in query else "nodes",
                        )
                except Exception as exc:
                    raise Neo4jSchemaError(
                        "Failed to complete the legacy tenant migration required before "
                        "schema initialization."
                    ) from exc

        try:
            with self._driver.session(**self._session_options()) as session:
                session.execute_write(migrate)
        except Neo4jSchemaError:
            raise
        except Exception as exc:
            raise Neo4jSchemaError(
                "Failed to complete the legacy tenant migration required before "
                "schema initialization."
            ) from exc

    def ingest_document(
        self,
        doc: GraphIRDocument,
        *,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        """Ingest a GraphIRDocument into Neo4j with full idempotency."""
        self._ensure_open()
        timestamp = datetime.now(timezone.utc).isoformat()
        effective_tenant = (
            tenant_id
            or (doc.metadata.get("tenant_id") if doc.metadata else None)
            or "default_tenant"
        )

        with self._driver.session(**self._session_options()) as session:
            return session.execute_write(self._ingest_transaction, doc, timestamp, effective_tenant)

    def _ingest_transaction(
        self,
        tx: ManagedTransaction,
        doc: GraphIRDocument,
        timestamp: str,
        tenant_id: str = "default_tenant",
    ) -> dict[str, Any]:
        # 1. Upsert Document node
        content_sha256 = doc.metadata.get("content_sha256") if doc.metadata else None
        doc_query = (
            "MERGE (d:Document {id: $doc_id, tenant_id: $tenant_id}) "
            "ON CREATE SET d.created_at = $timestamp, d.tenant_id = $tenant_id "
            "SET d.raw_text = $raw_text, "
            "    d.content_sha256 = $content_sha256, "
            "    d.tenant_id = $tenant_id, "
            "    d.updated_at = $timestamp"
        )
        tx.run(
            doc_query,
            doc_id=doc.document_id,
            tenant_id=tenant_id,
            raw_text=doc.raw_text,
            content_sha256=content_sha256,
            timestamp=timestamp,
        )

        # Build node id map (prefer canonical_id over original id, scoped by tenant)
        node_id_map: dict[str, str] = {}
        quarantined_node_ids: set[str] = set()
        for node in doc.nodes:
            target_id = entity_identity(node, doc.document_id, tenant_id)

            node_id_map[node.id] = target_id
            if node.canonical_id and not is_document_scoped(node.label):
                node_id_map[node.canonical_id] = target_id
            if (
                getattr(node, "confidence_level", "HIGH") == "LOW"
                or is_quarantine_candidate(getattr(node, "review_status", "AUTO_APPROVED"))
                or bool(node.properties.get("quarantined"))
            ):
                quarantined_node_ids.add(target_id)
                quarantined_node_ids.add(node.id)

        # 2. Upsert Entities & Document MENTIONS
        for node in doc.nodes:
            clean_label = sanitize_label(node.label)
            node_props = entity_properties(node, doc.document_id)
            entity_id = node_id_map[node.id]
            raw_mention = node.raw_mention or node.provenance_span or node.name
            is_node_quarantined = entity_id in quarantined_node_ids

            target_entity_label = "QuarantineEntity" if is_node_quarantined else "Entity"
            target_mention_rel = "QUARANTINED_MENTIONS" if is_node_quarantined else "MENTIONS"

            node_query = (
                f"MERGE (e:`{target_entity_label}` {{id: $id, tenant_id: $tenant_id}}) "
                f"ON CREATE SET e.created_at = $timestamp, "
                f"              e.tenant_id = $tenant_id, "
                f"              e.aliases_observed = CASE "
                f"                  WHEN $raw_mention IS NOT NULL THEN [$raw_mention] "
                f"                  ELSE [] "
                f"              END "
                f"SET e:`{clean_label}`, "
                f"    e.name = $name, "
                f"    e.label = $label, "
                f"    e.canonical_id = $canonical_id, "
                f"    e.tenant_id = $tenant_id, "
                f"    e.resolution_confidence = $resolution_confidence, "
                f"    e.confidence_score = $confidence_score, "
                f"    e.confidence_level = $confidence_level, "
                f"    e.review_status = $review_status, "
                f"    e.provenance_span = $provenance_span, "
                f"    e.updated_at = $timestamp, "
                f"    e.aliases_observed = CASE "
                f"        WHEN $raw_mention IS NOT NULL "
                f"             AND NOT $raw_mention IN coalesce(e.aliases_observed, []) "
                f"        THEN coalesce(e.aliases_observed, []) + [$raw_mention] "
                f"        ELSE coalesce(e.aliases_observed, []) "
                f"    END, "
                f"    e += $properties"
            )
            tx.run(
                node_query,
                id=entity_id,
                tenant_id=tenant_id,
                label=node.label,
                name=node.name,
                canonical_id=node.canonical_id,
                resolution_confidence=node.resolution_confidence,
                confidence_score=getattr(node, "confidence_score", 1.0),
                confidence_level=getattr(node, "confidence_level", "HIGH"),
                review_status=getattr(node, "review_status", "AUTO_APPROVED"),
                raw_mention=raw_mention,
                provenance_span=node.provenance_span,
                properties=node_props,
                timestamp=timestamp,
            )

            # Mentions relationship
            mentions_query = (
                "MERGE (d:Document {id: $doc_id, tenant_id: $tenant_id}) "
                f"MERGE (e:`{target_entity_label}` {{id: $node_id, tenant_id: $tenant_id}}) "
                f"MERGE (d)-[r:`{target_mention_rel}` {{tenant_id: $tenant_id}}]->(e) "
                "ON CREATE SET r.created_at = $timestamp, "
                "              r.tenant_id = $tenant_id, "
                "              r.raw_mention = $raw_mention "
                "SET r.raw_mention = coalesce($raw_mention, r.raw_mention), "
                "    r.tenant_id = $tenant_id, "
                "    r.updated_at = $timestamp"
            )
            tx.run(
                mentions_query,
                doc_id=doc.document_id,
                node_id=entity_id,
                tenant_id=tenant_id,
                raw_mention=raw_mention,
                timestamp=timestamp,
            )

        # 3. Upsert Relationships
        for edge in doc.edges:
            clean_rel = sanitize_relation_type(edge.relation_type)
            edge_props = serialize_properties(edge.properties)
            src_id = node_id_map.get(edge.source_id, edge.source_id)
            tgt_id = node_id_map.get(edge.target_id, edge.target_id)
            is_edge_quarantined = (
                getattr(edge, "confidence_level", "HIGH") == "LOW"
                or is_quarantine_candidate(getattr(edge, "review_status", "AUTO_APPROVED"))
                or bool(edge.properties.get("quarantined"))
                or src_id in quarantined_node_ids
                or tgt_id in quarantined_node_ids
            )

            if is_edge_quarantined:
                rel_query = (
                    "MATCH (s {id: $source_id, tenant_id: $tenant_id}) "
                    "WHERE s:Entity OR s:QuarantineEntity "
                    "MATCH (t {id: $target_id, tenant_id: $tenant_id}) "
                    "WHERE t:Entity OR t:QuarantineEntity "
                    "MERGE (s)-[r:QUARANTINED_RELATION {tenant_id: $tenant_id}]->(t) "
                    "ON CREATE SET r.created_at = $timestamp, r.tenant_id = $tenant_id "
                    "SET r.original_type = $original_type, "
                    "    r.confidence = $confidence, "
                    "    r.confidence_score = $confidence_score, "
                    "    r.confidence_level = $confidence_level, "
                    "    r.review_status = $review_status, "
                    "    r.tenant_id = $tenant_id, "
                    "    r.updated_at = $timestamp, "
                    "    r += $properties"
                )
                tx.run(
                    rel_query,
                    source_id=src_id,
                    target_id=tgt_id,
                    tenant_id=tenant_id,
                    original_type=clean_rel,
                    confidence=edge.confidence,
                    confidence_score=getattr(edge, "confidence_score", edge.confidence),
                    confidence_level=getattr(edge, "confidence_level", "LOW"),
                    review_status=getattr(edge, "review_status", ReviewStatus.PENDING_REVIEW.value),
                    properties=edge_props,
                    timestamp=timestamp,
                )
            else:
                rel_query = (
                    f"MERGE (s:Entity {{id: $source_id, tenant_id: $tenant_id}}) "
                    f"MERGE (t:Entity {{id: $target_id, tenant_id: $tenant_id}}) "
                    f"MERGE (s)-[r:`{clean_rel}` {{tenant_id: $tenant_id}}]->(t) "
                    f"ON CREATE SET r.created_at = $timestamp, r.tenant_id = $tenant_id "
                    f"SET r.confidence = $confidence, "
                    f"    r.confidence_score = $confidence_score, "
                    f"    r.confidence_level = $confidence_level, "
                    f"    r.review_status = $review_status, "
                    f"    r.tenant_id = $tenant_id, "
                    f"    r.updated_at = $timestamp, "
                    f"    r += $properties"
                )
                tx.run(
                    rel_query,
                    source_id=src_id,
                    target_id=tgt_id,
                    tenant_id=tenant_id,
                    confidence=edge.confidence,
                    confidence_score=getattr(edge, "confidence_score", edge.confidence),
                    confidence_level=getattr(edge, "confidence_level", "HIGH"),
                    review_status=getattr(edge, "review_status", "AUTO_APPROVED"),
                    properties=edge_props,
                    timestamp=timestamp,
                )

        return {
            "document_id": doc.document_id,
            "nodes_ingested": len(doc.nodes),
            "edges_ingested": len(doc.edges),
            "status": "success",
            "timestamp": timestamp,
        }

    def bulk_ingest_documents(
        self,
        docs: list[GraphIRDocument],
        *,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        """Ingest multiple GraphIRDocuments in a single Cypher UNWIND transaction."""
        self._ensure_open()
        if not docs:
            return {
                "documents_ingested": 0,
                "nodes_ingested": 0,
                "edges_ingested": 0,
                "status": "success",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

        timestamp = datetime.now(timezone.utc).isoformat()
        with self._driver.session(**self._session_options()) as session:
            return session.execute_write(self._bulk_ingest_transaction, docs, timestamp, tenant_id)

    def _bulk_ingest_transaction(
        self,
        tx: ManagedTransaction,
        docs: list[GraphIRDocument],
        timestamp: str,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        # 1. Bulk upsert Document nodes
        doc_batch = [
            {
                "id": doc.document_id,
                "tenant_id": (
                    tenant_id
                    or (doc.metadata.get("tenant_id") if doc.metadata else None)
                    or "default_tenant"
                ),
                "raw_text": doc.raw_text,
                "content_sha256": doc.metadata.get("content_sha256") if doc.metadata else None,
                "timestamp": timestamp,
            }
            for doc in docs
        ]
        doc_query = (
            "UNWIND $batch AS doc "
            "MERGE (d:Document {id: doc.id, tenant_id: doc.tenant_id}) "
            "ON CREATE SET d.created_at = doc.timestamp, d.tenant_id = doc.tenant_id "
            "SET d.raw_text = doc.raw_text, "
            "    d.content_sha256 = doc.content_sha256, "
            "    d.tenant_id = doc.tenant_id, "
            "    d.updated_at = doc.timestamp"
        )
        tx.run(doc_query, batch=doc_batch)

        # 2. Collect & deduplicate entities across documents, grouped by label and quarantine status
        entities_by_label: dict[str, dict[str, dict[str, Any]]] = {}
        quarantined_entities_by_label: dict[str, dict[str, dict[str, Any]]] = {}
        mentions_batch: list[dict[str, Any]] = []
        quarantined_mentions_batch: list[dict[str, Any]] = []
        doc_id_maps: dict[tuple[str, str], dict[str, str]] = {}
        all_quarantined_node_ids: set[str] = set()
        unique_entity_ids: set[str] = set()

        for doc in docs:
            doc_meta_tenant = doc.metadata.get("tenant_id") if doc.metadata else None
            doc_tenant = tenant_id or doc_meta_tenant or "default_tenant"
            node_id_map: dict[str, str] = {}
            for node in doc.nodes:
                target_id = entity_identity(node, doc.document_id, doc_tenant)

                node_id_map[node.id] = target_id
                if node.canonical_id and not is_document_scoped(node.label):
                    node_id_map[node.canonical_id] = target_id

                if (
                    getattr(node, "confidence_level", "HIGH") == "LOW"
                    or is_quarantine_candidate(getattr(node, "review_status", "AUTO_APPROVED"))
                    or bool(node.properties.get("quarantined"))
                ):
                    all_quarantined_node_ids.add(target_id)

            doc_id_maps[(doc_tenant, doc.document_id)] = node_id_map

            for node in doc.nodes:
                clean_label = sanitize_label(node.label)
                entity_id = node_id_map[node.id]
                unique_entity_ids.add(entity_id)
                raw_mention = node.raw_mention or node.provenance_span or node.name
                node_props = entity_properties(node, doc.document_id)
                is_node_quarantined = entity_id in all_quarantined_node_ids

                target_dict = (
                    quarantined_entities_by_label if is_node_quarantined else entities_by_label
                )

                if clean_label not in target_dict:
                    target_dict[clean_label] = {}

                dedup_key = f"{entity_id}:{doc_tenant}"
                if dedup_key not in target_dict[clean_label]:
                    target_dict[clean_label][dedup_key] = {
                        "id": entity_id,
                        "tenant_id": doc_tenant,
                        "name": node.name,
                        "label": node.label,
                        "canonical_id": node.canonical_id,
                        "resolution_confidence": node.resolution_confidence,
                        "confidence_score": getattr(node, "confidence_score", 1.0),
                        "confidence_level": getattr(node, "confidence_level", "HIGH"),
                        "review_status": getattr(node, "review_status", "AUTO_APPROVED"),
                        "provenance_span": node.provenance_span,
                        "properties": node_props,
                        "aliases": [raw_mention] if raw_mention else [],
                    }
                else:
                    existing = target_dict[clean_label][dedup_key]
                    if raw_mention and raw_mention not in existing["aliases"]:
                        existing["aliases"].append(raw_mention)
                    existing["properties"].update(node_props)
                    if node.resolution_confidence is not None:
                        current_conf = existing.get("resolution_confidence") or 0.0
                        existing["resolution_confidence"] = max(
                            current_conf, node.resolution_confidence
                        )

                # Mentions relationship item
                mention_item = {
                    "doc_id": doc.document_id,
                    "entity_id": entity_id,
                    "tenant_id": doc_tenant,
                    "raw_mention": raw_mention,
                    "timestamp": timestamp,
                }
                if is_node_quarantined:
                    quarantined_mentions_batch.append(mention_item)
                else:
                    mentions_batch.append(mention_item)

        # Execute Entity UNWIND for Approved Main Graph (:Entity)
        for clean_label, label_map in entities_by_label.items():
            entities_list = list(label_map.values())
            entity_query = (
                f"UNWIND $batch AS e_data "
                f"MERGE (e:Entity {{id: e_data.id, tenant_id: e_data.tenant_id}}) "
                f"ON CREATE SET e.created_at = $timestamp, "
                f"              e.tenant_id = e_data.tenant_id, "
                f"              e.aliases_observed = e_data.aliases "
                f"SET e:`{clean_label}`, "
                f"    e.name = e_data.name, "
                f"    e.label = e_data.label, "
                f"    e.canonical_id = e_data.canonical_id, "
                f"    e.tenant_id = e_data.tenant_id, "
                f"    e.resolution_confidence = e_data.resolution_confidence, "
                f"    e.confidence_score = e_data.confidence_score, "
                f"    e.confidence_level = e_data.confidence_level, "
                f"    e.review_status = e_data.review_status, "
                f"    e.provenance_span = e_data.provenance_span, "
                f"    e.updated_at = $timestamp, "
                f"    e.aliases_observed = reduce("
                f"        acc = coalesce(e.aliases_observed, []), a IN e_data.aliases | "
                f"        CASE WHEN a IN acc THEN acc ELSE acc + [a] END"
                f"    ), "
                f"    e += e_data.properties"
            )
            tx.run(entity_query, batch=entities_list, timestamp=timestamp)

        # Execute Entity UNWIND for Quarantine Store (:QuarantineEntity)
        for clean_label, label_map in quarantined_entities_by_label.items():
            q_entities_list = list(label_map.values())
            q_entity_query = (
                f"UNWIND $batch AS q_data "
                f"MERGE (q:QuarantineEntity {{id: q_data.id, tenant_id: q_data.tenant_id}}) "
                f"ON CREATE SET q.created_at = $timestamp, "
                f"              q.tenant_id = q_data.tenant_id, "
                f"              q.aliases_observed = q_data.aliases "
                f"SET q:`{clean_label}`, "
                f"    q.name = q_data.name, "
                f"    q.label = q_data.label, "
                f"    q.canonical_id = q_data.canonical_id, "
                f"    q.tenant_id = q_data.tenant_id, "
                f"    q.resolution_confidence = q_data.resolution_confidence, "
                f"    q.confidence_score = q_data.confidence_score, "
                f"    q.confidence_level = q_data.confidence_level, "
                f"    q.review_status = q_data.review_status, "
                f"    q.provenance_span = q_data.provenance_span, "
                f"    q.updated_at = $timestamp, "
                f"    q.aliases_observed = reduce("
                f"        acc = coalesce(q.aliases_observed, []), a IN q_data.aliases | "
                f"        CASE WHEN a IN acc THEN acc ELSE acc + [a] END"
                f"    ), "
                f"    q += q_data.properties"
            )
            tx.run(q_entity_query, batch=q_entities_list, timestamp=timestamp)

        # 3. Bulk upsert Mentions relationships
        if mentions_batch:
            mentions_query = (
                "UNWIND $batch AS m "
                "MATCH (d:Document {id: m.doc_id, tenant_id: m.tenant_id}) "
                "MATCH (e:Entity {id: m.entity_id, tenant_id: m.tenant_id}) "
                "MERGE (d)-[r:MENTIONS {tenant_id: m.tenant_id}]->(e) "
                "ON CREATE SET r.created_at = m.timestamp, "
                "              r.tenant_id = m.tenant_id, "
                "              r.raw_mention = m.raw_mention "
                "SET r.raw_mention = coalesce(m.raw_mention, r.raw_mention), "
                "    r.tenant_id = m.tenant_id, "
                "    r.updated_at = m.timestamp"
            )
            tx.run(mentions_query, batch=mentions_batch)

        if quarantined_mentions_batch:
            q_mentions_query = (
                "UNWIND $batch AS m "
                "MATCH (d:Document {id: m.doc_id, tenant_id: m.tenant_id}) "
                "MATCH (q:QuarantineEntity {id: m.entity_id, tenant_id: m.tenant_id}) "
                "MERGE (d)-[r:QUARANTINED_MENTIONS {tenant_id: m.tenant_id}]->(q) "
                "ON CREATE SET r.created_at = m.timestamp, "
                "              r.tenant_id = m.tenant_id, "
                "              r.raw_mention = m.raw_mention "
                "SET r.raw_mention = coalesce(m.raw_mention, r.raw_mention), "
                "    r.tenant_id = m.tenant_id, "
                "    r.updated_at = m.timestamp"
            )
            tx.run(q_mentions_query, batch=quarantined_mentions_batch)

        # 4. Group edges by relation type & bulk upsert (Main vs Quarantined)
        edges_by_rel: dict[str, list[dict[str, Any]]] = {}
        quarantined_edges_batch: list[dict[str, Any]] = []
        total_edges_count = 0

        for doc in docs:
            doc_meta_tenant = doc.metadata.get("tenant_id") if doc.metadata else None
            doc_tenant = tenant_id or doc_meta_tenant or "default_tenant"
            node_id_map = doc_id_maps[(doc_tenant, doc.document_id)]
            for edge in doc.edges:
                clean_rel = sanitize_relation_type(edge.relation_type)
                src_id = node_id_map.get(edge.source_id, edge.source_id)
                tgt_id = node_id_map.get(edge.target_id, edge.target_id)
                edge_props = serialize_properties(edge.properties)

                is_edge_quarantined = (
                    getattr(edge, "confidence_level", "HIGH") == "LOW"
                    or is_quarantine_candidate(getattr(edge, "review_status", "AUTO_APPROVED"))
                    or bool(edge.properties.get("quarantined"))
                    or src_id in all_quarantined_node_ids
                    or tgt_id in all_quarantined_node_ids
                )

                edge_item = {
                    "source_id": src_id,
                    "target_id": tgt_id,
                    "tenant_id": doc_tenant,
                    "confidence": edge.confidence,
                    "confidence_score": getattr(edge, "confidence_score", edge.confidence),
                    "confidence_level": getattr(edge, "confidence_level", "HIGH"),
                    "review_status": getattr(edge, "review_status", "AUTO_APPROVED"),
                    "original_type": clean_rel,
                    "properties": edge_props,
                    "timestamp": timestamp,
                }

                if is_edge_quarantined:
                    edge_item["confidence_level"] = "LOW"
                    edge_item["review_status"] = ReviewStatus.PENDING_REVIEW.value
                    quarantined_edges_batch.append(edge_item)
                else:
                    if clean_rel not in edges_by_rel:
                        edges_by_rel[clean_rel] = []
                    edges_by_rel[clean_rel].append(edge_item)

                total_edges_count += 1

        for clean_rel, edge_list in edges_by_rel.items():
            rel_query = (
                f"UNWIND $batch AS rel "
                f"MATCH (s:Entity {{id: rel.source_id, tenant_id: rel.tenant_id}}) "
                f"MATCH (t:Entity {{id: rel.target_id, tenant_id: rel.tenant_id}}) "
                f"MERGE (s)-[r:`{clean_rel}` {{tenant_id: rel.tenant_id}}]->(t) "
                f"ON CREATE SET r.created_at = rel.timestamp, r.tenant_id = rel.tenant_id "
                f"SET r.confidence = rel.confidence, "
                f"    r.confidence_score = rel.confidence_score, "
                f"    r.confidence_level = rel.confidence_level, "
                f"    r.review_status = rel.review_status, "
                f"    r.tenant_id = rel.tenant_id, "
                f"    r.updated_at = rel.timestamp, "
                f"    r += rel.properties"
            )
            tx.run(rel_query, batch=edge_list)

        if quarantined_edges_batch:
            q_rel_query = (
                "UNWIND $batch AS rel "
                "MATCH (s {id: rel.source_id, tenant_id: rel.tenant_id}) "
                "WHERE s:Entity OR s:QuarantineEntity "
                "MATCH (t {id: rel.target_id, tenant_id: rel.tenant_id}) "
                "WHERE t:Entity OR t:QuarantineEntity "
                "MERGE (s)-[r:QUARANTINED_RELATION {tenant_id: rel.tenant_id}]->(t) "
                "ON CREATE SET r.created_at = rel.timestamp, r.tenant_id = rel.tenant_id "
                "SET r.original_type = rel.original_type, "
                "    r.confidence = rel.confidence, "
                "    r.confidence_score = rel.confidence_score, "
                "    r.confidence_level = rel.confidence_level, "
                "    r.review_status = rel.review_status, "
                "    r.tenant_id = rel.tenant_id, "
                "    r.updated_at = rel.timestamp, "
                "    r += rel.properties"
            )
            tx.run(q_rel_query, batch=quarantined_edges_batch)

        return {
            "documents_ingested": len(docs),
            "nodes_ingested": len(unique_entity_ids),
            "edges_ingested": total_edges_count,
            "status": "success",
            "timestamp": timestamp,
        }

    def approve_quarantined_record(
        self,
        record_id: str,
        reviewer_id: str,
        audit_logger: Any | None = None,
        *,
        tenant_id: str,
    ) -> bool:
        from medtext2kg.quarantine.adjudicator import QuarantineAdjudicator

        self._ensure_open()
        QuarantineAdjudicator(self, audit_logger).adjudicate(
            item_id=record_id,
            action="APPROVE",
            reviewer_id=reviewer_id,
            tenant_id=tenant_id,
        )
        return True

    def reject_quarantined_record(
        self,
        record_id: str,
        reviewer_id: str,
        reason: str = "",
        audit_logger: Any | None = None,
        *,
        tenant_id: str,
    ) -> bool:
        from medtext2kg.quarantine.adjudicator import QuarantineAdjudicator

        self._ensure_open()
        QuarantineAdjudicator(self, audit_logger).adjudicate(
            item_id=record_id,
            action="REJECT",
            reviewer_id=reviewer_id,
            tenant_id=tenant_id,
            rationale=reason,
        )
        return True

    def close(self) -> None:
        """Close driver if owned."""
        if self._closed:
            return
        if self._owns_driver and self._driver is not None:
            self._driver.close()
        self._closed = True

    def __enter__(self) -> Self:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @contextmanager
    def session(self) -> Iterator[Any]:
        """Public Neo4j session context manager for higher-level services."""
        self._ensure_open()
        with self._driver.session(**self._session_options()) as session:
            yield session

    def write_transaction(self, work: Callable[[ManagedTransaction], Any], **kwargs: Any) -> Any:
        """Run a write transaction through the public session API."""
        with self.session() as session:
            return session.execute_write(work, **kwargs)

    def _session_options(self) -> dict[str, str]:
        return {"database": self._database} if self._database is not None else {}

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Neo4jSink is closed")
