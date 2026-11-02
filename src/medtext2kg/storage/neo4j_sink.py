"""Idempotent Neo4j Knowledge Graph Sink for GraphIR documents."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from types import TracebackType
from typing import Any, Self

from neo4j import Driver, GraphDatabase, ManagedTransaction
from pydantic import SecretStr

from medtext2kg.config import Settings, get_settings
from medtext2kg.graphir.models import GraphIRDocument

logger = logging.getLogger(__name__)

IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")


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
        if not clean_key:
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
            if not raw_password:
                raw_password = "MedText2KG@2026"

            self._driver = GraphDatabase.driver(
                target_uri,
                auth=(target_user, raw_password),
            )

        self._closed = False

    @property
    def driver(self) -> Driver:
        return self._driver

    def init_constraints(self) -> None:
        """Create uniqueness constraints for Entity and Document nodes."""
        self._ensure_open()
        constraints = [
            (
                "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS "
                "FOR (n:Entity) REQUIRE n.id IS UNIQUE"
            ),
            (
                "CREATE CONSTRAINT document_id_unique IF NOT EXISTS "
                "FOR (d:Document) REQUIRE d.id IS UNIQUE"
            ),
        ]
        with self._driver.session(**self._session_options()) as session:
            for query in constraints:
                try:
                    session.run(query).consume()
                    logger.info("Executed Neo4j constraint: %s", query)
                except Exception as exc:
                    logger.warning("Failed executing constraint %r: %s", query, exc)

    def ingest_document(self, doc: GraphIRDocument) -> dict[str, Any]:
        """Ingest a GraphIRDocument into Neo4j with full idempotency."""
        self._ensure_open()
        timestamp = datetime.now(timezone.utc).isoformat()

        with self._driver.session(**self._session_options()) as session:
            return session.execute_write(self._ingest_transaction, doc, timestamp)

    def _ingest_transaction(
        self,
        tx: ManagedTransaction,
        doc: GraphIRDocument,
        timestamp: str,
    ) -> dict[str, Any]:
        # 1. Upsert Document node
        doc_query = (
            "MERGE (d:Document {id: $doc_id}) "
            "ON CREATE SET d.created_at = $timestamp "
            "SET d.raw_text = $raw_text, "
            "    d.updated_at = $timestamp"
        )
        tx.run(
            doc_query,
            doc_id=doc.document_id,
            raw_text=doc.raw_text,
            timestamp=timestamp,
        )

        # 2. Upsert Entities & Document MENTIONS
        for node in doc.nodes:
            clean_label = sanitize_label(node.label)
            node_props = serialize_properties(node.properties)

            node_query = (
                f"MERGE (e:Entity {{id: $id}}) "
                f"ON CREATE SET e.created_at = $timestamp "
                f"SET e:`{clean_label}`, "
                f"    e.name = $name, "
                f"    e.label = $label, "
                f"    e.provenance_span = $provenance_span, "
                f"    e.updated_at = $timestamp, "
                f"    e += $properties"
            )
            tx.run(
                node_query,
                id=node.id,
                label=node.label,
                name=node.name,
                provenance_span=node.provenance_span,
                properties=node_props,
                timestamp=timestamp,
            )

            # Mentions relationship
            mentions_query = (
                "MERGE (d:Document {id: $doc_id}) "
                "MERGE (e:Entity {id: $node_id}) "
                "MERGE (d)-[r:MENTIONS]->(e) "
                "ON CREATE SET r.created_at = $timestamp"
            )
            tx.run(
                mentions_query,
                doc_id=doc.document_id,
                node_id=node.id,
                timestamp=timestamp,
            )

        # 3. Upsert Relationships
        for edge in doc.edges:
            clean_rel = sanitize_relation_type(edge.relation_type)
            edge_props = serialize_properties(edge.properties)

            rel_query = (
                f"MERGE (s:Entity {{id: $source_id}}) "
                f"MERGE (t:Entity {{id: $target_id}}) "
                f"MERGE (s)-[r:`{clean_rel}`]->(t) "
                f"ON CREATE SET r.created_at = $timestamp "
                f"SET r.confidence = $confidence, "
                f"    r.updated_at = $timestamp, "
                f"    r += $properties"
            )
            tx.run(
                rel_query,
                source_id=edge.source_id,
                target_id=edge.target_id,
                confidence=edge.confidence,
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

    def _session_options(self) -> dict[str, str]:
        return {"database": self._database} if self._database is not None else {}

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Neo4jSink is closed")
