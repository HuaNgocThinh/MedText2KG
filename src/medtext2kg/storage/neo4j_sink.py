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

    @property
    def database(self) -> str | None:
        return self._database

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

    def init_indexes(self) -> None:
        """Create indexes for performance optimization."""
        self._ensure_open()
        indexes = [
            (
                "CREATE INDEX document_content_hash IF NOT EXISTS "
                "FOR (d:Document) ON (d.content_sha256)"
            ),
        ]
        with self._driver.session(**self._session_options()) as session:
            for query in indexes:
                try:
                    session.run(query).consume()
                    logger.info("Executed Neo4j index: %s", query)
                except Exception as exc:
                    logger.warning("Failed executing index %r: %s", query, exc)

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
        content_sha256 = doc.metadata.get("content_sha256") if doc.metadata else None
        doc_query = (
            "MERGE (d:Document {id: $doc_id}) "
            "ON CREATE SET d.created_at = $timestamp "
            "SET d.raw_text = $raw_text, "
            "    d.content_sha256 = $content_sha256, "
            "    d.updated_at = $timestamp"
        )
        tx.run(
            doc_query,
            doc_id=doc.document_id,
            raw_text=doc.raw_text,
            content_sha256=content_sha256,
            timestamp=timestamp,
        )

        # Build node id map (prefer canonical_id over original id)
        node_id_map: dict[str, str] = {}
        for node in doc.nodes:
            target_id = node.canonical_id or node.id
            node_id_map[node.id] = target_id
            if node.canonical_id:
                node_id_map[node.canonical_id] = target_id

        # 2. Upsert Entities & Document MENTIONS
        for node in doc.nodes:
            clean_label = sanitize_label(node.label)
            node_props = serialize_properties(node.properties)
            entity_id = node_id_map[node.id]
            raw_mention = node.raw_mention or node.provenance_span or node.name

            node_query = (
                f"MERGE (e:Entity {{id: $id}}) "
                f"ON CREATE SET e.created_at = $timestamp, "
                f"              e.aliases_observed = CASE "
                f"                  WHEN $raw_mention IS NOT NULL THEN [$raw_mention] "
                f"                  ELSE [] "
                f"              END "
                f"SET e:`{clean_label}`, "
                f"    e.name = $name, "
                f"    e.label = $label, "
                f"    e.canonical_id = $canonical_id, "
                f"    e.resolution_confidence = $resolution_confidence, "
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
                label=node.label,
                name=node.name,
                canonical_id=node.canonical_id,
                resolution_confidence=node.resolution_confidence,
                raw_mention=raw_mention,
                provenance_span=node.provenance_span,
                properties=node_props,
                timestamp=timestamp,
            )

            # Mentions relationship
            mentions_query = (
                "MERGE (d:Document {id: $doc_id}) "
                "MERGE (e:Entity {id: $node_id}) "
                "MERGE (d)-[r:MENTIONS]->(e) "
                "ON CREATE SET r.created_at = $timestamp, "
                "              r.raw_mention = $raw_mention "
                "SET r.raw_mention = coalesce($raw_mention, r.raw_mention), "
                "    r.updated_at = $timestamp"
            )
            tx.run(
                mentions_query,
                doc_id=doc.document_id,
                node_id=entity_id,
                raw_mention=raw_mention,
                timestamp=timestamp,
            )

        # 3. Upsert Relationships
        for edge in doc.edges:
            clean_rel = sanitize_relation_type(edge.relation_type)
            edge_props = serialize_properties(edge.properties)
            src_id = node_id_map.get(edge.source_id, edge.source_id)
            tgt_id = node_id_map.get(edge.target_id, edge.target_id)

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
                source_id=src_id,
                target_id=tgt_id,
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

    def bulk_ingest_documents(self, docs: list[GraphIRDocument]) -> dict[str, Any]:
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
            return session.execute_write(self._bulk_ingest_transaction, docs, timestamp)

    def _bulk_ingest_transaction(
        self,
        tx: ManagedTransaction,
        docs: list[GraphIRDocument],
        timestamp: str,
    ) -> dict[str, Any]:
        # 1. Bulk upsert Document nodes
        doc_batch = [
            {
                "id": doc.document_id,
                "raw_text": doc.raw_text,
                "content_sha256": doc.metadata.get("content_sha256"),
                "timestamp": timestamp,
            }
            for doc in docs
        ]
        doc_query = (
            "UNWIND $batch AS doc "
            "MERGE (d:Document {id: doc.id}) "
            "ON CREATE SET d.created_at = doc.timestamp "
            "SET d.raw_text = doc.raw_text, "
            "    d.content_sha256 = doc.content_sha256, "
            "    d.updated_at = doc.timestamp"
        )
        tx.run(doc_query, batch=doc_batch)

        # 2. Collect & deduplicate entities across documents, grouped by label
        entities_by_label: dict[str, dict[str, dict[str, Any]]] = {}
        mentions_batch: list[dict[str, Any]] = []
        doc_id_maps: dict[str, dict[str, str]] = {}
        unique_entity_ids: set[str] = set()

        for doc in docs:
            node_id_map: dict[str, str] = {}
            for node in doc.nodes:
                target_id = node.canonical_id or node.id
                node_id_map[node.id] = target_id
                if node.canonical_id:
                    node_id_map[node.canonical_id] = target_id

            doc_id_maps[doc.document_id] = node_id_map

            for node in doc.nodes:
                clean_label = sanitize_label(node.label)
                entity_id = node_id_map[node.id]
                unique_entity_ids.add(entity_id)
                raw_mention = node.raw_mention or node.provenance_span or node.name
                node_props = serialize_properties(node.properties)

                if clean_label not in entities_by_label:
                    entities_by_label[clean_label] = {}

                if entity_id not in entities_by_label[clean_label]:
                    entities_by_label[clean_label][entity_id] = {
                        "id": entity_id,
                        "name": node.name,
                        "label": node.label,
                        "canonical_id": node.canonical_id,
                        "resolution_confidence": node.resolution_confidence,
                        "provenance_span": node.provenance_span,
                        "properties": node_props,
                        "aliases": [raw_mention] if raw_mention else [],
                    }
                else:
                    existing = entities_by_label[clean_label][entity_id]
                    if raw_mention and raw_mention not in existing["aliases"]:
                        existing["aliases"].append(raw_mention)
                    existing["properties"].update(node_props)
                    if node.resolution_confidence is not None:
                        current_conf = existing.get("resolution_confidence") or 0.0
                        existing["resolution_confidence"] = max(
                            current_conf, node.resolution_confidence
                        )

                # Mentions relationship item
                mentions_batch.append(
                    {
                        "doc_id": doc.document_id,
                        "entity_id": entity_id,
                        "raw_mention": raw_mention,
                        "timestamp": timestamp,
                    }
                )

        # Execute Entity UNWIND per label
        for clean_label, label_map in entities_by_label.items():
            entities_list = list(label_map.values())
            entity_query = (
                f"UNWIND $batch AS e_data "
                f"MERGE (e:Entity {{id: e_data.id}}) "
                f"ON CREATE SET e.created_at = $timestamp, "
                f"              e.aliases_observed = e_data.aliases "
                f"SET e:`{clean_label}`, "
                f"    e.name = e_data.name, "
                f"    e.label = e_data.label, "
                f"    e.canonical_id = e_data.canonical_id, "
                f"    e.resolution_confidence = e_data.resolution_confidence, "
                f"    e.provenance_span = e_data.provenance_span, "
                f"    e.updated_at = $timestamp, "
                f"    e.aliases_observed = reduce("
                f"        acc = coalesce(e.aliases_observed, []), a IN e_data.aliases | "
                f"        CASE WHEN a IN acc THEN acc ELSE acc + [a] END"
                f"    ), "
                f"    e += e_data.properties"
            )
            tx.run(entity_query, batch=entities_list, timestamp=timestamp)

        # 3. Bulk upsert Mentions relationships
        if mentions_batch:
            mentions_query = (
                "UNWIND $batch AS m "
                "MATCH (d:Document {id: m.doc_id}) "
                "MATCH (e:Entity {id: m.entity_id}) "
                "MERGE (d)-[r:MENTIONS]->(e) "
                "ON CREATE SET r.created_at = m.timestamp, "
                "              r.raw_mention = m.raw_mention "
                "SET r.raw_mention = coalesce(m.raw_mention, r.raw_mention), "
                "    r.updated_at = m.timestamp"
            )
            tx.run(mentions_query, batch=mentions_batch)

        # 4. Group edges by relation type & bulk upsert
        edges_by_rel: dict[str, list[dict[str, Any]]] = {}
        total_edges_count = 0

        for doc in docs:
            node_id_map = doc_id_maps[doc.document_id]
            for edge in doc.edges:
                clean_rel = sanitize_relation_type(edge.relation_type)
                src_id = node_id_map.get(edge.source_id, edge.source_id)
                tgt_id = node_id_map.get(edge.target_id, edge.target_id)
                edge_props = serialize_properties(edge.properties)

                if clean_rel not in edges_by_rel:
                    edges_by_rel[clean_rel] = []

                edges_by_rel[clean_rel].append(
                    {
                        "source_id": src_id,
                        "target_id": tgt_id,
                        "confidence": edge.confidence,
                        "properties": edge_props,
                        "timestamp": timestamp,
                    }
                )
                total_edges_count += 1

        for clean_rel, edge_list in edges_by_rel.items():
            rel_query = (
                f"UNWIND $batch AS rel "
                f"MATCH (s:Entity {{id: rel.source_id}}) "
                f"MATCH (t:Entity {{id: rel.target_id}}) "
                f"MERGE (s)-[r:`{clean_rel}`]->(t) "
                f"ON CREATE SET r.created_at = rel.timestamp "
                f"SET r.confidence = rel.confidence, "
                f"    r.updated_at = rel.timestamp, "
                f"    r += rel.properties"
            )
            tx.run(rel_query, batch=edge_list)

        return {
            "documents_ingested": len(docs),
            "nodes_ingested": len(unique_entity_ids),
            "edges_ingested": total_edges_count,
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
