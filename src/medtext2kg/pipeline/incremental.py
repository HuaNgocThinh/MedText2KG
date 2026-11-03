"""Incremental updates and duplicate processing avoidance for Milestone R4-03.

Provides:
- Deterministic SHA-256 document content hashing.
- State checks against Redis state store and Neo4j Document nodes:
  * SKIP: document_id exists and content_sha256 is unchanged.
  * STALE: document_id exists but content has modified.
  * NEW: document_id has not been seen.
"""

from __future__ import annotations

import hashlib
import logging
import re
from enum import Enum
from typing import Any

from medtext2kg.config import get_settings
from medtext2kg.storage.neo4j_sink import Neo4jSink

logger = logging.getLogger(__name__)


class DocumentUpdateStatus(str, Enum):
    """Incremental status of a clinical document payload."""

    NEW = "NEW"
    SKIP = "SKIP"
    STALE = "STALE"


def compute_content_sha256(text: str) -> str:
    """Compute deterministic SHA-256 hex digest of normalized clinical text."""
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class IncrementalTracker:
    """Tracks document content hashes across Redis and Neo4j to avoid redundant processing."""

    def __init__(
        self,
        redis_client: Any | None = None,
        neo4j_sink: Neo4jSink | None = None,
        *,
        hash_prefix: str = "medtext2kg:dochash:",
        in_memory_fallback: bool = True,
        force_in_memory: bool = False,
    ) -> None:
        self.hash_prefix = hash_prefix
        self.neo4j_sink = neo4j_sink
        self.in_memory_fallback = in_memory_fallback
        self.force_in_memory = force_in_memory

        self._redis = redis_client
        self._is_redis_active = False
        self._mem_hashes: dict[str, str] = {}

        if not self.force_in_memory:
            self._init_redis()

    def _init_redis(self) -> None:
        if self._redis is not None:
            try:
                self._redis.ping()
                self._is_redis_active = True
                return
            except Exception as exc:
                logger.warning("Provided Redis client failed ping: %s", exc)

        try:
            import redis

            settings = get_settings()
            client = redis.Redis(
                host=settings.redis_host,
                port=settings.redis_port,
                db=settings.redis_db,
                socket_timeout=2.0,
            )
            client.ping()
            self._redis = client
            self._is_redis_active = True
            logger.info("IncrementalTracker connected to Redis.")
        except Exception as exc:
            if self.in_memory_fallback:
                self._is_redis_active = False
                logger.info("IncrementalTracker using in-memory state store (%s).", exc)
            else:
                raise

    def get_cached_hash(self, document_id: str) -> str | None:
        """Fetch previously recorded SHA-256 hash from Redis or in-memory store."""
        if self._is_redis_active and self._redis is not None:
            raw = self._redis.get(f"{self.hash_prefix}{document_id}")
            if raw:
                return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            return None
        return self._mem_hashes.get(document_id)

    def get_neo4j_hash(self, document_id: str) -> str | None:
        """Query Neo4j for previously persisted content_sha256 on Document node."""
        if not self.neo4j_sink:
            return None
        query = "MATCH (d:Document {id: $doc_id}) RETURN d.content_sha256 AS content_sha256"
        try:
            with self.neo4j_sink.driver.session(database=self.neo4j_sink.database) as session:
                record = session.run(query, doc_id=document_id).single()
                if record and record["content_sha256"]:
                    return str(record["content_sha256"])
        except Exception as exc:
            logger.warning("Failed querying Neo4j content_sha256 for doc %s: %s", document_id, exc)
        return None

    def check_status(self, document_id: str, raw_text: str) -> tuple[DocumentUpdateStatus, str]:
        """Check incremental status for a document.

        Returns:
            tuple[DocumentUpdateStatus, str]: (Status, current_content_sha256)
        """
        current_hash = compute_content_sha256(raw_text)

        # 1. Check Redis / in-memory cache
        prior_hash = self.get_cached_hash(document_id)

        # 2. Fall back to querying Neo4j Document node
        if prior_hash is None and self.neo4j_sink is not None:
            prior_hash = self.get_neo4j_hash(document_id)
            if prior_hash is not None:
                # Cache the verified hash
                self.record_document(document_id, prior_hash)

        if prior_hash is None:
            return DocumentUpdateStatus.NEW, current_hash

        if prior_hash == current_hash:
            return DocumentUpdateStatus.SKIP, current_hash

        return DocumentUpdateStatus.STALE, current_hash

    def record_document(self, document_id: str, content_sha256: str) -> None:
        """Record or update content hash for document in state store."""
        if self._is_redis_active and self._redis is not None:
            self._redis.set(f"{self.hash_prefix}{document_id}", content_sha256)
        else:
            self._mem_hashes[document_id] = content_sha256

    def filter_documents(
        self,
        items: list[tuple[str, str]],
    ) -> tuple[list[tuple[str, str, str, DocumentUpdateStatus]], list[str]]:
        """Partition list of (doc_id, text) into (to_process, skipped_ids).

        Returns:
            to_process: list of (doc_id, text, current_hash, status) for NEW or STALE docs.
            skipped_ids: list of doc_ids that are SKIP.
        """
        to_process: list[tuple[str, str, str, DocumentUpdateStatus]] = []
        skipped_ids: list[str] = []

        for doc_id, text in items:
            status, cur_hash = self.check_status(doc_id, text)
            if status == DocumentUpdateStatus.SKIP:
                skipped_ids.append(doc_id)
            else:
                to_process.append((doc_id, text, cur_hash, status))

        return to_process, skipped_ids

    def clear(self) -> None:
        """Clear cache state."""
        if self._is_redis_active and self._redis is not None:
            keys = self._redis.keys(f"{self.hash_prefix}*")
            if keys:
                self._redis.delete(*keys)
        self._mem_hashes.clear()
