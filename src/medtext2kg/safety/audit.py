"""Immutable audit logging module for clinical knowledge graph operations (R4-04).

Tracks all pipeline lifecycle actions:
- INGEST_APPROVED: Directly ingested into Main Graph
- QUARANTINED: Low-confidence or unverified items isolated into Quarantine Graph
- REJECTED: Schema/ontology violations discarded
- MANUAL_APPROVED: Promoted from Quarantine to Main Graph by Human Reviewer
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

DEFAULT_AUDIT_LOG_PATH = Path("data/audit/audit_log.jsonl")


class AuditRecord(BaseModel):
    """Immutable audit trail entry for clinical KG ingestion and review."""

    audit_id: str = Field(
        default_factory=lambda: f"audit-{uuid4().hex[:12]}",
        description="Unique audit record identifier",
    )
    document_id: str = Field(..., description="Target document ID")
    actor: str = Field(
        default="SYSTEM_PIPELINE",
        description="Actor performing action (e.g. SYSTEM_PIPELINE, HUMAN_REVIEWER)",
    )
    action: str = Field(
        ...,
        description="Action type: INGEST_APPROVED, QUARANTINED, REJECTED, MANUAL_APPROVED",
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="UTC ISO-8601 timestamp of action",
    )
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured contextual metadata (e.g. counts, reason, scores)",
    )


class AuditLogger:
    """Thread-safe append-only audit logger writing to JSONL storage."""

    def __init__(self, log_path: Path | str | None = None) -> None:
        self.log_path = Path(log_path or DEFAULT_AUDIT_LOG_PATH)
        self._lock = Lock()
        self._ensure_parent_dir()

    def _ensure_parent_dir(self) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            logger.warning("Could not create parent dir for audit log %s: %s", self.log_path, exc)

    def log(
        self,
        document_id: str,
        action: str,
        *,
        actor: str = "SYSTEM_PIPELINE",
        details: dict[str, Any] | None = None,
    ) -> AuditRecord:
        """Create and append an immutable audit record to JSONL log file."""
        record = AuditRecord(
            document_id=document_id,
            actor=actor,
            action=action,
            details=details or {},
        )
        line = record.model_dump_json() + "\n"

        with self._lock:
            self._ensure_parent_dir()
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line)

        logger.debug(
            "Audit event logged: [%s] action=%s doc=%s actor=%s",
            record.audit_id,
            record.action,
            record.document_id,
            record.actor,
        )
        return record

    def get_records(
        self,
        *,
        document_id: str | None = None,
        action: str | None = None,
        actor: str | None = None,
        limit: int | None = None,
    ) -> list[AuditRecord]:
        """Query and filter audit records from log file."""
        if not self.log_path.exists():
            return []

        results: list[AuditRecord] = []
        with self._lock:
            with self.log_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = AuditRecord.model_validate_json(line)
                        if document_id and record.document_id != document_id:
                            continue
                        if action and record.action != action:
                            continue
                        if actor and record.actor != actor:
                            continue
                        results.append(record)
                        if limit and len(results) >= limit:
                            break
                    except Exception as exc:
                        logger.warning("Corrupt audit line skipped: %s (%s)", line, exc)

        return results

    def clear(self) -> None:
        """Clear audit log file (useful in test fixtures)."""
        with self._lock:
            if self.log_path.exists():
                self.log_path.unlink()
