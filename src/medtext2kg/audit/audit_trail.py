"""Immutable audit logging module for enterprise clinical compliance and multi-tenancy (R5-01)."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

DEFAULT_AUDIT_LOG_PATH = Path("data/audit/audit_log.jsonl")


class AuditLogEntry(BaseModel):
    """Immutable audit trail record for clinical access, operations, and PHI tracking."""

    model_config = ConfigDict(populate_by_name=True)

    event_id: str = Field(
        default_factory=lambda: f"audit-{uuid4().hex[:12]}",
        description="Globally unique audit event identifier",
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="UTC ISO-8601 timestamp of event",
    )
    user_id: str = Field(
        default="SYSTEM_PIPELINE",
        description="ID of principal performing the action",
    )
    tenant_id: str = Field(
        default="default_tenant",
        description="Target healthcare organization tenant ID",
    )
    role: str = Field(default="CLINICIAN", description="Role of principal at action time")
    action: str = Field(
        ...,
        description="Action performed, e.g. VIEW_GRAPH, EXTRACT, REVIEW_QUARANTINE",
    )
    resource_id: str = Field(
        default="global",
        description="Identifier of target clinical resource (document, record, entity)",
    )
    status: str = Field(
        default="SUCCESS",
        description="Outcome status: SUCCESS, FAILED, DENIED",
    )
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured audit context metadata",
    )

    def __init__(self, **data: Any) -> None:
        if "audit_id" in data and "event_id" not in data:
            data["event_id"] = data.pop("audit_id")
        if "document_id" in data and "resource_id" not in data:
            data["resource_id"] = data.pop("document_id")
        if "actor" in data and "user_id" not in data:
            data["user_id"] = data.pop("actor")
        super().__init__(**data)

    # Backward compatibility properties for R4 consumers
    @property
    def audit_id(self) -> str:
        return self.event_id

    @property
    def document_id(self) -> str:
        return self.resource_id

    @property
    def actor(self) -> str:
        return self.user_id


class AuditLogger:
    """Thread-safe append-only audit logger writing structured JSONL entries."""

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
        *,
        user_id: str | None = None,
        tenant_id: str | None = None,
        role: str | None = None,
        action: str = "UNKNOWN_ACTION",
        resource_id: str | None = None,
        status: str = "SUCCESS",
        details: dict[str, Any] | None = None,
        # Backward compatibility parameters from R4
        document_id: str | None = None,
        actor: str | None = None,
    ) -> AuditLogEntry:
        """Create and append an immutable structured audit log entry."""
        effective_resource = resource_id or document_id or "global"
        effective_user = user_id or actor or "SYSTEM_PIPELINE"
        effective_tenant = tenant_id or "default_tenant"
        effective_role = role or "SYSTEM_PIPELINE"

        entry = AuditLogEntry(
            user_id=effective_user,
            tenant_id=effective_tenant,
            role=effective_role,
            action=action,
            resource_id=effective_resource,
            status=status,
            details=details or {},
        )
        line = entry.model_dump_json() + "\n"

        with self._lock:
            self._ensure_parent_dir()
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line)

        logger.debug(
            "Audit event recorded: [%s] action=%s tenant=%s user=%s resource=%s status=%s",
            entry.event_id,
            entry.action,
            entry.tenant_id,
            entry.user_id,
            entry.resource_id,
            entry.status,
        )
        return entry

    def get_logs(
        self,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
        action: str | None = None,
        resource_id: str | None = None,
        status: str | None = None,
        limit: int | None = None,
    ) -> list[AuditLogEntry]:
        """Query and filter audit log entries."""
        if not self.log_path.exists():
            return []

        results: list[AuditLogEntry] = []
        with self._lock:
            with self.log_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = AuditLogEntry.model_validate_json(line)
                        if tenant_id and entry.tenant_id != tenant_id and tenant_id != "ALL":
                            continue
                        if user_id and entry.user_id != user_id:
                            continue
                        if action and entry.action != action:
                            continue
                        if resource_id and entry.resource_id != resource_id:
                            continue
                        if status and entry.status != status:
                            continue
                        results.append(entry)
                    except Exception as exc:
                        logger.warning("Corrupt audit line skipped: %s (%s)", line, exc)

        # Reverse to get newest first
        results.reverse()
        if limit is not None and limit > 0:
            return results[:limit]
        return results

    # Backward compatibility query method for R4 consumers
    def get_records(
        self,
        *,
        document_id: str | None = None,
        action: str | None = None,
        actor: str | None = None,
        limit: int | None = None,
    ) -> list[AuditLogEntry]:
        """Backward compatible adapter for get_logs."""
        return self.get_logs(
            resource_id=document_id,
            action=action,
            user_id=actor,
            limit=limit,
        )

    def clear(self) -> None:
        """Clear audit log file (used in test fixtures)."""
        with self._lock:
            if self.log_path.exists():
                self.log_path.unlink()

