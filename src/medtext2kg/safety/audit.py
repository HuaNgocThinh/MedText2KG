"""Bridge module re-exporting AuditLogger for backward compatibility with R4."""

from __future__ import annotations

from medtext2kg.audit.audit_trail import (
    DEFAULT_AUDIT_LOG_PATH,
    AuditLogEntry,
    AuditLogger,
)
from medtext2kg.audit.audit_trail import (
    AuditLogEntry as AuditRecord,
)

__all__ = [
    "DEFAULT_AUDIT_LOG_PATH",
    "AuditLogEntry",
    "AuditLogger",
    "AuditRecord",
]
