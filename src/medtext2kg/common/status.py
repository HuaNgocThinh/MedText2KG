"""Canonical R5-04 contract: review statuses, job statuses, error codes."""

from __future__ import annotations

from enum import StrEnum


class ReviewStatus(StrEnum):
    """Canonical entity review lifecycle states (single source of truth)."""

    AUTO_APPROVED = "AUTO_APPROVED"
    VERIFIED_WITH_WARNING = "VERIFIED_WITH_WARNING"
    PENDING_REVIEW = "PENDING_REVIEW"
    MANUAL_APPROVED = "MANUAL_APPROVED"
    ADJUDICATED_REJECTED = "ADJUDICATED_REJECTED"
    REMAPPED = "REMAPPED"


LEGACY_STATUS_MAP: dict[str, str] = {
    "PENDING": ReviewStatus.PENDING_REVIEW.value,
    "NEEDS_REVIEW": ReviewStatus.PENDING_REVIEW.value,
    "QUARANTINED": ReviewStatus.PENDING_REVIEW.value,
    "APPROVED": ReviewStatus.MANUAL_APPROVED.value,
    "REJECTED": ReviewStatus.ADJUDICATED_REJECTED.value,
    "REMAP": ReviewStatus.REMAPPED.value,
}

_PENDING_ALIASES = frozenset(
    {
        ReviewStatus.PENDING_REVIEW.value,
        "PENDING",
        "NEEDS_REVIEW",
        "QUARANTINED",
    }
)

_APPROVED_ALIASES = frozenset({ReviewStatus.MANUAL_APPROVED.value, "APPROVED"})

_REJECTED_ALIASES = frozenset({ReviewStatus.ADJUDICATED_REJECTED.value, "REJECTED"})


def normalize_review_status(raw: object) -> str:
    """Map legacy/persisted review status values onto the canonical enum."""
    if raw is None:
        return ReviewStatus.PENDING_REVIEW.value
    value = str(raw).strip().upper()
    if not value:
        return ReviewStatus.PENDING_REVIEW.value
    if value in LEGACY_STATUS_MAP:
        return LEGACY_STATUS_MAP[value]
    try:
        return ReviewStatus(value).value
    except ValueError:
        return value


def is_pending_review(raw: object) -> bool:
    return normalize_review_status(raw) == ReviewStatus.PENDING_REVIEW.value


def is_adjudicated(raw: object) -> bool:
    return normalize_review_status(raw) in (
        ReviewStatus.MANUAL_APPROVED.value,
        ReviewStatus.ADJUDICATED_REJECTED.value,
        ReviewStatus.REMAPPED.value,
    )


def pending_aliases() -> tuple[str, ...]:
    return tuple(sorted(_PENDING_ALIASES))


def approved_aliases() -> tuple[str, ...]:
    return tuple(sorted(_APPROVED_ALIASES))


def rejected_aliases() -> tuple[str, ...]:
    return tuple(sorted(_REJECTED_ALIASES))


class JobStatus(StrEnum):
    """Batch job execution states."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    UNKNOWN = "UNKNOWN"


TERMINAL_JOB_STATUSES = frozenset(
    {
        JobStatus.COMPLETED.value,
        JobStatus.PARTIAL.value,
        JobStatus.FAILED.value,
        JobStatus.UNKNOWN.value,
    }
)


class ConfidenceTier(StrEnum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class TelemetryLogLevel(StrEnum):
    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"


class AdjudicationAction(StrEnum):
    APPROVE = "APPROVE"
    REJECT = "REJECT"
    REMAP = "REMAP"


class AuditOutcome(StrEnum):
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    DENIED = "DENIED"


class ErrorCode(StrEnum):
    """Stable machine-readable API error codes (never leak exception text)."""

    VALIDATION_FAILED = "VALIDATION_FAILED"
    UNSUPPORTED_FILE_FORMAT = "UNSUPPORTED_FILE_FORMAT"
    MALFORMED_PAYLOAD = "MALFORMED_PAYLOAD"
    PAYLOAD_TOO_LARGE = "PAYLOAD_TOO_LARGE"
    BATCH_LIMIT_EXCEEDED = "BATCH_LIMIT_EXCEEDED"
    DUPLICATE_DOCUMENT_ID = "DUPLICATE_DOCUMENT_ID"
    EMPTY_BATCH = "EMPTY_BATCH"
    DOCUMENT_PROCESSING_FAILED = "DOCUMENT_PROCESSING_FAILED"
    JOB_NOT_FOUND = "JOB_NOT_FOUND"
    QUARANTINE_ITEM_NOT_FOUND = "QUARANTINE_ITEM_NOT_FOUND"
    ALREADY_ADJUDICATED = "ALREADY_ADJUDICATED"
    QUARANTINE_IDENTITY_CONFLICT = "QUARANTINE_IDENTITY_CONFLICT"
    INVALID_ADJUDICATION_ACTION = "INVALID_ADJUDICATION_ACTION"
    INVALID_CONCEPT_CODE = "INVALID_CONCEPT_CODE"
    TENANT_REQUIRED = "TENANT_REQUIRED"
    FORBIDDEN_INSUFFICIENT_PERMISSIONS = "FORBIDDEN_INSUFFICIENT_PERMISSIONS"
    AUTHENTICATION_REQUIRED = "AUTHENTICATION_REQUIRED"
    ENGINE_NOT_CONFIGURED = "ENGINE_NOT_CONFIGURED"
    NEO4J_UNAVAILABLE = "NEO4J_UNAVAILABLE"
    REDIS_UNAVAILABLE = "REDIS_UNAVAILABLE"
    INTERNAL_ERROR = "INTERNAL_ERROR"
