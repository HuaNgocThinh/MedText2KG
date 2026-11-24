"""Tenant-scoped, transactional clinical adjudication."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any

from neo4j.exceptions import ConstraintError

from medtext2kg.audit.audit_trail import AuditLogger
from medtext2kg.common.status import (
    AdjudicationAction,
    ErrorCode,
    ReviewStatus,
    normalize_review_status,
    pending_aliases,
)
from medtext2kg.config import load_ontology_config
from medtext2kg.storage.neo4j_sink import Neo4jSink

CONCEPT_CODE_PATTERN = re.compile(
    r"^(SNOMED|RXNORM|ICD10|ICD10CM|ICD9|LOINC|CPT|UMLS|ATC):[A-Za-z0-9][A-Za-z0-9.\-]{0,31}$",
    re.IGNORECASE,
)
RELATION_TYPE_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]{1,39}$")
CONTEXT_SPAN_LIMIT = 240
DEFAULT_TENANT = "default_tenant"
TENANT_FILTER = "coalesce(q.tenant_id, 'default_tenant') = $tenant_id"
ITEM_FILTER = (
    "(q:QuarantineEntity OR q:AdjudicationRecord "
    "OR (q:Entity AND q.review_status = 'MANUAL_APPROVED'))"
)
PROJECTION = """
OPTIONAL MATCH (d:Document)-[m:QUARANTINED_MENTIONS|MENTIONS|ADJUDICATED_MENTIONS]->(q)
WHERE coalesce(d.tenant_id, 'default_tenant') = coalesce(q.tenant_id, 'default_tenant')
  AND coalesce(m.tenant_id, q.tenant_id, 'default_tenant')
      = coalesce(q.tenant_id, 'default_tenant')
WITH q, collect(DISTINCT d.id) AS linked_documents
OPTIONAL MATCH (saved:Document)
WHERE coalesce(saved.tenant_id, 'default_tenant') = coalesce(q.tenant_id, 'default_tenant')
  AND saved.id IN coalesce(q.document_ids, [])
WITH q, linked_documents, collect(DISTINCT saved.id) AS saved_documents
WITH q, linked_documents + saved_documents AS linked_documents
OPTIONAL MATCH (q)-[r:QUARANTINED_RELATION]-(other)
WHERE coalesce(r.tenant_id, q.tenant_id, 'default_tenant')
      = coalesce(q.tenant_id, 'default_tenant')
  AND coalesce(other.tenant_id, 'default_tenant') = coalesce(q.tenant_id, 'default_tenant')
WITH q, linked_documents, count(DISTINCT r) AS relationship_count
RETURN q.id AS item_id,
       relationship_count,
       coalesce(q.mention, q.canonical_name, q.name, q.raw_mention, q.id) AS entity_mention,
       coalesce(q.label, q.entity_type, 'Entity') AS suggested_label,
       coalesce(q.canonical_id, 'UNRESOLVED') AS suggested_code,
       coalesce(q.confidence_score, q.confidence, 0.0) AS confidence_score,
       substring(toString(coalesce(q.provenance_span, q.raw_mention, '')), 0, 240) AS context_span,
       coalesce(q.quarantine_reason, 'LOW_EXTRACTION_CONFIDENCE') AS quarantine_reason,
       coalesce(q.review_status, 'PENDING_REVIEW') AS raw_status,
       q.created_at AS created_at,
       coalesce(q.tenant_id, 'default_tenant') AS tenant_id,
       q.reviewed_by AS reviewed_by, q.reviewed_at AS reviewed_at,
       q.remapped_from AS remapped_from, q.merged_into AS merged_into,
       q.rejection_reason AS rejection_reason,
       linked_documents AS document_ids
"""


class AdjudicationError(Exception):
    http_status = 400

    def __init__(self, message: str, *, code: ErrorCode | str) -> None:
        super().__init__(message)
        self.message = message
        self.code = str(code)


class InvalidActionError(AdjudicationError):
    def __init__(self, action: str) -> None:
        super().__init__("Invalid adjudication action.", code=ErrorCode.INVALID_ADJUDICATION_ACTION)


class InvalidConceptCodeError(AdjudicationError):
    def __init__(self, code_value: str) -> None:
        super().__init__(
            "A valid namespaced concept code is required.", code=ErrorCode.INVALID_CONCEPT_CODE
        )


class TenantRequiredError(AdjudicationError):
    def __init__(self) -> None:
        super().__init__(
            "An explicit tenant identifier is required.", code=ErrorCode.TENANT_REQUIRED
        )


class ItemNotFoundError(AdjudicationError):
    http_status = 404

    def __init__(self, item_id: str) -> None:
        super().__init__("Quarantine item not found.", code=ErrorCode.QUARANTINE_ITEM_NOT_FOUND)


class AlreadyAdjudicatedError(AdjudicationError):
    http_status = 409

    def __init__(self, item_id: str, current_status: str) -> None:
        super().__init__(
            "Quarantine item has already been adjudicated.", code=ErrorCode.ALREADY_ADJUDICATED
        )


class IdentityConflictError(AdjudicationError):
    http_status = 409

    def __init__(self, item_id: str) -> None:
        super().__init__(
            "An approved entity with this tenant-scoped identity already exists.",
            code=ErrorCode.QUARANTINE_IDENTITY_CONFLICT,
        )


def _is_entity_identity_constraint_error(exc: ConstraintError) -> bool:
    """Recognize Neo4j's Entity.id uniqueness violation without masking others."""
    message = f"{getattr(exc, 'message', '')} {exc}"
    return bool(
        re.search(
            r"label\s+[`\"']?Entity[`\"']?.*property\s+[`\"']?id\b",
            message,
            flags=re.IGNORECASE | re.DOTALL,
        )
    )


class OntologyUnavailableError(AdjudicationError):
    http_status = 503

    def __init__(self) -> None:
        super().__init__(
            "Ontology relation allowlist is unavailable.", code=ErrorCode.VALIDATION_FAILED
        )


def relation_allowlist() -> frozenset[str]:
    names = frozenset(r.name for r in load_ontology_config().relation_types)
    if not names or any(not RELATION_TYPE_PATTERN.fullmatch(name) for name in names):
        raise OntologyUnavailableError()
    return names


def tenant_scoped_entity_id(canonical_code: str, tenant_id: str) -> str:
    return canonical_code if tenant_id == DEFAULT_TENANT else f"{tenant_id}:{canonical_code}"


class QuarantineAdjudicator:
    def __init__(
        self,
        neo4j_sink: Neo4jSink | None = None,
        audit_logger: AuditLogger | None = None,
        *,
        allowlist: frozenset[str] | None = None,
    ) -> None:
        if neo4j_sink is None:
            from medtext2kg.api.routes_v4 import get_neo4j_sink

            neo4j_sink = get_neo4j_sink()
        self.sink = neo4j_sink
        self.audit = audit_logger or AuditLogger()
        self._allowlist = allowlist

    @property
    def allowlist(self) -> frozenset[str]:
        if self._allowlist is None:
            self._allowlist = relation_allowlist()
        return self._allowlist

    @staticmethod
    def _row_to_item(record: Any) -> dict[str, Any]:
        data = dict(record)
        data["status"] = normalize_review_status(data.pop("raw_status", None))
        data["context_span"] = str(data.get("context_span") or "")[:CONTEXT_SPAN_LIMIT]
        data["document_ids"] = sorted(set(data.get("document_ids") or []))
        data["confidence_score"] = float(data.get("confidence_score") or 0)
        return data

    def get_item(self, item_id: str, tenant_id: str) -> dict[str, Any] | None:
        query = f"MATCH (q {{id: $item_id}}) WHERE {ITEM_FILTER} AND {TENANT_FILTER} "
        with self.sink.session() as session:
            row = session.run(query + PROJECTION, item_id=item_id, tenant_id=tenant_id).single()
        return self._row_to_item(row) if row is not None else None

    def _list(
        self,
        tenant_id: str,
        statuses: list[str] | None,
        status_filter: str,
        limit: int,
        offset: int,
    ) -> dict[str, Any]:
        base = f"MATCH (q) WHERE {ITEM_FILTER} AND ({TENANT_FILTER} OR $tenant_id = 'ALL') "
        if statuses is not None:
            base += "AND coalesce(q.review_status, 'PENDING_REVIEW') IN $statuses "
        params = {"tenant_id": tenant_id, "statuses": statuses, "limit": limit, "offset": offset}
        order = "q.reviewed_at" if status_filter == "ADJUDICATED" else "q.created_at"
        with self.sink.session() as session:

            def read(tx):
                count = tx.run(base + "RETURN count(DISTINCT q) AS total", **params).single()[
                    "total"
                ]
                rows = tx.run(
                    base + PROJECTION + f" ORDER BY coalesce({order}, '') DESC, q.id ASC "
                    "SKIP $offset LIMIT $limit",
                    **params,
                ).data()
                return count, rows

            count, rows = session.execute_read(read)
        return {
            "total_count": count,
            "items": [self._row_to_item(row) for row in rows],
            "status_filter": status_filter,
            "limit": limit,
            "offset": offset,
        }

    def list_items(
        self,
        tenant_id: str,
        *,
        status: str = ReviewStatus.PENDING_REVIEW.value,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        normalized = normalize_review_status(status) if status != "ALL" else "ALL"
        if normalized != "ALL" and normalized not in {s.value for s in ReviewStatus}:
            raise AdjudicationError("Invalid review status.", code=ErrorCode.VALIDATION_FAILED)
        statuses = (
            None
            if normalized == "ALL"
            else (
                list(pending_aliases())
                if normalized == ReviewStatus.PENDING_REVIEW
                else [normalized]
            )
        )
        return self._list(tenant_id, statuses, normalized, limit, offset)

    def list_history(self, tenant_id: str, *, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        return self._list(
            tenant_id,
            [
                ReviewStatus.MANUAL_APPROVED.value,
                ReviewStatus.ADJUDICATED_REJECTED.value,
                ReviewStatus.REMAPPED.value,
            ],
            "ADJUDICATED",
            limit,
            offset,
        )

    def adjudicate(
        self,
        *,
        item_id: str,
        action: AdjudicationAction | str,
        reviewer_id: str,
        reviewer_role: str = "REVIEWER",
        tenant_id: str | None = None,
        new_concept_code: str | None = None,
        rationale: str | None = None,
    ) -> dict[str, Any]:
        if not tenant_id or not tenant_id.strip() or tenant_id.strip().upper() in {"ALL", "SYSTEM"}:
            raise TenantRequiredError()
        tenant = tenant_id.strip()
        context = {
            "user_id": reviewer_id,
            "tenant_id": tenant,
            "role": reviewer_role,
            "action": "HITL_ADJUDICATE",
            "resource_id": item_id,
        }
        text = (rationale or "").strip()
        details = {
            "rationale_sha256": hashlib.sha256(text.encode()).hexdigest() if text else "",
            "rationale_len": len(text),
        }
        try:
            try:
                clean_action = AdjudicationAction(str(action).upper())
            except ValueError as exc:
                raise InvalidActionError(str(action)) from exc
            context["action"] = f"HITL_{clean_action.value}"
            if len(text) > 2000:
                raise AdjudicationError(
                    "Rationale exceeds its length limit.", code=ErrorCode.VALIDATION_FAILED
                )
            code = (new_concept_code or "").strip().upper()
            if clean_action == AdjudicationAction.REMAP and not CONCEPT_CODE_PATTERN.fullmatch(
                code
            ):
                raise InvalidConceptCodeError(code)
            allowed = self.allowlist if clean_action != AdjudicationAction.REJECT else frozenset()
            try:
                result = self.sink.write_transaction(
                    self._apply,
                    item_id=item_id,
                    tenant_id=tenant,
                    action=clean_action,
                    reviewer_id=reviewer_id,
                    code=code,
                    now=datetime.now(timezone.utc).isoformat(),
                    allowed=allowed,
                    details=details,
                )
            except ConstraintError as exc:
                if (
                    clean_action == AdjudicationAction.APPROVE
                    and _is_entity_identity_constraint_error(exc)
                ):
                    raise IdentityConflictError(item_id) from exc
                raise
        except AdjudicationError as exc:
            self.audit.log(
                **context,
                status="DENIED" if exc.http_status in {404, 409} else "FAILURE",
                details={**details, "error_code": exc.code},
            )
            raise
        except Exception:
            self.audit.log(
                **context,
                status="FAILURE",
                details={**details, "error_code": ErrorCode.NEO4J_UNAVAILABLE.value},
            )
            raise
        event = self.audit.log(
            **context,
            status="SUCCESS",
            details={
                **details,
                "result_status": result["status"],
                "promoted_edges": result["promoted_edges"],
                "skipped_edges": len(result["skipped_edges"]),
                "merged_into": result.get("merged_into"),
                "remapped_from": result.get("remapped_from"),
            },
        )
        result["audit_event_id"] = event.event_id
        return result

    def _apply(
        self,
        tx,
        *,
        item_id: str,
        tenant_id: str,
        action: AdjudicationAction,
        reviewer_id: str,
        code: str,
        now: str,
        allowed: frozenset[str],
        details: dict[str, Any],
    ) -> dict[str, Any]:
        # A dependent property update takes the node lock before reading review_status.
        row = tx.run(
            f"MATCH (q {{id: $item_id}}) WHERE {ITEM_FILTER} AND {TENANT_FILTER} "
            "SET q._adjudication_lock = coalesce(q._adjudication_lock, 0) + 1 "
            "RETURN properties(q) AS props, q:QuarantineEntity AS pending_label, "
            "elementId(q) AS eid",
            item_id=item_id,
            tenant_id=tenant_id,
        ).single()
        if row is None:
            raise ItemNotFoundError(item_id)
        props = dict(row["props"])
        status = normalize_review_status(props.get("review_status"))
        if not row["pending_label"] or status != ReviewStatus.PENDING_REVIEW:
            raise AlreadyAdjudicatedError(item_id, status)
        if action == AdjudicationAction.APPROVE:
            identity_conflict = tx.run(
                "MATCH (target:Entity {id: $item_id, tenant_id: $tenant_id}) "
                "RETURN elementId(target) AS eid LIMIT 1",
                item_id=item_id,
                tenant_id=tenant_id,
            ).single()
            if identity_conflict is not None:
                raise IdentityConflictError(item_id)
        eid = row["eid"]
        status = {
            AdjudicationAction.APPROVE: ReviewStatus.MANUAL_APPROVED,
            AdjudicationAction.REJECT: ReviewStatus.ADJUDICATED_REJECTED,
            AdjudicationAction.REMAP: ReviewStatus.REMAPPED,
        }[action].value
        review = {
            "review_status": status,
            "reviewed_by": reviewer_id,
            "reviewed_at": now,
            "adjudicated_by": reviewer_id,
            "adjudicated_at": now,
            "clinical_rationale_sha256": details["rationale_sha256"],
            "clinical_rationale_len": details["rationale_len"],
        }
        result = {
            "success": True,
            "item_id": item_id,
            "action": action.value,
            "status": status,
            "tenant_id": tenant_id,
            "reviewed_by": reviewer_id,
            "reviewed_at": now,
            "promoted_mentions": 0,
            "promoted_edges": 0,
            "skipped_edges": [],
        }
        if action == AdjudicationAction.REJECT:
            tx.run(
                "MATCH (q) WHERE elementId(q) = $eid SET q += $review, "
                "q.rejected = true, q.rejection_reason = 'CLINICIAN_REJECTED' "
                "REMOVE q._adjudication_lock",
                eid=eid,
                review=review,
            ).consume()
            return result
        target_eid = eid
        if action == AdjudicationAction.REMAP:
            matches = tx.run(
                "MATCH (target:Entity {canonical_id: $code}) "
                "WHERE coalesce(target.tenant_id, 'default_tenant') = $tenant_id "
                "RETURN elementId(target) AS eid, target.id AS id LIMIT 2",
                code=code,
                tenant_id=tenant_id,
            ).data()
            if len(matches) > 1:
                raise AdjudicationError(
                    "Canonical entity identity is ambiguous.", code=ErrorCode.VALIDATION_FAILED
                )
            if matches:
                target_eid, target_id = matches[0]["eid"], matches[0]["id"]
            else:
                target_id = tenant_scoped_entity_id(code, tenant_id)
                target = tx.run(
                    "MERGE (target:Entity {id: $id, tenant_id: $tenant_id}) "
                    "ON CREATE SET target.canonical_id = $code, target.name = $name, "
                    "target.mention = $name, target.label = $label, target.created_at = $now "
                    "RETURN elementId(target) AS eid",
                    id=target_id,
                    tenant_id=tenant_id,
                    code=code,
                    now=now,
                    name=props.get("mention") or props.get("name") or code,
                    label=props.get("label") or "Entity",
                ).single()
                target_eid = target["eid"]
            target = tx.run(
                "MATCH (target) WHERE elementId(target) = $target "
                "SET target._adjudication_lock = coalesce(target._adjudication_lock, 0) + 1 "
                "RETURN properties(target) AS props, "
                "target:QuarantineEntity OR target:AdjudicationRecord AS pending",
                target=target_eid,
            ).single()
            target_props = target["props"]
            target_status = target_props.get("review_status")
            if target_id is None or target_props.get("canonical_id") != code:
                raise AdjudicationError(
                    "Canonical entity identity is ambiguous.", code=ErrorCode.VALIDATION_FAILED
                )
            if (
                target["pending"]
                or target_props.get("quarantined")
                or (
                    target_status is not None
                    and normalize_review_status(target_status)
                    not in {
                        ReviewStatus.AUTO_APPROVED,
                        ReviewStatus.VERIFIED_WITH_WARNING,
                        ReviewStatus.MANUAL_APPROVED,
                    }
                )
            ):
                raise AdjudicationError(
                    "Canonical target requires separate adjudication.",
                    code=ErrorCode.VALIDATION_FAILED,
                )
            tx.run(
                "MATCH (target) WHERE elementId(target) = $target REMOVE target._adjudication_lock",
                target=target_eid,
            ).consume()
            old_code = props.get("canonical_id") or "UNRESOLVED"
            result.update(merged_into=target_id, remapped_from=old_code, new_concept_code=code)
            review.update(merged_into=target_id, remapped_from=old_code)
        tx.run(
            "MATCH (q) WHERE elementId(q) = $eid "
            "OPTIONAL MATCH (d:Document)-[:QUARANTINED_MENTIONS]->(q) "
            "WHERE coalesce(d.tenant_id, 'default_tenant') = $tenant_id "
            "WITH q, collect(DISTINCT d.id) AS document_ids SET q.document_ids = document_ids",
            eid=eid,
            tenant_id=tenant_id,
        ).consume()
        mentions = tx.run(
            "MATCH (q) WHERE elementId(q) = $eid "
            "MATCH (d:Document)-[m:QUARANTINED_MENTIONS]->(q) "
            "WHERE coalesce(d.tenant_id, 'default_tenant') = $tenant_id "
            "AND coalesce(m.tenant_id, $tenant_id) = $tenant_id "
            "MATCH (target) WHERE elementId(target) = $target "
            "MERGE (d)-[nm:MENTIONS]->(target) SET nm += properties(m), "
            "nm.tenant_id = $tenant_id, nm.review_status = $status REMOVE nm.quarantined DELETE m "
            "RETURN count(nm) AS count",
            eid=eid,
            target=target_eid,
            tenant_id=tenant_id,
            status=status,
        ).single()
        result["promoted_mentions"] = mentions["count"]
        relations = tx.run(
            "MATCH (q)-[r:QUARANTINED_RELATION]-(other) WHERE elementId(q) = $eid "
            "RETURN DISTINCT elementId(r) AS rid, r.original_type AS type, "
            "r.tenant_id AS relation_tenant, other:QuarantineEntity AS pending, "
            "coalesce(other.tenant_id, 'default_tenant') AS tenant",
            eid=eid,
        ).data()
        for rel in relations:
            rel_type = str(rel["type"] or "")
            reason = None
            if rel_type not in allowed or not RELATION_TYPE_PATTERN.fullmatch(rel_type):
                reason = "NOT_IN_ONTOLOGY_ALLOWLIST"
            elif rel["tenant"] != tenant_id:
                reason = "CROSS_TENANT_ENDPOINT"
            elif rel["relation_tenant"] is not None and rel["relation_tenant"] != tenant_id:
                reason = "CROSS_TENANT_RELATION"
            elif rel["pending"]:
                reason = "ENDPOINT_STILL_QUARANTINED"
            if reason:
                result["skipped_edges"].append({"relation_type": rel_type, "reason": reason})
                if action != AdjudicationAction.REMAP or reason != "ENDPOINT_STILL_QUARANTINED":
                    continue
            new_type = "QUARANTINED_RELATION" if reason else rel_type
            tx.run(
                "MATCH (q), (target) WHERE elementId(q) = $eid AND elementId(target) = $target "
                "MATCH (s)-[r:QUARANTINED_RELATION]->(e) WHERE elementId(r) = $rid "
                "WITH r, CASE WHEN s = q THEN target ELSE s END AS src, "
                "CASE WHEN e = q THEN target ELSE e END AS dst "
                f"CREATE (src)-[nr:{new_type}]->(dst) SET nr = properties(r) "
                + ("" if reason else "SET nr += $review REMOVE nr.original_type, nr.quarantined ")
                + "DELETE r",
                eid=eid,
                target=target_eid,
                rid=rel["rid"],
                review=review,
            ).consume()
            if not reason:
                result["promoted_edges"] += 1
        if action == AdjudicationAction.APPROVE:
            tx.run(
                "MATCH (q) WHERE elementId(q) = $eid SET q:Entity, q += $review, "
                "q.extraction_confidence_level = q.confidence_level, q.confidence_level = 'HIGH' "
                "REMOVE q:QuarantineEntity, q.quarantined, q.quarantine_reason, "
                "q.rejection_reason, q._adjudication_lock",
                eid=eid,
                review=review,
            ).consume()
        else:
            tx.run(
                "MATCH (q) WHERE elementId(q) = $eid SET q:AdjudicationRecord, q += $review "
                "REMOVE q:QuarantineEntity, q:Entity, q.quarantined, q._adjudication_lock",
                eid=eid,
                review=review,
            ).consume()
            tx.run(
                "MATCH (target) WHERE elementId(target) = $target "
                "SET target.reviewed_by = $reviewer, target.reviewed_at = $now "
                "REMOVE target.quarantined, target.quarantine_reason",
                target=target_eid,
                reviewer=reviewer_id,
                now=now,
            ).consume()
        return result
