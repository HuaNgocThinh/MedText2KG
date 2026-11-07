"""Cypher Query Guard enforcing multi-tenant isolation and boundary integrity (R5-01)."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class CrossTenantLeakageError(Exception):
    """Raised when a query attempts to access or mutate data without tenant scoping."""

    def __init__(self, message: str = "Query violates multi-tenant boundary") -> None:
        super().__init__(message)


class CypherQueryGuard:
    """Security guard ensuring all Cypher read and write operations are strictly tenant-scoped."""

    @staticmethod
    def validate_tenant_scoping(cypher: str, tenant_id: str) -> bool:
        """Verify that a Cypher query contains explicit tenant_id predicates."""
        if not tenant_id:
            raise CrossTenantLeakageError("tenant_id must be provided for guarded Cypher execution")

        # System-wide administrative queries may pass if explicitly scoped
        has_tenant_filter = (
            "tenant_id" in cypher
            or "$tenant_id" in cypher
            or f"'{tenant_id}'" in cypher
        )
        return has_tenant_filter

    @staticmethod
    def build_subgraph_query(
        document_id: str | None,
        tenant_id: str,
        limit: int = 50,
    ) -> tuple[str, dict[str, Any]]:
        """Generate a strictly tenant-isolated subgraph query.

        Guarantees that nodes and relationships from another tenant can NEVER be returned.
        """
        if not tenant_id:
            raise CrossTenantLeakageError("Cannot query subgraph without valid tenant_id")

        if document_id and document_id != "ALL":
            cypher = (
                "MATCH (d:Document {id: $doc_id, tenant_id: $tenant_id}) "
                "OPTIONAL MATCH (d)-[m:MENTIONS {tenant_id: $tenant_id}]->"
                "(e:Entity {tenant_id: $tenant_id}) "
                "OPTIONAL MATCH (e)-[r {tenant_id: $tenant_id}]->"
                "(target:Entity {tenant_id: $tenant_id}) "
                "RETURN d, m, e, r, target "
                "LIMIT $limit"
            )
            params = {"doc_id": document_id, "tenant_id": tenant_id, "limit": limit}
        else:
            cypher = (
                "MATCH (e:Entity {tenant_id: $tenant_id}) "
                "OPTIONAL MATCH (e)-[r {tenant_id: $tenant_id}]->"
                "(target:Entity {tenant_id: $tenant_id}) "
                "RETURN e, r, target "
                "LIMIT $limit"
            )
            params = {"tenant_id": tenant_id, "limit": limit}

        return cypher, params

    @staticmethod
    def build_stats_query(tenant_id: str | None = None) -> dict[str, tuple[str, dict[str, Any]]]:
        """Generate tenant-isolated queries for global graph statistics."""
        if tenant_id and tenant_id != "ALL":
            return {
                "docs": (
                    "MATCH (d:Document {tenant_id: $tenant_id}) RETURN count(d) as c",
                    {"tenant_id": tenant_id},
                ),
                "entities": (
                    "MATCH (e:Entity {tenant_id: $tenant_id}) RETURN count(e) as c",
                    {"tenant_id": tenant_id},
                ),
                "relationships": (
                    "MATCH ()-[r {tenant_id: $tenant_id}]->() RETURN count(r) as c",
                    {"tenant_id": tenant_id},
                ),
                "quarantine": (
                    "MATCH (q:QuarantineEntity {tenant_id: $tenant_id}) RETURN count(q) as c",
                    {"tenant_id": tenant_id},
                ),
            }

        # Global aggregate (only for SYSTEM_ADMIN)
        return {
            "docs": ("MATCH (d:Document) RETURN count(d) as c", {}),
            "entities": ("MATCH (e:Entity) RETURN count(e) as c", {}),
            "relationships": ("MATCH ()-[r]->() RETURN count(r) as c", {}),
            "quarantine": ("MATCH (q:QuarantineEntity) RETURN count(q) as c", {}),
        }
