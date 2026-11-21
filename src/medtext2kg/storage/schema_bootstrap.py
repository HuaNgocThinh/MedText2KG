"""Versioned, explicit and non-destructive Neo4j schema bootstrap."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from neo4j import Driver

from medtext2kg.graph.client import (
    REQUIRED_CONSTRAINTS,
    SCHEMA_METADATA_INDEX_QUERY,
    SCHEMA_METADATA_QUERY,
    Neo4jClient,
    required_constraint_mismatches,
    required_index_mismatches,
)

SCHEMA_VERSION = "r5-04-v1"
LEGACY_DOCUMENT_CONSTRAINT = "document_id_unique"

CONSTRAINT_STATEMENTS: tuple[str, ...] = (
    "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT document_tenant_id_unique IF NOT EXISTS "
    "FOR (d:Document) REQUIRE (d.tenant_id, d.id) IS UNIQUE",
    "CREATE CONSTRAINT quarantine_tenant_unique IF NOT EXISTS "
    "FOR (q:QuarantineEntity) REQUIRE (q.id, q.tenant_id) IS UNIQUE",
)

INDEX_STATEMENTS: tuple[str, ...] = (
    "CREATE INDEX document_content_hash IF NOT EXISTS FOR (d:Document) ON (d.content_sha256)",
    "CREATE INDEX entity_canonical_tenant IF NOT EXISTS "
    "FOR (e:Entity) ON (e.canonical_id, e.tenant_id)",
    "CREATE INDEX quarantine_tenant_status_created IF NOT EXISTS "
    "FOR (q:QuarantineEntity) ON (q.tenant_id, q.review_status, q.created_at)",
    "CREATE INDEX document_tenant_idx IF NOT EXISTS FOR (d:Document) ON (d.tenant_id)",
)


class SchemaBootstrapError(RuntimeError):
    """Schema inspection or explicit bootstrap failed closed."""


@dataclass(frozen=True)
class BootstrapPlan:
    """Read-only result describing what an explicit apply would do."""

    schema_version: str
    missing_constraints: tuple[str, ...] = ()
    missing_indexes: tuple[str, ...] = ()
    invalid_constraints: tuple[str, ...] = ()
    invalid_indexes: tuple[str, ...] = ()
    legacy_constraints: tuple[str, ...] = ()
    incompatible_constraints: tuple[str, ...] = ()
    business_node_counts: dict[str, int] = field(default_factory=dict)
    can_apply: bool = False

    @property
    def schema_ready(self) -> bool:
        """Whether the complete expected contract is currently installed."""
        return not (
            self.missing_constraints
            or self.missing_indexes
            or self.invalid_constraints
            or self.invalid_indexes
            or self.legacy_constraints
            or self.incompatible_constraints
        )

    @property
    def ready(self) -> bool:
        """Backward-compatible alias for :attr:`schema_ready`."""
        return self.schema_ready

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["schema_ready"] = self.schema_ready
        payload["schema_version_semantics"] = "expected_contract_version_not_persisted"
        return payload


class SchemaBootstrapper:
    """Inspect or explicitly apply the immutable R5-04 schema contract.

    This class never performs legacy migrations, constraint drops, or data
    backfills. Application code should only call :meth:`inspect` or
    :meth:`verify`; mutation is reserved for the explicit CLI ``--apply`` mode.
    """

    def __init__(
        self,
        client: Neo4jClient | None = None,
        *,
        driver: Driver | None = None,
        database: str | None = None,
    ) -> None:
        if client is not None and driver is not None:
            raise ValueError("Pass either client or driver, not both")
        self._client = client
        self._driver = driver or (client.driver if client is not None else None)
        self._database = database or (self._database_from_client(client) if client else None)
        self._owns_client = False

    @staticmethod
    def _database_from_client(client: Neo4jClient | None) -> str | None:
        if client is None:
            return None
        return getattr(client, "_database", None)

    @classmethod
    def from_settings(cls, *, database: str | None = None) -> "SchemaBootstrapper":
        client = Neo4jClient.from_settings(database=database)
        instance = cls(client=client)
        instance._owns_client = True
        return instance

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> "SchemaBootstrapper":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @property
    def driver(self) -> Driver:
        if self._driver is None:
            raise SchemaBootstrapError("Neo4j driver is not configured")
        return self._driver

    def inspect(self) -> BootstrapPlan:
        """Inspect schema and business-node state without changing Neo4j."""
        try:
            self._verify_connectivity()
            constraints = self._run_read(SCHEMA_METADATA_QUERY)
            indexes = self._run_read(SCHEMA_METADATA_INDEX_QUERY)
            counts = self._run_read(
                "MATCH (n) RETURN count(n) AS total, "
                "sum(CASE WHEN 'Document' IN labels(n) THEN 1 ELSE 0 END) AS documents, "
                "sum(CASE WHEN 'Entity' IN labels(n) THEN 1 ELSE 0 END) AS entities, "
                "sum(CASE WHEN 'QuarantineEntity' IN labels(n) THEN 1 ELSE 0 END) AS quarantine"
            )
        except Exception as exc:
            raise SchemaBootstrapError("Unable to inspect Neo4j schema safely") from exc

        by_constraint = {str(row.get("name")): row for row in constraints}
        invalid_constraints: list[str] = []
        incompatible_constraints: list[str] = []
        for name in REQUIRED_CONSTRAINTS:
            actual = by_constraint.get(name)
            if actual is None:
                continue
            mismatches = required_constraint_mismatches(name, actual)
            if mismatches:
                invalid_constraints.append(f"{name}: invalid {', '.join(mismatches)}")

        for row in constraints:
            if _is_legacy_document_identity_constraint(row):
                name = str(row.get("name") or "<unnamed>")
                incompatible_constraints.append(
                    f"{name}: uniqueness on Document.id conflicts with tenant-scoped identity"
                )

        legacy = (
            (LEGACY_DOCUMENT_CONSTRAINT,) if LEGACY_DOCUMENT_CONSTRAINT in by_constraint else ()
        )
        by_index = {str(row.get("name")): row for row in indexes}
        expected_index_names = tuple(self._index_name(statement) for statement in INDEX_STATEMENTS)
        invalid_indexes: list[str] = []
        for name in expected_index_names:
            actual = by_index.get(name)
            if actual is None:
                continue
            mismatches = required_index_mismatches(name, actual)
            if mismatches:
                invalid_indexes.append(f"{name}: invalid {', '.join(mismatches)}")
        count_row = counts[0] if counts else {}
        business_counts = {
            "total": int(count_row.get("total", 0) or 0),
            "documents": int(count_row.get("documents", 0) or 0),
            "entities": int(count_row.get("entities", 0) or 0),
            "quarantine": int(count_row.get("quarantine", 0) or 0),
        }
        return BootstrapPlan(
            schema_version=SCHEMA_VERSION,
            missing_constraints=tuple(
                name for name in REQUIRED_CONSTRAINTS if name not in by_constraint
            ),
            missing_indexes=tuple(name for name in expected_index_names if name not in by_index),
            invalid_constraints=tuple(invalid_constraints),
            invalid_indexes=tuple(invalid_indexes),
            legacy_constraints=legacy,
            incompatible_constraints=tuple(incompatible_constraints),
            business_node_counts=business_counts,
            can_apply=not invalid_constraints
            and not invalid_indexes
            and not legacy
            and not incompatible_constraints
            and (business_counts["total"] == 0 or not self._has_missing_required(by_constraint)),
        )

    def verify(self) -> None:
        """Verify the complete required constraint contract without writes."""
        plan = self.inspect()
        if plan.invalid_constraints:
            raise SchemaBootstrapError(
                "Invalid required constraints: " + "; ".join(plan.invalid_constraints)
            )
        if plan.invalid_indexes:
            raise SchemaBootstrapError(
                "Invalid required indexes: " + "; ".join(plan.invalid_indexes)
            )
        if plan.legacy_constraints:
            raise SchemaBootstrapError(
                "Legacy constraints require explicit migration: "
                + ", ".join(plan.legacy_constraints)
            )
        if plan.incompatible_constraints:
            raise SchemaBootstrapError(
                "Semantically incompatible constraints require explicit migration: "
                + "; ".join(plan.incompatible_constraints)
            )
        if plan.missing_constraints or plan.missing_indexes:
            missing = ", ".join((*plan.missing_constraints, *plan.missing_indexes))
            raise SchemaBootstrapError("Required Neo4j schema is incomplete: " + missing)

    def apply(self) -> BootstrapPlan:
        """Apply the schema only when preflight proves it is safe to do so."""
        plan = self.inspect()
        if plan.invalid_constraints:
            raise SchemaBootstrapError(
                "Invalid required constraints: " + "; ".join(plan.invalid_constraints)
            )
        if plan.invalid_indexes:
            raise SchemaBootstrapError(
                "Invalid required indexes: " + "; ".join(plan.invalid_indexes)
            )
        if plan.legacy_constraints:
            raise SchemaBootstrapError(
                "Legacy constraints require explicit migration: "
                + ", ".join(plan.legacy_constraints)
            )
        if plan.incompatible_constraints:
            raise SchemaBootstrapError(
                "Semantically incompatible constraints require explicit migration: "
                + "; ".join(plan.incompatible_constraints)
            )
        if plan.business_node_counts["total"] and plan.missing_constraints:
            raise SchemaBootstrapError(
                "Refusing to bootstrap a non-empty database with missing constraints; "
                "no legacy data migration is performed."
            )

        try:
            if plan.missing_constraints:
                for statement in CONSTRAINT_STATEMENTS:
                    self._run_ddl(statement)
            if plan.missing_indexes:
                for statement in INDEX_STATEMENTS:
                    self._run_ddl(statement)
            self.verify()
        except SchemaBootstrapError:
            raise
        except Exception as exc:
            raise SchemaBootstrapError("Explicit Neo4j schema apply failed closed") from exc
        return self.inspect()

    def _verify_connectivity(self) -> None:
        if self._client is not None:
            self._client.verify_connectivity()
        else:
            self.driver.verify_connectivity()

    def _run_read(self, query: str) -> list[dict[str, Any]]:
        with self.driver.session(**self._session_options()) as session:
            return [record.data() for record in session.run(query)]

    def _run_ddl(self, query: str) -> None:
        with self.driver.session(**self._session_options()) as session:
            session.run(query).consume()

    def _session_options(self) -> dict[str, str]:
        return {"database": self._database} if self._database else {}

    @staticmethod
    def _has_missing_required(constraints: dict[str, dict[str, Any]]) -> bool:
        return any(name not in constraints for name in REQUIRED_CONSTRAINTS)

    @staticmethod
    def _index_name(statement: str) -> str:
        return statement.split("CREATE INDEX ", 1)[1].split(" IF NOT EXISTS", 1)[0]


def _is_legacy_document_identity_constraint(row: dict[str, Any]) -> bool:
    """Detect a legacy Document.id uniqueness constraint independent of its name."""
    return (
        str(row.get("type", "")).upper() == "UNIQUENESS"
        and str(row.get("entityType", "")).upper() == "NODE"
        and Neo4jClient._metadata_sequence(row.get("labelsOrTypes")) == ("Document",)
        and Neo4jClient._metadata_sequence(row.get("properties")) == ("id",)
    )
