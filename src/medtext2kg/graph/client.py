"""Reusable synchronous Neo4j client built on the official Python driver."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self

from neo4j import Driver, GraphDatabase, ManagedTransaction
from pydantic import SecretStr

from medtext2kg.config import Settings, get_settings


@dataclass(frozen=True)
class RequiredConstraint:
    """Read-only schema contract checked before the API reports readiness."""

    constraint_type: str
    entity_type: str
    labels_or_types: tuple[str, ...]
    properties: tuple[str, ...]


@dataclass(frozen=True)
class RequiredIndex:
    """Read-only schema contract checked for required performance indexes."""

    index_type: str
    entity_type: str
    labels_or_types: tuple[str, ...]
    properties: tuple[str, ...]


REQUIRED_CONSTRAINTS = {
    "entity_id_unique": RequiredConstraint(
        constraint_type="UNIQUENESS",
        entity_type="NODE",
        labels_or_types=("Entity",),
        properties=("id",),
    ),
    "document_tenant_id_unique": RequiredConstraint(
        constraint_type="UNIQUENESS",
        entity_type="NODE",
        labels_or_types=("Document",),
        properties=("tenant_id", "id"),
    ),
    "quarantine_tenant_unique": RequiredConstraint(
        constraint_type="UNIQUENESS",
        entity_type="NODE",
        labels_or_types=("QuarantineEntity",),
        properties=("id", "tenant_id"),
    ),
}
REQUIRED_CONSTRAINT_NAMES = frozenset(REQUIRED_CONSTRAINTS)
REQUIRED_INDEXES = {
    "document_content_hash": RequiredIndex(
        index_type="RANGE",
        entity_type="NODE",
        labels_or_types=("Document",),
        properties=("content_sha256",),
    ),
    "entity_canonical_tenant": RequiredIndex(
        index_type="RANGE",
        entity_type="NODE",
        labels_or_types=("Entity",),
        properties=("canonical_id", "tenant_id"),
    ),
    "quarantine_tenant_status_created": RequiredIndex(
        index_type="RANGE",
        entity_type="NODE",
        labels_or_types=("QuarantineEntity",),
        properties=("tenant_id", "review_status", "created_at"),
    ),
    "document_tenant_idx": RequiredIndex(
        index_type="RANGE",
        entity_type="NODE",
        labels_or_types=("Document",),
        properties=("tenant_id",),
    ),
}
REQUIRED_INDEX_NAMES = frozenset(REQUIRED_INDEXES)

SCHEMA_METADATA_QUERY = (
    "SHOW CONSTRAINTS YIELD name, type, entityType, labelsOrTypes, properties "
    "RETURN name, type, entityType, labelsOrTypes, properties"
)
SCHEMA_METADATA_INDEX_QUERY = (
    "SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, properties "
    "RETURN name, type, entityType, labelsOrTypes, properties"
)


class Neo4jConfigurationError(ValueError):
    """Neo4j credentials required for persistence are missing or invalid."""


class Neo4jClient:
    """Own one thread-safe driver and create short-lived sessions per operation."""

    def __init__(
        self,
        uri: str,
        username: str,
        password: str,
        *,
        database: str | None = None,
    ) -> None:
        self._driver = GraphDatabase.driver(uri, auth=(username, password))
        self._database = database
        self._closed = False

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        database: str | None = None,
    ) -> Self:
        """Create a client from environment-backed application settings."""
        settings = settings or get_settings()
        configured_password = settings.neo4j_password
        password = (
            configured_password.get_secret_value()
            if isinstance(configured_password, SecretStr)
            else configured_password
        )
        if not isinstance(password, str) or not password.strip():
            raise Neo4jConfigurationError("NEO4J_PASSWORD is required")
        return cls(
            uri=settings.neo4j_uri,
            username=settings.neo4j_username,
            password=password,
            database=database,
        )

    @property
    def driver(self) -> Driver:
        """Expose the reused driver for integration wiring and diagnostics."""
        return self._driver

    @property
    def closed(self) -> bool:
        return self._closed

    def verify_connectivity(self) -> None:
        """Ask the driver to connect and verify the configured server is reachable."""
        self._ensure_open()
        self._driver.verify_connectivity()

    def verify_required_schema(self, *, include_indexes: bool = False) -> None:
        """Verify required schema metadata without changing the database."""
        rows = self.execute_read(SCHEMA_METADATA_QUERY)
        validate_required_schema_rows(rows)
        if include_indexes:
            index_rows = self.execute_read(SCHEMA_METADATA_INDEX_QUERY)
            validate_required_index_rows(index_rows)

    def verify_required_schema_on_driver(self, *, include_indexes: bool = False) -> None:
        """Verify schema using this client's already-open driver."""
        self._ensure_open()
        with self._driver.session(**self._session_options()) as session:
            rows = [record.data() for record in session.run(SCHEMA_METADATA_QUERY)]
        validate_required_schema_rows(rows)
        if include_indexes:
            with self._driver.session(**self._session_options()) as session:
                index_rows = [record.data() for record in session.run(SCHEMA_METADATA_INDEX_QUERY)]
            validate_required_index_rows(index_rows)

    @staticmethod
    def _metadata_sequence(value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, str):
            return (value,)
        try:
            return tuple(str(item) for item in value)
        except TypeError:
            return (str(value),)

    def execute_read(
        self,
        query: str,
        parameters: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a managed read transaction and return materialized records."""
        self._ensure_open()
        with self._driver.session(**self._session_options()) as session:
            return session.execute_read(self._run_query, query, dict(parameters or {}))

    def execute_write(
        self,
        query: str,
        parameters: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a managed write transaction and return materialized records."""
        self._ensure_open()
        with self._driver.session(**self._session_options()) as session:
            return session.execute_write(self._run_query, query, dict(parameters or {}))

    def close(self) -> None:
        """Close the owned driver once; repeated calls are safe."""
        if self._closed:
            return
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
            raise RuntimeError("Neo4j client is closed")

    @staticmethod
    def _run_query(
        transaction: ManagedTransaction,
        query: str,
        parameters: dict[str, Any],
    ) -> list[dict[str, Any]]:
        result = transaction.run(query, parameters)
        return [record.data() for record in result]


def validate_required_schema_rows(rows: list[Mapping[str, Any]]) -> None:
    """Validate constraint metadata returned by Neo4j without performing writes."""
    by_name = {str(row.get("name")): row for row in rows if row.get("name") is not None}
    problems: list[str] = []
    for name, expected in REQUIRED_CONSTRAINTS.items():
        actual = by_name.get(name)
        if actual is None:
            problems.append(f"{name}: missing")
            continue
        mismatches = required_constraint_mismatches(name, actual)
        if mismatches:
            problems.append(f"{name}: invalid {', '.join(mismatches)}")
    if problems:
        raise Neo4jConfigurationError(
            "Required Neo4j schema constraints are invalid: " + "; ".join(problems)
        )


def required_constraint_mismatches(name: str, actual: Mapping[str, Any]) -> tuple[str, ...]:
    """Return semantic mismatches for one named required constraint."""
    expected = REQUIRED_CONSTRAINTS[name]
    mismatches: list[str] = []
    if str(actual.get("type", "")).upper() != expected.constraint_type:
        mismatches.append("type")
    if str(actual.get("entityType", "")).upper() != expected.entity_type:
        mismatches.append("entityType")
    if Neo4jClient._metadata_sequence(actual.get("labelsOrTypes")) != expected.labels_or_types:
        mismatches.append("labelsOrTypes")
    if Neo4jClient._metadata_sequence(actual.get("properties")) != expected.properties:
        mismatches.append("properties")
    return tuple(mismatches)


def validate_required_index_rows(rows: list[Mapping[str, Any]]) -> None:
    """Validate required index metadata without performing writes."""
    by_name = {str(row.get("name")): row for row in rows if row.get("name") is not None}
    problems: list[str] = []
    for name in REQUIRED_INDEXES:
        actual = by_name.get(name)
        if actual is None:
            problems.append(f"{name}: missing")
            continue
        mismatches = required_index_mismatches(name, actual)
        if mismatches:
            problems.append(f"{name}: invalid {', '.join(mismatches)}")
    if problems:
        raise Neo4jConfigurationError(
            "Required Neo4j schema indexes are invalid: " + "; ".join(problems)
        )


def required_index_mismatches(name: str, actual: Mapping[str, Any]) -> tuple[str, ...]:
    """Return semantic mismatches for one named required index."""
    expected = REQUIRED_INDEXES[name]
    mismatches: list[str] = []
    if str(actual.get("type", "")).upper() != expected.index_type:
        mismatches.append("type")
    if str(actual.get("entityType", "")).upper() != expected.entity_type:
        mismatches.append("entityType")
    if Neo4jClient._metadata_sequence(actual.get("labelsOrTypes")) != expected.labels_or_types:
        mismatches.append("labelsOrTypes")
    if Neo4jClient._metadata_sequence(actual.get("properties")) != expected.properties:
        mismatches.append("properties")
    return tuple(mismatches)
