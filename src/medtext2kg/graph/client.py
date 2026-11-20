"""Reusable synchronous Neo4j client built on the official Python driver."""

from collections.abc import Mapping
from types import TracebackType
from typing import Any, Self

from neo4j import Driver, GraphDatabase, ManagedTransaction
from pydantic import SecretStr

from medtext2kg.config import Settings, get_settings

REQUIRED_CONSTRAINT_NAMES = frozenset(
    {
        "entity_id_unique",
        "document_tenant_id_unique",
        "quarantine_tenant_unique",
    }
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

    def verify_required_schema(self) -> None:
        """Verify required uniqueness constraints without changing the database."""
        rows = self.execute_read("SHOW CONSTRAINTS YIELD name RETURN name")
        present = {str(row.get("name")) for row in rows}
        missing = sorted(REQUIRED_CONSTRAINT_NAMES - present)
        if missing:
            raise Neo4jConfigurationError(
                "Required Neo4j schema constraints are missing: " + ", ".join(missing)
            )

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
