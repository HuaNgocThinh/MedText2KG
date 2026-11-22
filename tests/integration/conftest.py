"""Shared fixtures for tests that require a live Neo4j instance."""

from collections.abc import Iterator

import pytest
from neo4j.exceptions import GqlError

from medtext2kg.graph.client import Neo4jClient

pytestmark = pytest.mark.integration


@pytest.fixture
def neo4j_client() -> Iterator[Neo4jClient]:
    client = None
    try:
        client = Neo4jClient.from_settings()
        client.verify_connectivity()
    except (GqlError, OSError, ValueError) as exc:
        if client is not None:
            client.close()
        pytest.skip(f"Neo4j is unavailable: {exc}")

    try:
        yield client
    finally:
        client.close()
