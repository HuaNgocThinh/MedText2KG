"""Unit tests for the explicit, non-destructive schema bootstrap contract."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from medtext2kg.graph.client import REQUIRED_INDEXES
from medtext2kg.storage.schema_bootstrap import (
    CONSTRAINT_STATEMENTS,
    INDEX_STATEMENTS,
    SCHEMA_VERSION,
    SchemaBootstrapError,
    SchemaBootstrapper,
)

CONSTRAINT_ROWS = [
    {
        "name": "entity_id_unique",
        "type": "UNIQUENESS",
        "entityType": "NODE",
        "labelsOrTypes": ["Entity"],
        "properties": ["id"],
    },
    {
        "name": "document_tenant_id_unique",
        "type": "UNIQUENESS",
        "entityType": "NODE",
        "labelsOrTypes": ["Document"],
        "properties": ["tenant_id", "id"],
    },
    {
        "name": "quarantine_tenant_unique",
        "type": "UNIQUENESS",
        "entityType": "NODE",
        "labelsOrTypes": ["QuarantineEntity"],
        "properties": ["id", "tenant_id"],
    },
]

INDEX_ROWS = [
    {
        "name": name,
        "type": expected.index_type,
        "entityType": expected.entity_type,
        "labelsOrTypes": list(expected.labels_or_types),
        "properties": list(expected.properties),
    }
    for name, expected in REQUIRED_INDEXES.items()
]


class _Result:
    def __init__(self, rows=None):
        self._rows = list(rows or [])

    def __iter__(self):
        return iter([MagicMock(data=lambda row=row: row) for row in self._rows])

    def consume(self):
        return None


class _Session:
    def __init__(self, state):
        self.state = state

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def run(self, query):
        self.state["queries"].append(query)
        if query.startswith("SHOW CONSTRAINTS"):
            return _Result(self.state["constraints"])
        if query.startswith("SHOW INDEXES"):
            return _Result(self.state["indexes"])
        if query.startswith("MATCH (n) RETURN count(n)"):
            return _Result([self.state["counts"]])
        if query.startswith("CREATE CONSTRAINT"):
            name = query.split("CREATE CONSTRAINT ", 1)[1].split(" IF NOT EXISTS", 1)[0]
            self.state["constraints"].append(
                next(row for row in CONSTRAINT_ROWS if row["name"] == name)
            )
        if query.startswith("CREATE INDEX"):
            name = query.split("CREATE INDEX ", 1)[1].split(" IF NOT EXISTS", 1)[0]
            expected = REQUIRED_INDEXES[name]
            self.state["indexes"].append(
                {
                    "name": name,
                    "type": expected.index_type,
                    "entityType": expected.entity_type,
                    "labelsOrTypes": list(expected.labels_or_types),
                    "properties": list(expected.properties),
                }
            )
        return _Result()


def _driver(*, constraints=None, indexes=None, total=0):
    state = {
        "constraints": list(constraints or []),
        "indexes": list(indexes or []),
        "counts": {"total": total, "documents": 0, "entities": 0, "quarantine": 0},
        "queries": [],
    }
    driver = MagicMock()
    driver._bootstrap_state = state
    driver.session.side_effect = lambda **_kwargs: _Session(state)
    return driver


def test_empty_database_plan_is_read_only_and_versioned():
    driver = _driver()
    plan = SchemaBootstrapper(driver=driver).inspect()

    assert plan.schema_version == SCHEMA_VERSION
    assert plan.can_apply
    assert not plan.schema_ready
    assert not plan.ready
    assert plan.missing_constraints == tuple(row["name"] for row in CONSTRAINT_ROWS)
    assert plan.missing_indexes == tuple(
        statement.split("CREATE INDEX ", 1)[1].split(" IF NOT EXISTS", 1)[0]
        for statement in INDEX_STATEMENTS
    )
    assert not any(query.startswith("CREATE ") for query in driver._bootstrap_state["queries"])


def test_apply_is_explicit_idempotent_and_has_no_drop_or_backfill():
    driver = _driver()
    bootstrapper = SchemaBootstrapper(driver=driver)

    first = bootstrapper.apply()
    second = bootstrapper.apply()

    assert not first.missing_constraints
    assert not first.missing_indexes
    assert not second.missing_constraints
    ddl = driver._bootstrap_state["queries"]
    assert sum(query.startswith("CREATE CONSTRAINT") for query in ddl) == len(CONSTRAINT_STATEMENTS)
    assert sum(query.startswith("CREATE INDEX") for query in ddl) == len(INDEX_STATEMENTS)
    assert not any("DROP" in query or " SET " in query for query in ddl)


def test_incompatible_constraint_fails_closed_without_writes():
    bad = dict(CONSTRAINT_ROWS[0])
    bad["labelsOrTypes"] = ["WrongLabel"]
    driver = _driver(constraints=[bad])
    bootstrapper = SchemaBootstrapper(driver=driver)

    with pytest.raises(SchemaBootstrapError, match="Invalid required constraints"):
        bootstrapper.apply()

    assert not any(query.startswith("CREATE ") for query in driver._bootstrap_state["queries"])


def test_semantic_legacy_document_constraint_fails_closed_regardless_of_name():
    legacy = {
        "name": "old_document_identity_constraint",
        "type": "UNIQUENESS",
        "entityType": "NODE",
        "labelsOrTypes": ["Document"],
        "properties": ["id"],
    }
    driver = _driver(constraints=[legacy])
    bootstrapper = SchemaBootstrapper(driver=driver)

    plan = bootstrapper.inspect()
    assert plan.incompatible_constraints == (
        "old_document_identity_constraint: uniqueness on Document.id "
        "conflicts with tenant-scoped identity",
    )
    assert not plan.can_apply
    assert not plan.schema_ready
    with pytest.raises(SchemaBootstrapError, match="Semantically incompatible"):
        bootstrapper.apply()
    assert not any(query.startswith("CREATE ") for query in driver._bootstrap_state["queries"])


def test_complete_schema_is_ready_and_reports_expected_version_semantics():
    driver = _driver(constraints=CONSTRAINT_ROWS, indexes=INDEX_ROWS)
    plan = SchemaBootstrapper(driver=driver).inspect()

    assert plan.can_apply
    assert plan.schema_ready
    assert plan.ready
    payload = plan.as_dict()
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["schema_ready"] is True
    assert payload["schema_version_semantics"] == "expected_contract_version_not_persisted"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("type", "TEXT"),
        ("entityType", "RELATIONSHIP"),
        ("labelsOrTypes", ["WrongLabel"]),
        ("properties", ["wrong_property"]),
    ],
)
def test_invalid_index_definition_is_not_schema_ready_or_replaced(field, value):
    bad_indexes = [dict(row) for row in INDEX_ROWS]
    bad_indexes[0][field] = value
    driver = _driver(constraints=CONSTRAINT_ROWS, indexes=bad_indexes)
    bootstrapper = SchemaBootstrapper(driver=driver)

    plan = bootstrapper.inspect()

    assert plan.invalid_indexes == (f"document_content_hash: invalid {field}",)
    assert not plan.schema_ready
    assert not plan.can_apply
    with pytest.raises(SchemaBootstrapError, match="Invalid required indexes"):
        bootstrapper.apply()
    assert not any(query.startswith("CREATE ") for query in driver._bootstrap_state["queries"])


def test_nonempty_database_with_missing_schema_is_not_migrated():
    driver = _driver(total=1)
    bootstrapper = SchemaBootstrapper(driver=driver)

    with pytest.raises(SchemaBootstrapError, match="non-empty database"):
        bootstrapper.apply()

    assert not any(query.startswith("CREATE ") for query in driver._bootstrap_state["queries"])
