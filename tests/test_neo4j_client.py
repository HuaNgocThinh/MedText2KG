"""Unit tests for the reusable Neo4j client; no live database is required."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import SecretStr

from medtext2kg.graph.client import (
    REQUIRED_INDEXES,
    SCHEMA_METADATA_INDEX_QUERY,
    Neo4jClient,
    Neo4jConfigurationError,
)


@pytest.fixture
def driver():
    return MagicMock(name="neo4j_driver")


@pytest.fixture
def client(driver):
    with patch("medtext2kg.graph.client.GraphDatabase.driver", return_value=driver) as factory:
        client = Neo4jClient("bolt://localhost:7687", "neo4j", "test-password")
    return client, factory


def configure_transaction(driver, method_name, rows):
    session = MagicMock(name=f"{method_name}_session")
    transaction = MagicMock(name=f"{method_name}_transaction")
    records = []
    for row in rows:
        record = MagicMock()
        record.data.return_value = row
        records.append(record)
    transaction.run.return_value = records
    getattr(session, method_name).side_effect = lambda callback, *args: callback(transaction, *args)
    driver.session.return_value.__enter__.return_value = session
    return session, transaction


def test_driver_is_created_once_and_reused_for_all_operations(client, driver):
    neo4j_client, factory = client
    read_session, read_transaction = configure_transaction(
        driver, "execute_read", [{"name": "Hypertension"}]
    )
    write_transaction = MagicMock(name="execute_write_transaction")
    write_record = MagicMock()
    write_record.data.return_value = {"patient_id": "P001"}
    write_transaction.run.return_value = [write_record]
    read_session.execute_write.side_effect = lambda callback, *args: callback(
        write_transaction, *args
    )

    neo4j_client.verify_connectivity()
    read_rows = neo4j_client.execute_read(
        "MATCH (d:Disease {concept_id: $concept_id}) RETURN d.name AS name",
        {"concept_id": "D001"},
    )
    write_rows = neo4j_client.execute_write(
        "MERGE (p:Patient {patient_id: $patient_id}) RETURN p.patient_id AS patient_id",
        {"patient_id": "P001"},
    )

    assert read_rows == [{"name": "Hypertension"}]
    assert write_rows == [{"patient_id": "P001"}]
    factory.assert_called_once_with("bolt://localhost:7687", auth=("neo4j", "test-password"))
    driver.verify_connectivity.assert_called_once_with()
    assert driver.session.call_count == 2
    driver.session.assert_called_with()
    read_session.execute_read.assert_called_once()
    read_session.execute_write.assert_called_once()
    read_transaction.run.assert_called_once_with(
        "MATCH (d:Disease {concept_id: $concept_id}) RETURN d.name AS name",
        {"concept_id": "D001"},
    )
    write_transaction.run.assert_called_once_with(
        "MERGE (p:Patient {patient_id: $patient_id}) RETURN p.patient_id AS patient_id",
        {"patient_id": "P001"},
    )
    assert neo4j_client.driver is driver


def test_verify_required_schema_is_read_only_and_accepts_all_constraints(client, driver):
    neo4j_client, _ = client
    session, transaction = configure_transaction(
        driver,
        "execute_read",
        [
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
        ],
    )

    neo4j_client.verify_required_schema()

    transaction.run.assert_called_once_with(
        "SHOW CONSTRAINTS YIELD name, type, entityType, labelsOrTypes, properties "
        "RETURN name, type, entityType, labelsOrTypes, properties",
        {},
    )
    session.execute_write.assert_not_called()


def test_verify_required_schema_rejects_missing_constraint(client, driver):
    neo4j_client, _ = client
    configure_transaction(
        driver,
        "execute_read",
        [
            {
                "name": "entity_id_unique",
                "type": "UNIQUENESS",
                "entityType": "NODE",
                "labelsOrTypes": ["Entity"],
                "properties": ["id"],
            }
        ],
    )

    with pytest.raises(Neo4jConfigurationError, match="missing"):
        neo4j_client.verify_required_schema()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("type", "NODE_PROPERTY_EXISTENCE"),
        ("labelsOrTypes", ["WrongLabel"]),
        ("properties", ["wrong_property"]),
    ],
)
def test_verify_required_schema_rejects_semantic_mismatch(client, driver, field, value):
    neo4j_client, _ = client
    rows = [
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
    rows[0][field] = value
    configure_transaction(driver, "execute_read", rows)

    with pytest.raises(Neo4jConfigurationError, match="invalid"):
        neo4j_client.verify_required_schema()


def test_verify_required_schema_can_include_semantic_indexes(client, driver):
    neo4j_client, _ = client
    session = MagicMock(name="schema_session")
    transaction = MagicMock(name="schema_transaction")
    constraint_records = [
        MagicMock(
            data=lambda row=row: row,
        )
        for row in [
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
    ]
    index_records = [
        MagicMock(
            data=lambda name=name, expected=expected: {
                "name": name,
                "type": expected.index_type,
                "entityType": expected.entity_type,
                "labelsOrTypes": list(expected.labels_or_types),
                "properties": list(expected.properties),
            },
        )
        for name, expected in REQUIRED_INDEXES.items()
    ]
    transaction.run.side_effect = lambda query, _parameters: (
        constraint_records if query.startswith("SHOW CONSTRAINTS") else index_records
    )
    session.execute_read.side_effect = lambda callback, *args: callback(transaction, *args)
    driver.session.return_value.__enter__.return_value = session

    neo4j_client.verify_required_schema(include_indexes=True)

    assert transaction.run.call_args_list[0].args[0].startswith("SHOW CONSTRAINTS")
    assert transaction.run.call_args_list[1].args[0] == SCHEMA_METADATA_INDEX_QUERY


def test_execute_write_uses_managed_write_transaction(client, driver):
    neo4j_client, _ = client
    write_session, write_transaction = configure_transaction(
        driver, "execute_write", [{"patient_id": "P001"}]
    )

    rows = neo4j_client.execute_write(
        "MERGE (p:Patient {patient_id: $patient_id}) RETURN p.patient_id AS patient_id",
        {"patient_id": "P001"},
    )

    assert rows == [{"patient_id": "P001"}]
    write_session.execute_write.assert_called_once()
    write_transaction.run.assert_called_once_with(
        "MERGE (p:Patient {patient_id: $patient_id}) RETURN p.patient_id AS patient_id",
        {"patient_id": "P001"},
    )


def test_database_is_applied_to_each_session(driver):
    with patch("medtext2kg.graph.client.GraphDatabase.driver", return_value=driver):
        client = Neo4jClient(
            "bolt://localhost:7687",
            "neo4j",
            "test-password",
            database="medical",
        )
    configure_transaction(driver, "execute_read", [])

    assert client.execute_read("RETURN 1") == []
    driver.session.assert_called_once_with(database="medical")


def test_from_settings_uses_environment_backed_values(driver):
    settings = SimpleNamespace(
        neo4j_uri="neo4j://database.internal:7687",
        neo4j_username="application-user",
        neo4j_password="environment-secret",
    )

    with patch("medtext2kg.graph.client.GraphDatabase.driver", return_value=driver) as factory:
        client = Neo4jClient.from_settings(settings)

    factory.assert_called_once_with(
        "neo4j://database.internal:7687",
        auth=("application-user", "environment-secret"),
    )
    assert client.driver is driver


def test_from_settings_unwraps_secret_password(driver):
    settings = SimpleNamespace(
        neo4j_uri="neo4j://database.internal:7687",
        neo4j_username="application-user",
        neo4j_password=SecretStr("environment-secret"),
    )

    with patch("medtext2kg.graph.client.GraphDatabase.driver", return_value=driver) as factory:
        Neo4jClient.from_settings(settings)

    factory.assert_called_once_with(
        "neo4j://database.internal:7687",
        auth=("application-user", "environment-secret"),
    )


@pytest.mark.parametrize("password", [None, "", "   "])
def test_from_settings_requires_password(password, driver):
    settings = SimpleNamespace(
        neo4j_uri="bolt://localhost:7687",
        neo4j_username="neo4j",
        neo4j_password=password,
    )

    with patch("medtext2kg.graph.client.GraphDatabase.driver") as factory:
        with pytest.raises(Neo4jConfigurationError, match="NEO4J_PASSWORD"):
            Neo4jClient.from_settings(settings)

    factory.assert_not_called()


def test_close_is_idempotent_and_prevents_further_operations(client, driver):
    neo4j_client, _ = client

    neo4j_client.close()
    neo4j_client.close()

    driver.close.assert_called_once_with()
    assert neo4j_client.closed is True
    with pytest.raises(RuntimeError, match="closed"):
        neo4j_client.verify_connectivity()
    with pytest.raises(RuntimeError, match="closed"):
        neo4j_client.execute_read("RETURN 1")
    with pytest.raises(RuntimeError, match="closed"):
        neo4j_client.execute_write("RETURN 1")


def test_context_manager_closes_reused_driver(client, driver):
    neo4j_client, _ = client

    with neo4j_client as entered:
        assert entered is neo4j_client
        assert entered.driver is driver

    driver.close.assert_called_once_with()
    assert neo4j_client.closed is True
