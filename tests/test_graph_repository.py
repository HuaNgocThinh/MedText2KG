"""Unit tests for the validated Graph IR persistence path."""

from unittest.mock import MagicMock, call

import pytest

from medtext2kg.cypher.generator import CypherGenerationError, CypherStatement
from medtext2kg.graph.repository import GraphRepository, PersistenceResult
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.validation.models import ValidationError, ValidationResult


def test_invalid_graph_returns_validation_and_never_writes():
    graph = GraphIR(entities=[{"id": "x1", "type": "Unsupported"}])
    validation = ValidationResult.from_errors(
        [
            ValidationError(
                code="ENTITY_TYPE_NOT_ALLOWED",
                message="Entity x1 has an unsupported type.",
                entity_id="x1",
            )
        ]
    )
    validator = MagicMock()
    validator.validate.return_value = validation
    generator = MagicMock()
    client = MagicMock()
    repository = GraphRepository(client, validator=validator, generator=generator)

    result = repository.persist(graph)

    assert isinstance(result, PersistenceResult)
    assert result.persisted is False
    assert result.validation_result == validation
    assert result.statements == []
    assert result.statements_executed == 0
    assert result.write_results == []
    validator.validate.assert_called_once_with(graph)
    generator.generate.assert_not_called()
    client.execute_write.assert_not_called()


def test_real_validation_refuses_invalid_graph_without_database_write():
    graph = GraphIR(
        entities=[{"id": "p1", "type": "Patient", "properties": {"patient_id": "P001"}}],
        relations=[{"source": "p1", "relation": "UNSUPPORTED", "target": "missing"}],
    )
    client = MagicMock()

    result = GraphRepository(client).persist(graph)

    assert result.persisted is False
    assert result.validation.is_valid is False
    assert {error.code for error in result.validation.errors} == {
        "RELATION_TYPE_NOT_ALLOWED",
        "TARGET_ENTITY_NOT_FOUND",
    }
    client.execute_write.assert_not_called()


def test_valid_graph_flows_through_generator_and_client_in_order():
    graph = GraphIR(
        entities=[{"id": "p1", "type": "Patient", "properties": {"patient_id": "P001"}}]
    )
    validation = ValidationResult(is_valid=True)
    statements = [
        CypherStatement(query="QUERY ONE", parameters={"value": 1}),
        CypherStatement(query="QUERY TWO", parameters={"value": 2}),
    ]
    validator = MagicMock()
    validator.validate.return_value = validation
    generator = MagicMock()
    generator.generate.return_value = statements
    client = MagicMock()
    client.execute_write.side_effect = [[{"one": 1}], [{"two": 2}]]
    workflow = MagicMock()
    workflow.attach_mock(validator.validate, "validate")
    workflow.attach_mock(generator.generate, "generate")
    workflow.attach_mock(client.execute_write, "write")
    repository = GraphRepository(client, validator=validator, generator=generator)

    result = repository.persist(graph)

    assert result.persisted is True
    assert result.validation == validation
    assert result.statements == statements
    assert result.statements_executed == 2
    assert result.write_results == [[{"one": 1}], [{"two": 2}]]
    assert workflow.method_calls == [
        call.validate(graph),
        call.generate(graph),
        call.write("QUERY ONE", {"value": 1}),
        call.write("QUERY TWO", {"value": 2}),
    ]


def test_all_generation_finishes_before_any_write():
    graph = GraphIR(
        entities=[{"id": "p1", "type": "Patient", "properties": {"patient_id": "P001"}}]
    )
    validator = MagicMock()
    validator.validate.return_value = ValidationResult(is_valid=True)
    generator = MagicMock()
    generator.generate.side_effect = CypherGenerationError("identity is missing")
    client = MagicMock()
    repository = GraphRepository(client, validator=validator, generator=generator)

    with pytest.raises(CypherGenerationError, match="identity is missing"):
        repository.persist(graph)

    client.execute_write.assert_not_called()


def test_real_validator_and_generator_feed_every_statement_to_client(graph_example):
    graph = GraphIR.model_validate(graph_example)
    client = MagicMock()
    client.execute_write.return_value = []
    repository = GraphRepository(client)

    result = repository.save(graph)

    assert result.persisted is True
    assert result.validation.is_valid is True
    assert result.statements_executed == len(graph.entities) + len(graph.relations)
    assert client.execute_write.call_count == result.statements_executed
    assert client.execute_write.call_args_list == [
        call(statement.query, statement.parameters) for statement in result.statements
    ]
