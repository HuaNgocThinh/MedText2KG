"""Tests for the manual graph insertion demo."""

from unittest.mock import MagicMock, patch

from scripts.demo_graph_insert import build_demo_graph, main


def test_demo_graph_contains_requested_medical_facts():
    graph = build_demo_graph()

    assert {entity.id: entity.canonical_name for entity in graph.entities} == {
        "patient_1": None,
        "disease_1": "Hypertension",
        "drug_1": "Amlodipine",
    }
    assert graph.entities[0].properties["patient_id"] == "P001"
    assert {
        (relation.source, relation.relation, relation.target) for relation in graph.relations
    } == {
        ("patient_1", "HAS_DISEASE", "disease_1"),
        ("patient_1", "TAKES", "drug_1"),
        ("drug_1", "TREATS", "disease_1"),
    }


def test_demo_defaults_to_dry_run_and_prints_validation_cypher_and_parameters(capsys):
    with patch("scripts.demo_graph_insert.Neo4jClient.from_settings") as client_factory:
        exit_code = main([])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert '"is_valid": true' in output
    assert "MERGE (node:Patient" in output
    assert "Parameters:" in output
    assert "Dry run complete" in output
    client_factory.assert_not_called()


def test_demo_persists_only_when_requested(capsys):
    client = MagicMock()
    client.execute_write.return_value = []
    context = MagicMock()
    context.__enter__.return_value = client
    context.__exit__.return_value = None

    with patch(
        "scripts.demo_graph_insert.Neo4jClient.from_settings", return_value=context
    ) as client_factory:
        exit_code = main(["--persist"])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert '"persisted": true' in output
    client_factory.assert_called_once_with()
    client.verify_connectivity.assert_called_once_with()
    assert client.execute_write.call_count == 6
