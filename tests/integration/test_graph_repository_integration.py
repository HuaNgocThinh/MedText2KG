"""Live Neo4j integration coverage for graph persistence."""

from uuid import uuid4

import pytest

from medtext2kg.graph.client import Neo4jClient
from medtext2kg.graph.repository import GraphRepository
from medtext2kg.schemas.graph import GraphIR

pytestmark = pytest.mark.integration


@pytest.fixture
def neo4j_client():
    client = None
    try:
        client = Neo4jClient.from_settings()
        client.verify_connectivity()
    except Exception as exc:
        if client is not None:
            client.close()
        pytest.skip(f"Neo4j is unavailable: {exc}")
    try:
        yield client
    finally:
        client.close()


def test_persist_and_read_graph(neo4j_client):
    suffix = uuid4().hex
    patient_id = f"integration-patient-{suffix}"
    disease_id = f"integration-disease-{suffix}"
    drug_id = f"integration-drug-{suffix}"
    cleanup_query = (
        "MATCH (node) "
        "WHERE node.patient_id = $patient_id OR node.concept_id IN $concept_ids "
        "DETACH DELETE node"
    )
    cleanup_parameters = {
        "patient_id": patient_id,
        "concept_ids": [disease_id, drug_id],
    }
    graph = GraphIR(
        document_id=f"integration-{suffix}",
        entities=[
            {
                "id": "patient_1",
                "type": "Patient",
                "properties": {"patient_id": patient_id},
            },
            {
                "id": "disease_1",
                "type": "Disease",
                "concept_id": disease_id,
                "canonical_name": "Hypertension",
            },
            {
                "id": "drug_1",
                "type": "Drug",
                "concept_id": drug_id,
                "canonical_name": "Amlodipine",
            },
        ],
        relations=[
            {"source": "patient_1", "relation": "HAS_DISEASE", "target": "disease_1"},
            {
                "source": "patient_1",
                "relation": "TAKES",
                "target": "drug_1",
                "properties": {"dose": 5, "unit": "mg", "frequency": "daily"},
            },
            {"source": "drug_1", "relation": "TREATS", "target": "disease_1"},
        ],
    )

    neo4j_client.execute_write(cleanup_query, cleanup_parameters)
    try:
        result = GraphRepository(neo4j_client).persist(graph)
        rows = neo4j_client.execute_read(
            "MATCH (patient:Patient {patient_id: $patient_id})"
            "-[has_disease:HAS_DISEASE]->"
            "(disease:Disease {concept_id: $disease_id}) "
            "MATCH (patient)-[takes:TAKES]->(drug:Drug {concept_id: $drug_id}) "
            "MATCH (drug)-[treats:TREATS]->(disease) "
            "RETURN patient.patient_id AS patient_id, "
            "disease.canonical_name AS disease, drug.canonical_name AS drug, "
            "takes.dose AS dose, takes.unit AS unit, takes.frequency AS frequency, "
            "has_disease.negated AS disease_negated, treats.negated AS treats_negated",
            {
                "patient_id": patient_id,
                "disease_id": disease_id,
                "drug_id": drug_id,
            },
        )

        assert result.persisted is True
        assert result.validation.is_valid is True
        assert result.statements_executed == 6
        assert rows == [
            {
                "patient_id": patient_id,
                "disease": "Hypertension",
                "drug": "Amlodipine",
                "dose": 5,
                "unit": "mg",
                "frequency": "daily",
                "disease_negated": False,
                "treats_negated": False,
            }
        ]
    finally:
        neo4j_client.execute_write(cleanup_query, cleanup_parameters)
