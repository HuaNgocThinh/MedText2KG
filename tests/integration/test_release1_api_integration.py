"""Optional live Neo4j E2E coverage for the Release 1 process endpoint."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from medtext2kg.api.main import create_app
from medtext2kg.cypher.generator import CypherGenerator
from medtext2kg.graph.client import Neo4jClient
from medtext2kg.graph.repository import GraphRepository
from medtext2kg.llm.models import TeacherExtractionResult
from medtext2kg.llm.teacher import TeacherLLM
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.services.extraction import MedicalExtractionService
from medtext2kg.services.text2kg import Text2KGService
from medtext2kg.validation.ontology_validator import OntologyValidator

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


def test_process_endpoint_persists_mocked_teacher_graph_to_neo4j(neo4j_client):
    suffix = uuid4().hex
    patient_id = f"api-patient-{suffix}"
    disease_id = f"api-disease-{suffix}"
    drug_id = f"api-drug-{suffix}"
    symptom_id = f"api-symptom-{suffix}"
    graph = GraphIR(
        document_id=f"api-e2e-{suffix}",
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
            {
                "id": "symptom_1",
                "type": "Symptom",
                "concept_id": symptom_id,
                "canonical_name": "Chest pain",
            },
        ],
        relations=[
            {
                "source": "patient_1",
                "relation": "HAS_DISEASE",
                "target": "disease_1",
            },
            {
                "source": "patient_1",
                "relation": "TAKES",
                "target": "drug_1",
            },
            {
                "source": "patient_1",
                "relation": "HAS_SYMPTOM",
                "target": "symptom_1",
                "negated": True,
            },
        ],
    )
    teacher = MagicMock(spec=TeacherLLM)
    teacher.provider = SimpleNamespace(provider_name="mock_teacher", model="mock-model")
    teacher.extract_with_metadata.return_value = TeacherExtractionResult(
        graph=graph,
        prompt_version="test-prompt-v1",
        provider_model="mock-model",
        finish_reason="stop",
    )
    validator = OntologyValidator()
    extraction = MedicalExtractionService(teacher, validator=validator)
    generator = CypherGenerator(validator)
    repository = GraphRepository(
        neo4j_client,
        validator=validator,
        generator=generator,
    )
    service = Text2KGService(
        extraction,
        generator=generator,
        repository=repository,
    )
    app = create_app(
        extraction_service_factory=lambda: nullcontext(extraction),
        text2kg_service_factory=lambda persist: nullcontext(service),
    )
    api_client = TestClient(app)
    cleanup_query = (
        "MATCH (node) "
        "WHERE node.patient_id = $patient_id OR node.concept_id IN $concept_ids "
        "DETACH DELETE node"
    )
    cleanup_parameters = {
        "patient_id": patient_id,
        "concept_ids": [disease_id, drug_id, symptom_id],
    }

    neo4j_client.execute_write(cleanup_query, cleanup_parameters)
    try:
        response = api_client.post(
            "/api/v1/process",
            json={
                "text": (
                    "The patient has hypertension and takes amlodipine. "
                    "The patient denies chest pain."
                ),
                "persist": True,
            },
        )
        rows = neo4j_client.execute_read(
            "MATCH (patient:Patient {patient_id: $patient_id})"
            "-[has_disease:HAS_DISEASE]->"
            "(disease:Disease {concept_id: $disease_id}) "
            "MATCH (patient)-[:TAKES]->(drug:Drug {concept_id: $drug_id}) "
            "MATCH (patient)-[has_symptom:HAS_SYMPTOM]->"
            "(symptom:Symptom {concept_id: $symptom_id}) "
            "RETURN disease.canonical_name AS disease, "
            "drug.canonical_name AS drug, symptom.canonical_name AS symptom, "
            "has_symptom.negated AS symptom_negated",
            {
                "patient_id": patient_id,
                "disease_id": disease_id,
                "drug_id": drug_id,
                "symptom_id": symptom_id,
            },
        )

        assert response.status_code == 200
        assert response.json()["persistence"]["persisted"] is True
        assert rows == [
            {
                "disease": "Hypertension",
                "drug": "Amlodipine",
                "symptom": "Chest pain",
                "symptom_negated": True,
            }
        ]
    finally:
        neo4j_client.execute_write(cleanup_query, cleanup_parameters)
