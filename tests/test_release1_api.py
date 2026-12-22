"""End-to-end API tests with a mocked Teacher and database client."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from medtext2kg.api.main import create_app
from medtext2kg.cypher.generator import CypherGenerator
from medtext2kg.graph.repository import GraphRepository
from medtext2kg.llm.base import TeacherConnectionError, TeacherTimeoutError
from medtext2kg.llm.models import TeacherExtractionResult
from medtext2kg.llm.teacher import TeacherLLM
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.services.extraction import MedicalExtractionService
from medtext2kg.services.text2kg import Text2KGService
from medtext2kg.validation.ontology_validator import OntologyValidator

E2E_TEXT = "The patient has hypertension and takes amlodipine. The patient denies chest pain."


def expected_graph() -> GraphIR:
    return GraphIR(
        document_id="e2e-document",
        entities=[
            {
                "id": "patient_1",
                "type": "Patient",
                "properties": {"patient_id": "P001"},
            },
            {
                "id": "disease_1",
                "type": "Disease",
                "surface_form": "hypertension",
                "canonical_name": "Hypertension",
            },
            {
                "id": "drug_1",
                "type": "Drug",
                "surface_form": "amlodipine",
                "canonical_name": "Amlodipine",
            },
            {
                "id": "symptom_1",
                "type": "Symptom",
                "surface_form": "chest pain",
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


def mocked_teacher(graph: GraphIR | None = None) -> MagicMock:
    teacher = MagicMock(spec=TeacherLLM)
    teacher.provider = SimpleNamespace(provider_name="mock_teacher", model="mock-model")
    teacher.extract_with_metadata.return_value = TeacherExtractionResult(
        graph=graph or expected_graph(),
        prompt_version="test-prompt-v1",
        provider_model="mock-model",
        finish_reason="stop",
    )
    return teacher


def build_test_client(teacher: MagicMock | None = None):
    teacher = teacher or mocked_teacher()
    validator = OntologyValidator()
    extraction = MedicalExtractionService(teacher, validator=validator)
    generator = CypherGenerator(validator)
    neo4j_client = MagicMock()
    neo4j_client.execute_write.return_value = []
    repository = GraphRepository(
        neo4j_client,
        validator=validator,
        generator=generator,
    )
    text2kg = Text2KGService(
        extraction,
        generator=generator,
        repository=repository,
    )
    persist_requests: list[bool] = []

    def extraction_factory():
        return nullcontext(extraction)

    def text2kg_factory(persist: bool):
        persist_requests.append(persist)
        return nullcontext(text2kg)

    app = create_app(
        extraction_service_factory=extraction_factory,
        text2kg_service_factory=text2kg_factory,
    )
    return TestClient(app), teacher, neo4j_client, persist_requests


def relation_map(payload):
    entities = {entity["id"]: entity for entity in payload["graph"]["entities"]}
    return {
        (
            entities[relation["source"]]["type"],
            relation["relation"],
            entities[relation["target"]].get("canonical_name"),
        ): relation
        for relation in payload["graph"]["relations"]
    }


def test_health_remains_operational():
    client, _, _, _ = build_test_client()

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "medtext2kg", "demo_mode": True}


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"text": ""},
        {"text": "   \n\t"},
        {"text": 123},
        {"text": "valid text", "unexpected": True},
    ],
)
def test_extract_rejects_invalid_request_input(payload):
    client, teacher, _, _ = build_test_client()

    response = client.post("/api/v1/extract", json=payload)

    assert response.status_code == 422
    teacher.extract_with_metadata.assert_not_called()


def test_extract_returns_graph_validation_and_teacher_metadata():
    client, teacher, neo4j_client, _ = build_test_client()

    response = client.post("/api/v1/extract", json={"text": E2E_TEXT})

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {"graph", "validation", "teacher_metadata"}
    assert payload["validation"] == {"is_valid": True, "errors": []}
    assert payload["teacher_metadata"]["provider"] == "mock_teacher"
    assert payload["teacher_metadata"]["model"] == "mock-model"
    assert "cypher" not in payload
    assert relation_map(payload)[("Patient", "HAS_SYMPTOM", "Chest pain")]["negated"] is True
    teacher.extract_with_metadata.assert_called_once_with(E2E_TEXT, document_id=None)
    neo4j_client.execute_write.assert_not_called()


def test_process_persist_false_preserves_negation_and_generates_cypher_without_writes():
    client, _, neo4j_client, persist_requests = build_test_client()

    response = client.post(
        "/api/v1/process",
        json={"text": E2E_TEXT, "persist": False},
    )

    assert response.status_code == 200
    payload = response.json()
    relations = relation_map(payload)
    assert payload["validation"]["is_valid"] is True
    assert payload["persistence"] is None
    assert len(payload["cypher"]) == 7
    assert relations[("Patient", "HAS_DISEASE", "Hypertension")]["negated"] is False
    assert relations[("Patient", "TAKES", "Amlodipine")]["negated"] is False
    assert relations[("Patient", "HAS_SYMPTOM", "Chest pain")]["negated"] is True
    assert any(":HAS_DISEASE" in statement["query"] for statement in payload["cypher"])
    assert any(":TAKES" in statement["query"] for statement in payload["cypher"])
    assert any(":HAS_SYMPTOM" in statement["query"] for statement in payload["cypher"])
    assert persist_requests == [False]
    neo4j_client.execute_write.assert_not_called()


def test_process_persist_true_writes_only_generated_validated_statements():
    client, _, neo4j_client, persist_requests = build_test_client()

    response = client.post(
        "/api/v1/process",
        json={"text": E2E_TEXT, "persist": True},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["validation"]["is_valid"] is True
    assert payload["persistence"]["persisted"] is True
    assert payload["persistence"]["statements_executed"] == 7
    assert payload["cypher"] == payload["persistence"]["statements"]
    assert persist_requests == [True]
    assert neo4j_client.execute_write.call_count == 7
    for call, statement in zip(
        neo4j_client.execute_write.call_args_list,
        payload["cypher"],
        strict=True,
    ):
        assert call.args == (statement["query"], statement["parameters"])


def test_process_requires_boolean_persist_value():
    client, teacher, _, _ = build_test_client()

    response = client.post(
        "/api/v1/process",
        json={"text": E2E_TEXT, "persist": "false"},
    )

    assert response.status_code == 422
    teacher.extract_with_metadata.assert_not_called()


@pytest.mark.parametrize(
    ("provider_error", "expected_status", "expected_code"),
    [
        (
            TeacherConnectionError("connection failed with super-secret-key"),
            502,
            "PROVIDER_FAILURE",
        ),
        (TeacherTimeoutError("timeout with super-secret-key"), 504, "TIMEOUT"),
    ],
)
@pytest.mark.parametrize("endpoint", ["extract", "process"])
def test_teacher_failures_map_to_sanitized_http_errors(
    endpoint,
    provider_error,
    expected_status,
    expected_code,
):
    teacher = mocked_teacher()
    teacher.extract_with_metadata.side_effect = provider_error
    client, _, neo4j_client, _ = build_test_client(teacher)

    response = client.post(f"/api/v1/{endpoint}", json={"text": E2E_TEXT})

    assert response.status_code == expected_status
    assert response.json()["detail"]["code"] == expected_code
    assert "super-secret-key" not in response.text
    neo4j_client.execute_write.assert_not_called()
