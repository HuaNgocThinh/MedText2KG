"""Unit tests for the Release 1 application orchestrator."""

import json
from unittest.mock import MagicMock

import httpx
import pytest

from medtext2kg.config import Settings
from medtext2kg.cypher.generator import CypherGenerator, CypherStatement
from medtext2kg.graph.repository import GraphRepository, PersistenceResult
from medtext2kg.llm.base import LLMProvider
from medtext2kg.llm.models import CompletionRequest, CompletionResponse
from medtext2kg.llm.teacher import TeacherLLM
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.services.extraction import (
    ExtractionResult,
    ExtractionServiceError,
    MedicalExtractionService,
    TeacherMetadata,
)
from medtext2kg.services.text2kg import (
    PersistenceNotConfiguredError,
    Text2KGResult,
    Text2KGService,
    create_text2kg_service,
)
from medtext2kg.validation.models import ValidationResult
from medtext2kg.validation.ontology_validator import OntologyValidator


class StaticProvider(LLMProvider):
    def __init__(self, content: str) -> None:
        self.content = content
        self.requests: list[CompletionRequest] = []
        self.closed = False

    @property
    def provider_name(self) -> str:
        return "static_provider"

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        self.requests.append(request)
        return CompletionResponse(
            content=self.content,
            model="static-model",
            finish_reason="stop",
        )

    def close(self) -> None:
        self.closed = True


def valid_graph() -> GraphIR:
    return GraphIR(
        document_id="doc-1",
        entities=[
            {
                "id": "patient_1",
                "type": "Patient",
                "properties": {"patient_id": "P001"},
            },
            {
                "id": "drug_1",
                "type": "Drug",
                "canonical_name": "Amlodipine",
                "surface_form": "amlodipine",
            },
        ],
        relations=[
            {
                "source": "patient_1",
                "relation": "TAKES",
                "target": "drug_1",
            }
        ],
    )


def graph_content(graph: GraphIR | None = None) -> str:
    return (graph or valid_graph()).model_dump_json(exclude_none=True)


def metadata() -> TeacherMetadata:
    return TeacherMetadata(
        provider="static_provider",
        model="static-model",
        latency_ms=1.5,
        prompt_version="test-prompt-v1",
        finish_reason="stop",
    )


def extraction_result(graph: GraphIR | None = None) -> ExtractionResult:
    return ExtractionResult(
        graph=graph or valid_graph(),
        validation=ValidationResult(is_valid=True),
        teacher_metadata=metadata(),
    )


def build_real_pipeline(content: str, client):
    provider = StaticProvider(content)
    validator = OntologyValidator()
    extraction = MedicalExtractionService(TeacherLLM(provider), validator=validator)
    generator = CypherGenerator(validator)
    repository = GraphRepository(client, validator=validator, generator=generator)
    service = Text2KGService(
        extraction,
        generator=generator,
        repository=repository,
    )
    return service, provider, validator, generator, repository


def test_persist_false_generates_cypher_without_database_writes():
    client = MagicMock()
    service, provider, validator, generator, repository = build_real_pipeline(
        graph_content(), client
    )

    result = service.process("Patient P001 takes amlodipine.", persist=False)

    assert isinstance(result, Text2KGResult)
    assert result.graph == valid_graph()
    assert result.validation.is_valid is True
    assert len(result.cypher) == 3
    assert result.cypher_statements == result.cypher
    assert result.persistence is None
    assert result.teacher_metadata.provider == "static_provider"
    assert provider.requests
    assert service.generator is generator
    assert service.extraction_service.validator is validator
    assert repository.validator is validator
    client.execute_write.assert_not_called()


def test_persist_true_writes_valid_graph_only_through_repository():
    client = MagicMock()
    client.execute_write.return_value = []
    service, _, _, generator, repository = build_real_pipeline(graph_content(), client)

    result = service.process("Patient P001 takes amlodipine.", persist=True)

    assert result.validation.is_valid is True
    assert result.persistence is not None
    assert result.persistence.persisted is True
    assert result.cypher == result.persistence.statements
    assert result.persistence.statements_executed == 3
    assert client.execute_write.call_count == 3
    assert repository.generator is generator
    for call, statement in zip(client.execute_write.call_args_list, result.cypher, strict=True):
        assert call.args == (statement.query, statement.parameters)


def test_persist_true_without_repository_fails_before_teacher_call():
    extraction = MagicMock()
    generator = MagicMock()
    service = Text2KGService(extraction, generator=generator)

    with pytest.raises(PersistenceNotConfiguredError, match="GraphRepository"):
        service.process("Patient takes amlodipine.", persist=True)

    extraction.extract.assert_not_called()
    generator.generate.assert_not_called()


def test_ontology_invalid_teacher_graph_never_reaches_repository():
    invalid_graph = GraphIR(
        entities=[
            {"id": "patient_1", "type": "Patient"},
            {"id": "procedure_1", "type": "Procedure"},
        ],
        relations=[
            {
                "source": "patient_1",
                "relation": "HAS_PROCEDURE",
                "target": "procedure_1",
            }
        ],
    )
    client = MagicMock()
    service, _, _, _, _ = build_real_pipeline(graph_content(invalid_graph), client)

    with pytest.raises(ExtractionServiceError):
        service.process("The patient had a procedure.", persist=True)

    client.execute_write.assert_not_called()


def test_dry_run_reuses_generator_and_never_calls_repository():
    graph = valid_graph()
    extraction = MagicMock()
    extraction.extract.return_value = extraction_result(graph)
    generator = MagicMock()
    statements = [CypherStatement(query="RETURN $value", parameters={"value": 1})]
    generator.generate.return_value = statements
    repository = MagicMock()
    service = Text2KGService(
        extraction,
        generator=generator,
        repository=repository,
    )

    result = service.process("Medical text", persist=False, document_id="doc-1")

    extraction.extract.assert_called_once_with("Medical text", document_id="doc-1")
    generator.generate.assert_called_once_with(graph)
    repository.persist.assert_not_called()
    assert result.cypher == statements
    assert result.persistence is None


def test_persistence_reuses_repository_statements_without_direct_generation():
    graph = valid_graph()
    extraction = MagicMock()
    extraction.extract.return_value = extraction_result(graph)
    generator = MagicMock()
    statements = [CypherStatement(query="RETURN $value", parameters={"value": 1})]
    persistence = PersistenceResult(
        persisted=True,
        validation=ValidationResult(is_valid=True),
        statements=statements,
        statements_executed=1,
        write_results=[[]],
    )
    repository = MagicMock()
    repository.persist.return_value = persistence
    service = Text2KGService(
        extraction,
        generator=generator,
        repository=repository,
    )

    result = service.process("Medical text", persist=True)

    repository.persist.assert_called_once_with(graph)
    generator.generate.assert_not_called()
    assert result.cypher == statements
    assert result.persistence == persistence


def test_factory_shares_validator_and_generator_across_components():
    settings = Settings(
        _env_file=None,
        TEACHER_PROVIDER="openai_compatible",
        TEACHER_BASE_URL="https://llm.example.test/v1",
        TEACHER_API_KEY="test-key",
        TEACHER_MODEL="test-model",
    )
    http_client = MagicMock(spec=httpx.Client)
    neo4j_client = MagicMock()

    service = create_text2kg_service(
        settings,
        http_client=http_client,
        neo4j_client=neo4j_client,
    )

    assert service.repository is not None
    assert service.extraction_service.validator is service.generator.validator
    assert service.repository.validator is service.extraction_service.validator
    assert service.repository.generator is service.generator
    assert service.repository.client is neo4j_client


def test_result_serializes_all_pipeline_sections():
    statement = CypherStatement(query="RETURN $value", parameters={"value": 1})
    result = Text2KGResult(
        graph=valid_graph(),
        validation=ValidationResult(is_valid=True),
        cypher=[statement],
        persistence=None,
        teacher_metadata=metadata(),
    )

    payload = json.loads(result.model_dump_json())

    assert set(payload) == {
        "graph",
        "validation",
        "cypher",
        "persistence",
        "teacher_metadata",
    }
    assert payload["cypher"][0]["parameters"] == {"value": 1}
