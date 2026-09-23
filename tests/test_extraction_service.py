"""Tests for the complete Teacher-to-validated-GraphIR extraction path."""

import json

import pytest

from medtext2kg.llm.base import (
    LLMProvider,
    TeacherMalformedJSONError,
    TeacherProviderHTTPError,
    TeacherTimeoutError,
)
from medtext2kg.llm.models import CompletionRequest, CompletionResponse
from medtext2kg.llm.teacher import TeacherLLM
from medtext2kg.services.extraction import (
    ExtractionFailureCode,
    ExtractionResult,
    ExtractionServiceError,
    MedicalExtractionService,
)


class StubProvider(LLMProvider):
    model = "configured-teacher"

    def __init__(self, outcome: CompletionResponse | Exception) -> None:
        self.outcome = outcome
        self.requests: list[CompletionRequest] = []
        self.closed = False

    @property
    def provider_name(self) -> str:
        return "stub_provider"

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        self.requests.append(request)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome

    def close(self) -> None:
        self.closed = True


def graph_json(entities, relations, *, document_id=None):
    return json.dumps(
        {
            "document_id": document_id,
            "entities": entities,
            "relations": relations,
            "metadata": {},
        }
    )


def patient():
    return {"id": "patient_1", "type": "Patient", "properties": {"patient_id": "P001"}}


def entity(entity_id, entity_type, canonical_name):
    return {
        "id": entity_id,
        "type": entity_type,
        "surface_form": canonical_name.lower(),
        "canonical_name": canonical_name,
        "properties": {},
    }


def relation(source, relation_type, target, **values):
    return {
        "source": source,
        "relation": relation_type,
        "target": target,
        "properties": {},
        **values,
    }


def build_service(content, *, clock=None):
    provider = StubProvider(
        CompletionResponse(content=content, model="returned-teacher", finish_reason="stop")
    )
    teacher = TeacherLLM(provider)
    kwargs = {"clock": clock} if clock is not None else {}
    return MedicalExtractionService(teacher, **kwargs), provider


def test_hypertension_extraction_returns_validated_graph_and_metadata():
    content = graph_json(
        [patient(), entity("disease_1", "Disease", "Hypertension")],
        [relation("patient_1", "HAS_DISEASE", "disease_1")],
    )
    times = iter([10.0, 10.025])
    service, provider = build_service(content, clock=lambda: next(times))

    result = service.extract("Patient P001 has hypertension.", document_id="doc-1")

    assert isinstance(result, ExtractionResult)
    assert result.validation.is_valid is True
    assert result.graph.document_id == "doc-1"
    assert result.graph.entities[1].canonical_name == "Hypertension"
    assert result.graph.relations[0].relation == "HAS_DISEASE"
    assert result.teacher_metadata.provider == "stub_provider"
    assert result.teacher_metadata.model == "returned-teacher"
    assert result.teacher_metadata.latency_ms == pytest.approx(25)
    assert set(result.teacher_metadata.model_dump()) == {
        "provider",
        "model",
        "latency_ms",
        "prompt_version",
        "finish_reason",
    }
    assert len(provider.requests) == 1


def test_amlodipine_extraction_is_valid():
    content = graph_json(
        [patient(), entity("drug_1", "Drug", "Amlodipine")],
        [relation("patient_1", "TAKES", "drug_1")],
    )
    service, _ = build_service(content)

    result = service.extract("Patient P001 takes amlodipine.")

    assert result.validation.is_valid is True
    assert result.graph.entities[1].canonical_name == "Amlodipine"
    assert result.graph.relations[0].relation == "TAKES"


def test_negated_chest_pain_is_preserved_and_valid():
    content = graph_json(
        [patient(), entity("symptom_1", "Symptom", "Chest pain")],
        [relation("patient_1", "HAS_SYMPTOM", "symptom_1", negated=True)],
    )
    service, _ = build_service(content)

    result = service.extract("The patient denies chest pain.")

    assert result.validation.is_valid is True
    assert result.graph.relations[0].negated is True


def test_metformin_does_not_imply_diabetes():
    content = graph_json(
        [patient(), entity("drug_1", "Drug", "Metformin")],
        [relation("patient_1", "TAKES", "drug_1")],
    )
    service, _ = build_service(content)

    result = service.extract("The patient takes metformin.")

    assert result.validation.is_valid is True
    assert {item.type for item in result.graph.entities} == {"Patient", "Drug"}
    assert {item.relation for item in result.graph.relations} == {"TAKES"}
    assert "Diabetes" not in result.graph.model_dump_json()


def test_malformed_json_produces_structured_error_with_preserved_cause():
    service, _ = build_service("not valid JSON")

    with pytest.raises(ExtractionServiceError) as exc_info:
        service.extract("Medical text")

    assert exc_info.value.code is ExtractionFailureCode.MALFORMED_JSON
    assert exc_info.value.failure.graph is None
    assert exc_info.value.failure.validation is None
    assert isinstance(exc_info.value.__cause__, TeacherMalformedJSONError)


def test_pydantic_invalid_graph_ir_is_rejected():
    content = json.dumps(
        {
            "entities": [{"id": "patient_1", "type": "Patient", "confidence": 1.5}],
            "relations": [],
            "metadata": {},
        }
    )
    service, _ = build_service(content)

    with pytest.raises(ExtractionServiceError) as exc_info:
        service.extract("Medical text")

    assert exc_info.value.code is ExtractionFailureCode.INVALID_GRAPH_IR
    assert exc_info.value.failure.graph is None


def test_ontology_invalid_graph_is_rejected_with_validation_context():
    content = graph_json(
        [patient(), entity("procedure_1", "Procedure", "Appendectomy")],
        [relation("patient_1", "HAS_PROCEDURE", "procedure_1")],
    )
    service, _ = build_service(content)

    with pytest.raises(ExtractionServiceError) as exc_info:
        service.extract("The patient had an appendectomy.")

    failure = exc_info.value.failure
    assert failure.code is ExtractionFailureCode.ONTOLOGY_VIOLATION
    assert failure.graph is not None
    assert failure.validation is not None
    assert failure.validation.is_valid is False
    assert {error.code for error in failure.validation.errors} == {
        "ENTITY_TYPE_NOT_ALLOWED",
        "RELATION_TYPE_NOT_ALLOWED",
    }
    assert failure.details == {"validation_error_count": 2}


def test_raw_cypher_from_teacher_is_rejected():
    service, _ = build_service(json.dumps({"cypher": "MATCH (n) RETURN n"}))

    with pytest.raises(ExtractionServiceError) as exc_info:
        service.extract("Medical text")

    assert exc_info.value.code is ExtractionFailureCode.CYPHER_OUTPUT_NOT_ALLOWED


def test_provider_http_failure_is_structured_without_response_body():
    provider = StubProvider(TeacherProviderHTTPError(429, request_id="request-1"))
    service = MedicalExtractionService(TeacherLLM(provider))

    with pytest.raises(ExtractionServiceError) as exc_info:
        service.extract("Medical text")

    failure = exc_info.value.failure
    assert failure.code is ExtractionFailureCode.PROVIDER_FAILURE
    assert failure.details == {"status_code": 429, "request_id": "request-1"}


def test_timeout_is_distinct_from_other_provider_failures():
    provider = StubProvider(TeacherTimeoutError("provider timeout"))
    service = MedicalExtractionService(TeacherLLM(provider))

    with pytest.raises(ExtractionServiceError) as exc_info:
        service.extract("Medical text")

    assert exc_info.value.code is ExtractionFailureCode.TIMEOUT
    assert isinstance(exc_info.value.__cause__, TeacherTimeoutError)


def test_unexpected_exceptions_are_not_silently_swallowed():
    provider = StubProvider(RuntimeError("unexpected implementation failure"))
    service = MedicalExtractionService(TeacherLLM(provider))

    with pytest.raises(RuntimeError, match="unexpected implementation failure"):
        service.extract("Medical text")


def test_service_context_manager_closes_teacher_provider():
    service, provider = build_service(graph_json([], []))

    with service as entered:
        assert entered is service

    assert provider.closed is True
