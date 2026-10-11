"""Deterministic R2-04 test doubles with no network or embedding dependencies."""

import json
from collections.abc import Sequence
from types import SimpleNamespace

from medtext2kg.llm.base import LLMProvider
from medtext2kg.llm.models import CompletionRequest, CompletionResponse
from medtext2kg.retrieval.models import (
    OntologyContext,
    RetrievalMetadata,
    RetrievedOntologyItem,
)


def fake_ontology_context() -> OntologyContext:
    entities = [
        RetrievedOntologyItem(
            kind="entity",
            name=name,
            description=description,
            embedding_text=f"Entity: {name}. {description}",
            similarity_score=0.9 - index * 0.1,
            rank=index + 1,
            inclusion_reason="retrieved",
        )
        for index, (name, description) in enumerate(
            [
                ("Patient", "A person represented in the medical graph."),
                ("Disease", "An explicitly diagnosed medical condition."),
                ("Drug", "A medication or pharmaceutical substance."),
                ("Symptom", "A reported or observed clinical symptom."),
            ]
        )
    ]
    relations = [
        RetrievedOntologyItem(
            kind="relation",
            name=name,
            description=description,
            domain=domain,
            range=range_,
            embedding_text=(f"Relation: {name}. Domain: {domain}. Range: {range_}. {description}"),
            similarity_score=0.9 - index * 0.1,
            rank=index + 1,
            inclusion_reason="retrieved",
        )
        for index, (name, domain, range_, description) in enumerate(
            [
                ("HAS_DISEASE", "Patient", "Disease", "Patient has an explicit diagnosis."),
                ("HAS_SYMPTOM", "Patient", "Symptom", "Patient reports a symptom."),
                ("TAKES", "Patient", "Drug", "Patient explicitly takes a medication."),
                ("TREATS", "Drug", "Disease", "Drug explicitly treats a disease."),
            ]
        )
    ]
    return OntologyContext(
        entities=entities,
        relations=relations,
        retrieval_metadata=RetrievalMetadata(
            model="fake-medical-embedder",
            entity_top_k=4,
            relation_top_k=4,
        ),
    )


class RecordingRetriever:
    def __init__(self, outcome: OntologyContext | Exception | None = None) -> None:
        self.outcome = outcome or fake_ontology_context()
        self.received_texts: list[str] = []
        self.config = SimpleNamespace(embedding_model="fake-medical-embedder")

    def retrieve(self, text: str) -> OntologyContext:
        self.received_texts.append(text)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class SequencedProvider(LLMProvider):
    model = "fake-teacher-model"

    def __init__(self, outcomes: Sequence[CompletionResponse | BaseException]) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[CompletionRequest] = []
        self.closed = False

    @property
    def provider_name(self) -> str:
        return "fake_teacher"

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        self.requests.append(request)
        if not self.outcomes:
            raise AssertionError("Fake Teacher received more calls than configured")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def close(self) -> None:
        self.closed = True


def graph_json(*, relation: str = "HAS_DISEASE", document_id: str | None = None) -> str:
    source_type = "Drug" if relation == "TREATS" else "Patient"
    target_type = {
        "HAS_DISEASE": "Disease",
        "HAS_SYMPTOM": "Symptom",
        "TAKES": "Drug",
        "TREATS": "Disease",
    }.get(relation, "Disease")
    return json.dumps(
        {
            "document_id": document_id,
            "entities": [
                {"id": "source_1", "type": source_type, "properties": {}},
                {
                    "id": "target_1",
                    "type": target_type,
                    "canonical_name": "Explicit fact",
                    "properties": {},
                },
            ],
            "relations": [
                {
                    "source": "source_1",
                    "relation": relation,
                    "target": "target_1",
                    "properties": {},
                }
            ],
            "metadata": {},
        }
    )


def completion(content: str | None = None) -> CompletionResponse:
    return CompletionResponse(
        content=content or graph_json(),
        model="fake-teacher-model",
        finish_reason="stop",
        input_tokens=100,
        output_tokens=40,
        total_tokens=140,
    )
