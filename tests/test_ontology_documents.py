"""Tests for retrieval configuration and deterministic ontology documents."""

import pytest
from pydantic import ValidationError

from medtext2kg.ontology.loader import load_ontology
from medtext2kg.retrieval.config import load_ontology_retrieval_config
from medtext2kg.retrieval.document_builder import build_ontology_documents
from medtext2kg.retrieval.models import OntologyRetrievalConfig


def test_retrieval_config_parses_expected_defaults():
    config = load_ontology_retrieval_config()

    assert config.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert config.entity_top_k == 3
    assert config.relation_top_k == 3
    assert config.include_relation_endpoints is True
    assert config.fallback.include_core_entities == ["Patient"]


def test_builds_exactly_four_entity_and_four_relation_documents():
    documents = build_ontology_documents(
        load_ontology(),
        load_ontology_retrieval_config(),
    )

    assert len(documents.entities) == 4
    assert len(documents.relations) == 4
    assert [document.name for document in documents.entities] == [
        "Patient",
        "Disease",
        "Drug",
        "Symptom",
    ]
    assert [document.name for document in documents.relations] == [
        "HAS_DISEASE",
        "HAS_SYMPTOM",
        "TAKES",
        "TREATS",
    ]


def test_entity_document_has_fixed_description_and_embedding_text():
    documents = build_ontology_documents(
        load_ontology(),
        load_ontology_retrieval_config(),
    )
    drug = next(document for document in documents.entities if document.name == "Drug")

    assert drug.kind == "entity"
    assert drug.domain is None
    assert drug.range is None
    assert drug.description == "A medication or pharmaceutical substance."
    assert drug.embedding_text == "Entity: Drug. A medication or pharmaceutical substance."


def test_relation_documents_include_ontology_domain_and_range():
    documents = build_ontology_documents(
        load_ontology(),
        load_ontology_retrieval_config(),
    )
    takes = next(document for document in documents.relations if document.name == "TAKES")

    assert takes.kind == "relation"
    assert takes.domain == "Patient"
    assert takes.range == "Drug"
    assert takes.description == "Indicates that a patient explicitly takes or receives a drug."
    assert takes.embedding_text == (
        "Relation: TAKES. Domain: Patient. Range: Drug. "
        "Indicates that a patient explicitly takes or receives a drug."
    )


def test_relation_endpoint_completion_cannot_be_disabled():
    payload = load_ontology_retrieval_config().model_dump()
    payload["include_relation_endpoints"] = False

    with pytest.raises(ValidationError):
        OntologyRetrievalConfig.model_validate(payload)
