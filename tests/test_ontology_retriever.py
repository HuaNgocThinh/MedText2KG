"""Structured retrieval, Top-K, endpoint completion, and non-inference tests."""

import pytest

from medtext2kg.ontology.loader import load_ontology
from medtext2kg.retrieval.config import load_ontology_retrieval_config
from medtext2kg.retrieval.models import OntologyContext, OntologyRetrievalConfig
from medtext2kg.retrieval.retriever import OntologyRetrievalError, OntologyRetriever
from tests.retrieval_fakes import FakeEmbeddingProvider, FakeVectorBackend


def retrieval_config(*, entity_top_k: int = 2, relation_top_k: int = 1):
    payload = load_ontology_retrieval_config().model_dump()
    payload.update(
        {
            "embedding_model": FakeEmbeddingProvider.model_name,
            "entity_top_k": entity_top_k,
            "relation_top_k": relation_top_k,
        }
    )
    return OntologyRetrievalConfig.model_validate(payload)


def build_retriever(*, entity_top_k: int = 2, relation_top_k: int = 1):
    return OntologyRetriever.build(
        ontology=load_ontology(),
        config=retrieval_config(
            entity_top_k=entity_top_k,
            relation_top_k=relation_top_k,
        ),
        embedder=FakeEmbeddingProvider(),
        backend=FakeVectorBackend(),
    )


@pytest.mark.parametrize(
    ("text", "expected_entities", "expected_relation"),
    [
        (
            "The patient reports cough and fever.",
            {"Patient", "Symptom"},
            "HAS_SYMPTOM",
        ),
        (
            "The patient has been diagnosed with flu.",
            {"Patient", "Disease"},
            "HAS_DISEASE",
        ),
        (
            "The patient takes amlodipine.",
            {"Patient", "Drug"},
            "TAKES",
        ),
        (
            "Amlodipine treats hypertension.",
            {"Drug", "Disease"},
            "TREATS",
        ),
    ],
)
def test_manual_retrieval_cases_return_expected_schema_candidates(
    text,
    expected_entities,
    expected_relation,
):
    context = build_retriever().retrieve(text)

    assert expected_entities <= {item.name for item in context.entities}
    assert context.relations[0].name == expected_relation
    assert isinstance(context, OntologyContext)


def test_entity_and_relation_top_k_are_independent_and_respected():
    context = build_retriever(entity_top_k=1, relation_top_k=2).retrieve(
        "The patient takes amlodipine."
    )

    assert len([item for item in context.entities if item.inclusion_reason == "retrieved"]) == 1
    assert len(context.relations) == 2
    assert context.retrieval_metadata.entity_top_k == 1
    assert context.retrieval_metadata.relation_top_k == 2


def test_relation_adds_missing_domain_and_range_and_deduplicates_entities():
    takes_context = build_retriever(entity_top_k=1).retrieve("The patient takes amlodipine.")
    treats_context = build_retriever(entity_top_k=1).retrieve("Amlodipine treats hypertension.")

    takes_entities = {item.name: item for item in takes_context.entities}
    treats_entities = {item.name: item for item in treats_context.entities}
    assert {"Patient", "Drug"} <= set(takes_entities)
    assert takes_entities["Drug"].inclusion_reason == "relation_endpoint"
    assert {"Drug", "Disease"} <= set(treats_entities)
    assert treats_entities["Drug"].inclusion_reason == "relation_endpoint"
    assert len(takes_entities) == len(takes_context.entities)
    assert len(treats_entities) == len(treats_context.entities)


def test_retrieval_is_deterministic_and_bundle_save_load_preserves_behavior(tmp_path):
    retriever = build_retriever()
    before = retriever.retrieve("The patient reports cough and fever.")

    metadata = retriever.save(tmp_path)
    loaded = OntologyRetriever.load(
        tmp_path,
        embedder=FakeEmbeddingProvider(),
        backend=FakeVectorBackend(),
    )
    after = loaded.retrieve("The patient reports cough and fever.")

    assert before == retriever.retrieve("The patient reports cough and fever.")
    assert after == before
    assert metadata.entity_document_count == 4
    assert metadata.relation_document_count == 4
    assert metadata.embedding_dimension == 8
    assert (tmp_path / "entities.faiss").exists()
    assert (tmp_path / "relations.faiss").exists()
    assert (tmp_path / "entities.json").exists()
    assert (tmp_path / "relations.json").exists()
    assert (tmp_path / "metadata.json").exists()


def test_empty_input_is_rejected_and_unrelated_text_does_not_crash():
    retriever = build_retriever()

    with pytest.raises(OntologyRetrievalError, match="must not be empty"):
        retriever.retrieve("   ")

    context = retriever.retrieve("Completely unrelated vocabulary.")
    assert isinstance(context, OntologyContext)
    assert len(context.relations) == 1
    assert context.entities


def test_retrieval_context_contains_schema_candidates_and_no_graph_facts():
    context = build_retriever().retrieve("The patient takes metformin.")
    payload = context.model_dump(mode="json")

    assert set(payload) == {"entities", "relations", "retrieval_metadata"}
    assert all("source" not in item and "target" not in item for item in payload["relations"])
    assert all("properties" not in item for item in payload["entities"])
    assert "Diabetes" not in {item["name"] for item in payload["entities"]}
