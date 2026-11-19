"""Vector index build, search, persistence, and optional FAISS tests."""

import pytest

from medtext2kg.ontology.loader import load_ontology
from medtext2kg.retrieval.config import load_ontology_retrieval_config
from medtext2kg.retrieval.document_builder import build_ontology_documents
from medtext2kg.retrieval.index import FaissBackend, OntologyVectorIndex
from tests.retrieval_fakes import FakeEmbeddingProvider, FakeVectorBackend


def test_fake_embeddings_build_and_search_independent_entity_index():
    documents = build_ontology_documents(load_ontology(), load_ontology_retrieval_config()).entities
    embedder = FakeEmbeddingProvider()
    index = OntologyVectorIndex.build(
        documents,
        embedder.encode([document.embedding_text for document in documents]),
        backend=FakeVectorBackend(),
    )

    query = embedder.encode(["The patient takes amlodipine."])[0]
    results = index.search(query, top_k=2)

    assert len(results) == 2
    assert [result.name for result in results] == ["Patient", "Drug"]
    assert all(result.inclusion_reason == "retrieved" for result in results)
    assert [result.rank for result in results] == [1, 2]


def test_index_save_load_preserves_documents_and_search_results(tmp_path):
    documents = build_ontology_documents(
        load_ontology(), load_ontology_retrieval_config()
    ).relations
    embedder = FakeEmbeddingProvider()
    backend = FakeVectorBackend()
    index = OntologyVectorIndex.build(
        documents,
        embedder.encode([document.embedding_text for document in documents]),
        backend=backend,
    )
    index_path = tmp_path / "relations.faiss"
    documents_path = tmp_path / "relations.json"

    index.save(index_path, documents_path)
    reloaded = OntologyVectorIndex.load(
        index_path,
        documents_path,
        backend=backend,
    )
    query = embedder.encode(["Amlodipine treats hypertension."])[0]

    assert reloaded.documents == index.documents
    assert reloaded.dimension == index.dimension == 8
    assert reloaded.search(query, top_k=1) == index.search(query, top_k=1)
    assert reloaded.search(query, top_k=1)[0].name == "TREATS"


@pytest.mark.retrieval
def test_real_faiss_backend_build_search_save_and_reload_when_installed(tmp_path):
    faiss = pytest.importorskip("faiss")
    assert hasattr(faiss, "IndexFlatIP"), "Installed FAISS backend is incomplete"
    pytest.importorskip("numpy")
    documents = build_ontology_documents(
        load_ontology(), load_ontology_retrieval_config()
    ).entities[:2]
    backend = FaissBackend()
    index = OntologyVectorIndex.build(
        documents,
        [[1.0, 0.0], [0.0, 1.0]],
        backend=backend,
    )
    index_path = tmp_path / "entities.faiss"
    documents_path = tmp_path / "entities.json"

    assert index.search([1.0, 0.0], top_k=1)[0].name == "Patient"
    index.save(index_path, documents_path)
    loaded = OntologyVectorIndex.load(index_path, documents_path, backend=backend)

    assert loaded.search([0.0, 1.0], top_k=1)[0].name == "Disease"
    assert loaded.documents == index.documents
