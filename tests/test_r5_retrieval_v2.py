"""R5 v2 retrieval provenance and acceptance-contract regression tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from medtext2kg.retrieval.models import OntologyRetrievalConfig
from medtext2kg.retrieval.retriever import OntologyRetrievalError, OntologyRetriever

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import run_r5_acceptance as acceptance  # noqa: E402

V2_CONTRACT = Path("configs/artifacts/r5_artifact_contract_v2.yaml")
V2_CONFIG = Path("configs/ontology_retrieval_v2.yaml")
V2_INDEX = Path("data/processed/ontology_index_v2")
PINNED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def test_v2_contract_is_explicit_and_keeps_historical_v1_contract():
    from medtext2kg.artifact_contract import load_artifact_contract

    v1 = load_artifact_contract("configs/artifacts/r5_artifact_contract_v1.yaml")
    v2 = load_artifact_contract(V2_CONTRACT)

    assert v1.contract_id == "r5_artifact_contract_v1"
    assert v2.contract_id == "r5_artifact_contract_v2"
    assert v2.contract_version == 2
    index = next(item for item in v2.artifacts if item.artifact_id == "ontology_index_bundle")
    assert index.path == "data/processed/ontology_index_v2"
    assert index.model["resolved_revision"] == PINNED_REVISION
    assert index.owner_required == ()
    assert index.access["restore_source"] == "r5_nonsealed_artifact_backup_v2"


def test_acceptance_plan_selects_v2_contract_without_changing_default(tmp_path):
    default_commands = acceptance.build_acceptance_commands(
        Path("."), cache_root=tmp_path / "default-cache", include_e2e=False
    )
    v2_commands = acceptance.build_acceptance_commands(
        Path("."),
        cache_root=tmp_path / "v2-cache",
        artifact_contract=V2_CONTRACT,
        include_e2e=False,
    )
    default_preflight = next(c for c in default_commands if c.name == "artifact_preflight")
    v2_preflight = next(c for c in v2_commands if c.name == "artifact_preflight")
    assert default_preflight.argv[default_preflight.argv.index("--contract") + 1].endswith(
        "r5_artifact_contract_v1.yaml"
    )
    assert v2_preflight.argv[v2_preflight.argv.index("--contract") + 1].endswith(
        "r5_artifact_contract_v2.yaml"
    )


def test_v2_config_requires_an_immutable_embedding_revision():
    from medtext2kg.retrieval.config import load_ontology_retrieval_config

    config = load_ontology_retrieval_config(V2_CONFIG)
    assert config.embedding_revision == PINNED_REVISION
    with pytest.raises(ValueError):
        OntologyRetrievalConfig.model_validate(
            {**config.model_dump(), "embedding_revision": "main"}
        )


class _PinnedStubEmbedder:
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    revision = PINNED_REVISION

    def encode(self, texts):
        return [[1.0] + [0.0] * 383 for _ in texts]


@pytest.mark.artifact
def test_v2_index_loads_with_matching_pinned_embedder():
    pytest.importorskip("faiss")
    from medtext2kg.retrieval.index import FaissBackend

    retriever = OntologyRetriever.load(
        V2_INDEX,
        embedder=_PinnedStubEmbedder(),
        backend=FaissBackend(),
    )
    assert retriever.config.embedding_revision == PINNED_REVISION
    assert retriever.embedding_dimension == 384
    assert len(retriever.entity_index.documents) == 4
    assert len(retriever.relation_index.documents) == 4


@pytest.mark.artifact
def test_v2_metadata_contains_reproducibility_provenance():
    metadata_path = V2_INDEX / "metadata.json"
    if not metadata_path.is_file():
        pytest.skip("v2 index is supplied through the external artifact root")
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    provenance = payload["provenance"]
    assert provenance["embedding_model"]["resolved_revision"] == PINNED_REVISION
    assert provenance["embedding_model"]["tokenizer_revision"] == PINNED_REVISION
    assert provenance["embedding_dimension"] == 384
    assert provenance["ontology_sha256"]
    assert provenance["retrieval_config_sha256"]
    assert provenance["dependencies"]["torch"] == "2.2.2"
    assert provenance["restore_source_id"] == "r5_nonsealed_artifact_backup_v2"


def test_pinned_revision_mismatch_is_rejected_before_index_use():
    from tests.retrieval_fakes import FakeVectorBackend

    config_payload = {
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "embedding_revision": PINNED_REVISION,
        "entity_top_k": 1,
        "relation_top_k": 1,
        "include_relation_endpoints": True,
        "entities": {"Patient": {"description": "person"}},
        "relations": {"TAKES": {"description": "takes"}},
    }
    config = OntologyRetrievalConfig.model_validate(config_payload)

    class WrongRevisionEmbedder(_PinnedStubEmbedder):
        revision = "0" * 40

    from medtext2kg.retrieval.index import OntologyVectorIndex
    from medtext2kg.retrieval.models import OntologyDocument

    entity = OntologyDocument(
        kind="entity",
        name="Patient",
        description="person",
        embedding_text="Entity: Patient. person",
    )
    relation = OntologyDocument(
        kind="relation",
        name="TAKES",
        description="takes",
        domain="Patient",
        range="Patient",
        embedding_text="Relation: TAKES. takes",
    )
    backend = FakeVectorBackend()
    entity_index = OntologyVectorIndex.build([entity], [[1.0] * 8], backend=backend)
    relation_index = OntologyVectorIndex.build([relation], [[1.0] * 8], backend=backend)
    with pytest.raises(OntologyRetrievalError, match="revision"):
        OntologyRetriever(
            config=config,
            embedder=WrongRevisionEmbedder(),
            entity_index=entity_index,
            relation_index=relation_index,
        )
