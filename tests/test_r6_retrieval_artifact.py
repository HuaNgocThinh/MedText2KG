"""Hermetic checks for the R6-04 full-schema retrieval contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from medtext2kg.ontology.r3_schema import load_r3_ontology
from medtext2kg.retrieval.config import load_ontology_retrieval_config
from medtext2kg.retrieval.document_builder import build_ontology_documents

pytestmark = pytest.mark.hermetic

CONFIG = Path("configs/retrieval/r6_04_full_schema_v1.yaml")
ARTIFACT_METADATA = Path(
    "../MedText2KG-r6-artifacts/r6-04-full-schema-retrieval-v1/"
    "r6_full_schema_retrieval_v1/1.0.0/artifact_metadata.json"
)


def test_full_schema_retrieval_documents_cover_exact_r3_vocabulary():
    documents = build_ontology_documents(load_r3_ontology(), load_ontology_retrieval_config(CONFIG))

    assert tuple(item.name for item in documents.entities) == (
        "Patient",
        "Disease",
        "Drug",
        "Symptom",
        "Test",
    )
    assert tuple(item.name for item in documents.relations) == (
        "HAS_DISEASE",
        "HAS_SYMPTOM",
        "TAKES",
        "TREATS",
        "UNDERWENT_TEST",
        "INDICATES",
    )


def test_external_artifact_discloses_blocked_index_without_fake_vectors():
    if not ARTIFACT_METADATA.is_file():
        pytest.skip("external R6-04 artifact root is not present")

    metadata = json.loads(ARTIFACT_METADATA.read_text(encoding="utf-8"))
    assert metadata["document_counts"] == {"entities": 5, "relations": 6, "total": 11}
    assert metadata["index_ready"] is False
    assert metadata["index_files"] == []
    assert metadata["construction_status"] == "BLOCKED_MODEL_LOAD_FORBIDDEN"
