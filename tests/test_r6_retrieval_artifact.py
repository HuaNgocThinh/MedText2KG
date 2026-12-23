"""Hermetic checks for the R6-04 full-schema retrieval contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from medtext2kg.ontology.r3_schema import load_r3_ontology
from medtext2kg.retrieval.config import load_ontology_retrieval_config
from medtext2kg.retrieval.document_builder import build_ontology_documents

pytestmark = pytest.mark.hermetic

CONFIG = Path("configs/retrieval/r6_04_full_schema_v1.yaml")
ARTIFACT_ROOT = Path(
    "../MedText2KG-r6-artifacts/r6-04-full-schema-retrieval-v1/"
    "r6_full_schema_retrieval_v1"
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


def test_previous_corpus_is_still_distinct_from_built_vector_index():
    previous_metadata_path = ARTIFACT_ROOT / "1.0.0" / "artifact_metadata.json"
    current_metadata_path = ARTIFACT_ROOT / "1.1.0" / "artifact_metadata.json"
    if not previous_metadata_path.is_file() or not current_metadata_path.is_file():
        pytest.skip("external R6-04 artifact root is not present")

    corpus = json.loads(previous_metadata_path.read_text(encoding="utf-8"))
    index = json.loads(current_metadata_path.read_text(encoding="utf-8"))
    assert corpus["document_counts"] == {"entities": 5, "relations": 6, "total": 11}
    assert corpus["index_ready"] is False
    assert corpus["index_files"] == []
    assert corpus["construction_status"] == "BLOCKED_MODEL_LOAD_FORBIDDEN"
    assert index["document_counts"] == {"entities": 5, "relations": 6, "total": 11}
    assert index["index_ready"] is True
    assert index["construction_status"] == "READY"
    assert index["embedding_scope"]["total_documents_embedded_per_build"] == 11
    assert index["embedding_scope"]["clinical_text_embedded"] is False
    assert index["reproducibility"]["status"] == "PASSED"
    assert index["reproducibility"]["index_member_sha256_first_build"] == index[
        "reproducibility"
    ]["index_member_sha256_rebuild"]
    assert len(index["index_files"]) == 5
    assert index["retrieval_config"]["embedding_model"] == (
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    assert index["retrieval_config"]["embedding_revision"] == (
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    )
    artifact_dir = ARTIFACT_ROOT / "1.1.0"
    manifest = json.loads((artifact_dir / "integrity_manifest.json").read_text(encoding="utf-8"))
    manifest_paths = set()
    for entry in manifest["files"]:
        path = artifact_dir / entry["path"]
        payload = path.read_bytes()
        assert len(payload) == entry["size"]
        assert hashlib.sha256(payload).hexdigest() == entry["sha256"]
        manifest_paths.add(entry["path"])
    assert set(index["index_files"]) <= manifest_paths
