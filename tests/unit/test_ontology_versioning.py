"""Unit tests for Ontology Versioning and Registry."""

import pytest
from pydantic import ValidationError

from medtext2kg.ontology.versioning import (
    OntologyManifest,
    OntologyRegistry,
    compute_content_hash,
)


def test_compute_content_hash_deterministic():
    data1 = {"b": 2, "a": 1, "nested": {"y": 20, "x": 10}}
    data2 = {"a": 1, "b": 2, "nested": {"x": 10, "y": 20}}
    hash1 = compute_content_hash(data1)
    hash2 = compute_content_hash(data2)
    assert hash1 == hash2
    assert len(hash1) == 64


def test_manifest_validation():
    dummy_data = {"name": "test_schema"}
    c_hash = compute_content_hash(dummy_data)

    manifest = OntologyManifest(
        version="4.2.0",
        content_hash=c_hash,
        description="Release 4.2 multi-specialty ontology",
        supported_specialties=["Cardiology", "Respiratory"],
    )
    assert manifest.version == "4.2.0"
    assert manifest.content_hash == c_hash

    # Invalid SemVer
    with pytest.raises(ValidationError):
        OntologyManifest(version="not_a_version", content_hash=c_hash)

    # Invalid Hash
    with pytest.raises(ValidationError):
        OntologyManifest(version="4.2.0", content_hash="short_hash")


def test_registry_register_and_hash_verification():
    registry = OntologyRegistry()
    schema_data = {
        "entity_types": ["Disease", "Symptom"],
        "relation_types": ["HAS_SYMPTOM"],
    }
    c_hash = compute_content_hash(schema_data)

    manifest = OntologyManifest(
        version="4.2.0",
        content_hash=c_hash,
        description="R4.2 ontology",
    )
    registry.register_version(manifest, schema_data, set_active=True)

    assert registry.active_version == "4.2.0"
    assert registry.get_version("4.2.0") == manifest
    assert registry.get_schema("4.2.0") == schema_data
    assert registry.get_active_version() == manifest

    # Hash mismatch should fail
    bad_manifest = OntologyManifest(
        version="4.2.1",
        content_hash="a" * 64,
        description="Mismatched hash",
    )
    with pytest.raises(ValueError, match="Content hash mismatch"):
        registry.register_version(bad_manifest, schema_data)


def test_registry_export_and_import():
    registry = OntologyRegistry()
    schema_data = {"entities": ["Disease", "Drug"]}
    manifest = registry.import_schema(
        schema_data,
        version="4.2.0",
        description="Imported test",
        set_active=True,
    )
    assert manifest.version == "4.2.0"
    assert registry.active_version == "4.2.0"

    exported = registry.export_schema()
    assert exported["version"] == "4.2.0"
    assert "$schema" in exported
    assert exported["content_hash"] == manifest.content_hash
    assert exported["properties"]["schema_definitions"] == schema_data
