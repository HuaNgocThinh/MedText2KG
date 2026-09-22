"""Tests for configuration loaders and settings."""

from medtext2kg.config import (
    get_settings,
    load_app_config,
    load_ontology_config,
    load_teacher_config,
)


def test_default_settings():
    """Verify default settings instantiation."""
    settings = get_settings()
    assert settings.app_env in {"development", "production", "test"}
    assert settings.neo4j_uri.startswith("bolt://")
    assert settings.teacher_provider == "openai_compatible"


def test_load_app_config():
    """Verify app.yaml content loads correctly."""
    app_cfg = load_app_config()
    assert app_cfg.get("name") == "medtext2kg"
    assert "api" in app_cfg


def test_load_ontology_config():
    """Verify ontology.yaml content loads entity and relation types."""
    ontology_cfg = load_ontology_config()
    assert "entity_types" in ontology_cfg
    assert "relation_types" in ontology_cfg

    entity_names = {item["name"] for item in ontology_cfg["entity_types"]}
    assert "Disease" in entity_names
    assert "Symptom" in entity_names
    assert "Medication" in entity_names


def test_load_teacher_config():
    """Verify teacher.yaml loads extraction prompts and defaults."""
    teacher_cfg = load_teacher_config()
    assert "defaults" in teacher_cfg
    assert "extraction" in teacher_cfg
