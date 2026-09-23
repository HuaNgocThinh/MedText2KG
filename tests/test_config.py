"""Tests for configuration loaders and settings."""

from pydantic import SecretStr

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
    assert settings.teacher_timeout > 0


def test_load_app_config():
    """Verify app.yaml content loads correctly."""
    app_cfg = load_app_config()
    assert app_cfg.get("name") == "medtext2kg"
    assert "api" in app_cfg


def test_load_ontology_config():
    """Verify ontology.yaml content loads entity and relation types."""
    ontology_cfg = load_ontology_config()
    entity_names = {item.name for item in ontology_cfg.entity_types}
    assert entity_names == {"Patient", "Disease", "Drug", "Symptom"}
    assert len(ontology_cfg.relation_types) == 4


def test_load_teacher_config():
    """Verify teacher.yaml loads extraction prompts and defaults."""
    teacher_cfg = load_teacher_config()
    assert "defaults" in teacher_cfg
    assert "extraction" in teacher_cfg
    assert teacher_cfg["extraction"]["prompt_version"] == "medtext2kg-teacher-v1"


def test_teacher_api_key_is_masked():
    settings = get_settings().model_copy(update={"teacher_api_key": SecretStr("secret-value")})
    assert "secret-value" not in repr(settings)


def test_neo4j_password_is_optional_and_masked():
    missing = get_settings().model_copy(update={"neo4j_password": None})
    configured = missing.model_copy(update={"neo4j_password": SecretStr("database-secret")})

    assert missing.neo4j_password is None
    assert "database-secret" not in repr(configured)
