"""Configuration management using pydantic-settings and PyYAML."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from medtext2kg.ontology.loader import load_ontology
from medtext2kg.ontology.models import Ontology

# Base directory for configs
CONFIGS_DIR = Path(__file__).resolve().parent.parent.parent / "configs"


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    app_env: str = Field(default="development", alias="APP_ENV")

    # Neo4j Database Settings
    neo4j_uri: str = Field(default="bolt://localhost:7687", alias="NEO4J_URI")
    neo4j_username: str = Field(
        default="neo4j",
        validation_alias=AliasChoices("NEO4J_USERNAME", "NEO4J_USER"),
    )
    neo4j_password: SecretStr | None = Field(default=None, alias="NEO4J_PASSWORD")

    # Redis Queue & State Store Settings
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    redis_host: str = Field(default="localhost", alias="REDIS_HOST")
    redis_port: int = Field(default=6379, alias="REDIS_PORT")
    redis_db: int = Field(default=0, alias="REDIS_DB")
    redis_password: SecretStr | None = Field(default=None, alias="REDIS_PASSWORD")

    # Teacher LLM Settings (Secrets from env)
    teacher_provider: str = Field(default="openai_compatible", alias="TEACHER_PROVIDER")
    teacher_base_url: str | None = Field(default=None, alias="TEACHER_BASE_URL")
    teacher_api_key: SecretStr | None = Field(default=None, alias="TEACHER_API_KEY")
    teacher_model: str | None = Field(default="gpt-4o-mini", alias="TEACHER_MODEL")
    teacher_timeout: float = Field(default=60.0, gt=0, alias="TEACHER_TIMEOUT")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        frozen=True,
    )


def load_yaml(file_path: Path | str) -> dict[str, Any]:
    """Load and parse a YAML file."""
    path = Path(file_path)
    if not path.is_absolute():
        path = CONFIGS_DIR / path
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def load_app_config() -> dict[str, Any]:
    """Load non-secret application configuration."""
    return load_yaml("app.yaml")


def load_ontology_config() -> Ontology:
    """Load ontology schema definition."""
    return load_ontology(CONFIGS_DIR / "ontology.yaml")


def load_teacher_config() -> dict[str, Any]:
    """Load teacher LLM non-secret configuration."""
    return load_yaml("teacher.yaml")


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
