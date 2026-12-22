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

    # Inference engine mode (R5-04 / D-06): clinical adapter by default,
    # MockStudentEngine only when DEMO_MODE=true is explicitly requested.
    demo_mode: bool = Field(default=False, alias="DEMO_MODE")
    student_adapter_path: str | None = Field(default=None, alias="STUDENT_ADAPTER_PATH")
    student_training_config_path: str | None = Field(
        default=None, alias="STUDENT_TRAINING_CONFIG_PATH"
    )
    student_regime: str = Field(default="kd_text_only", alias="STUDENT_REGIME")
    student_checkpoint_step: int | None = Field(default=None, alias="STUDENT_CHECKPOINT_STEP")
    student_ontology_index: str = Field(
        default="data/processed/ontology_index", alias="STUDENT_ONTOLOGY_INDEX"
    )

    # Authentication: no built-in signing secret; clinical mode fails closed without one.
    auth_provider: str | None = Field(default=None, alias="AUTH_PROVIDER")
    jwt_algorithm: str = Field(default="HS256", alias="JWT_ALGORITHM")
    jwt_secret_key: SecretStr | None = Field(default=None, alias="JWT_SECRET_KEY")
    jwt_public_key: str | None = Field(default=None, alias="JWT_PUBLIC_KEY")
    jwt_issuer: str = Field(
        default="https://auth.medtext2kg.org/realms/medtext2kg", alias="JWT_ISSUER"
    )
    jwt_audience: str = Field(default="medtext2kg-api", alias="JWT_AUDIENCE")

    # Batch ingestion limits & telemetry store (R5-04 / D-05)
    batch_max_upload_bytes: int = Field(
        default=10 * 1024 * 1024, gt=0, alias="BATCH_MAX_UPLOAD_BYTES"
    )
    batch_max_documents: int = Field(default=500, gt=0, alias="BATCH_MAX_DOCUMENTS")
    batch_max_log_lines: int = Field(default=200, gt=0, alias="BATCH_MAX_LOG_LINES")
    batch_job_ttl_seconds: int = Field(default=86400, gt=0, alias="BATCH_JOB_TTL_SECONDS")
    batch_concurrency: int = Field(default=5, gt=0, alias="BATCH_CONCURRENCY")
    sse_stream_timeout_seconds: float = Field(
        default=300.0, gt=0, alias="SSE_STREAM_TIMEOUT_SECONDS"
    )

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
