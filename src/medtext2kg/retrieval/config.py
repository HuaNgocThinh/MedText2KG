"""Typed YAML configuration loading for ontology retrieval."""

from pathlib import Path

import yaml
from pydantic import ValidationError

from medtext2kg.retrieval.models import OntologyRetrievalConfig

DEFAULT_RETRIEVAL_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "ontology_retrieval.yaml"
)


class OntologyRetrievalConfigError(ValueError):
    """Retrieval configuration could not be read or validated."""


def load_ontology_retrieval_config(
    path: str | Path = DEFAULT_RETRIEVAL_CONFIG_PATH,
) -> OntologyRetrievalConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return OntologyRetrievalConfig.model_validate(payload)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise OntologyRetrievalConfigError(
            f"Unable to load ontology retrieval config from {config_path}: {exc}"
        ) from exc
