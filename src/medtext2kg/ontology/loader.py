"""Load YAML ontology definitions into validated Python models."""

from pathlib import Path

import yaml
from pydantic import ValidationError

from medtext2kg.ontology.models import Ontology

DEFAULT_ONTOLOGY_PATH = Path(__file__).resolve().parents[3] / "configs" / "ontology.yaml"


class OntologyLoadError(ValueError):
    """The ontology file could not be read or failed schema validation."""


def load_ontology(path: str | Path = DEFAULT_ONTOLOGY_PATH) -> Ontology:
    """Read a YAML file; explicit relative paths are relative to the working directory."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return Ontology.model_validate(data)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise OntologyLoadError(f"Unable to load ontology from {path}: {exc}") from exc
