"""Explicit, versioned schema contract for the Release 3 ontology."""

from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from medtext2kg.ontology.models import Ontology

R3_ONTOLOGY_ID = "r3_ontology_v1"
R3_ONTOLOGY_SCHEMA_VERSION = 1
DEFAULT_R3_ONTOLOGY_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "ontology" / "r3_ontology_v1.yaml"
)


class R3EntityType(StrEnum):
    PATIENT = "Patient"
    DISEASE = "Disease"
    DRUG = "Drug"
    SYMPTOM = "Symptom"
    TEST = "Test"


class R3RelationType(StrEnum):
    HAS_DISEASE = "HAS_DISEASE"
    HAS_SYMPTOM = "HAS_SYMPTOM"
    TAKES = "TAKES"
    TREATS = "TREATS"
    UNDERWENT_TEST = "UNDERWENT_TEST"
    INDICATES = "INDICATES"


R3_ENTITY_TYPES: tuple[str, ...] = tuple(item.value for item in R3EntityType)
R3_RELATION_ENDPOINTS: tuple[tuple[str, str, str], ...] = (
    (R3RelationType.HAS_DISEASE, R3EntityType.PATIENT, R3EntityType.DISEASE),
    (R3RelationType.HAS_SYMPTOM, R3EntityType.PATIENT, R3EntityType.SYMPTOM),
    (R3RelationType.TAKES, R3EntityType.PATIENT, R3EntityType.DRUG),
    (R3RelationType.TREATS, R3EntityType.DRUG, R3EntityType.DISEASE),
    (R3RelationType.UNDERWENT_TEST, R3EntityType.PATIENT, R3EntityType.TEST),
    (R3RelationType.INDICATES, R3EntityType.TEST, R3EntityType.DISEASE),
)


class R3SchemaModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class R3BackwardCompatibility(R3SchemaModel):
    r2_default_ontology_unchanged: Literal[True]
    r2_entity_types_preserved: Literal[True]
    r2_relation_types_preserved: Literal[True]


class R3GoldGraphIRPolicy(R3SchemaModel):
    text_supported_facts_only: Literal[True]
    external_clinical_inference_allowed: Literal[False]
    infer_test_indication_allowed: Literal[False]
    infer_drug_treatment_allowed: Literal[False]
    negated_findings_are_positive: Literal[False]
    historical_diagnoses_are_current: Literal[False]
    uncertain_diagnoses_are_confirmed: Literal[False]
    conflicting_information_requires_adjudication: Literal[True]
    meaning_altering_requires_own_gold: Literal[True]


class R3Ontology(Ontology):
    """Ontology with a frozen identity and the exact R3-v1 endpoint table."""

    ontology_id: Literal["r3_ontology_v1"]
    schema_version: Literal[1]
    backward_compatibility: R3BackwardCompatibility
    gold_graph_ir_policy: R3GoldGraphIRPolicy

    @model_validator(mode="after")
    def enforce_r3_schema(self) -> Self:
        if self.ontology_id != R3_ONTOLOGY_ID:
            raise ValueError("ontology_id differs from the R3 ontology contract")
        if self.schema_version != R3_ONTOLOGY_SCHEMA_VERSION:
            raise ValueError("schema_version differs from the R3 ontology contract")

        entity_types = tuple(definition.name for definition in self.entity_types)
        if entity_types != R3_ENTITY_TYPES:
            raise ValueError("R3 entity types must match the canonical ordered contract")

        relation_endpoints = tuple(
            (definition.name, definition.domain, definition.range)
            for definition in self.relation_types
        )
        expected_endpoints = tuple(
            (str(name), str(domain), str(range)) for name, domain, range in R3_RELATION_ENDPOINTS
        )
        if relation_endpoints != expected_endpoints:
            raise ValueError("R3 relation endpoints must match the canonical ordered contract")
        return self


class R3OntologyLoadError(ValueError):
    """The explicitly selected R3 ontology is missing or invalid."""


def load_r3_ontology(path: str | Path = DEFAULT_R3_ONTOLOGY_PATH) -> R3Ontology:
    """Load only the R3 schema; failure never falls back to the default R2 ontology."""
    ontology_path = Path(path)
    try:
        payload = yaml.safe_load(ontology_path.read_text(encoding="utf-8"))
        return R3Ontology.model_validate(payload)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise R3OntologyLoadError(
            f"Unable to load R3 ontology from {ontology_path}: {exc}"
        ) from exc
