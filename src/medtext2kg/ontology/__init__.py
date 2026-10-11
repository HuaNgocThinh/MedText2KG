"""Ontology definitions and explicit versioned schema loaders."""

from medtext2kg.ontology.r3_schema import (
    DEFAULT_R3_ONTOLOGY_PATH,
    R3_ENTITY_TYPES,
    R3_ONTOLOGY_ID,
    R3_ONTOLOGY_SCHEMA_VERSION,
    R3_RELATION_ENDPOINTS,
    R3BackwardCompatibility,
    R3EntityType,
    R3GoldGraphIRPolicy,
    R3Ontology,
    R3OntologyLoadError,
    R3RelationType,
    load_r3_ontology,
)

__all__ = [
    "DEFAULT_R3_ONTOLOGY_PATH",
    "R3_ENTITY_TYPES",
    "R3_ONTOLOGY_ID",
    "R3_ONTOLOGY_SCHEMA_VERSION",
    "R3_RELATION_ENDPOINTS",
    "R3BackwardCompatibility",
    "R3EntityType",
    "R3GoldGraphIRPolicy",
    "R3Ontology",
    "R3OntologyLoadError",
    "R3RelationType",
    "load_r3_ontology",
]
