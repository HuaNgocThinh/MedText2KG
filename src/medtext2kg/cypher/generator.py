"""Deterministic, parameterized Cypher generation from validated Graph IR."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from medtext2kg.validation.models import ValidationResult
from medtext2kg.validation.ontology_validator import OntologyValidator

# Each tuple is an ordered fallback strategy. These are the only labels and identity
# property names that may be inserted into generated query text.
NODE_IDENTITY_STRATEGIES: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "Patient": ("patient_id",),
        "Disease": ("concept_id", "canonical_name"),
        "Drug": ("concept_id", "canonical_name"),
        "Symptom": ("concept_id", "canonical_name"),
    }
)

# Relationship names are query syntax and cannot be Cypher parameters. Keeping a fixed
# allowlist prevents untrusted Graph IR values from becoming query text.
SUPPORTED_RELATIONSHIPS: Final[frozenset[str]] = frozenset(
    {"HAS_DISEASE", "HAS_SYMPTOM", "TAKES", "TREATS"}
)
RELATIONSHIP_METADATA: Final[tuple[str, ...]] = ("confidence", "negated", "temporal")
TAKES_PROPERTIES: Final[tuple[str, ...]] = ("dose", "unit", "frequency")


class CypherStatement(BaseModel):
    """One executable Cypher query and its separately bound data values."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)

    @property
    def cypher(self) -> str:
        """Readable alias for clients that call query text ``cypher``."""
        return self.query


class CypherGenerationError(ValueError):
    """Graph IR cannot be converted safely into supported production Cypher."""

    def __init__(
        self,
        message: str,
        *,
        validation_result: ValidationResult | None = None,
    ) -> None:
        super().__init__(message)
        self.validation_result = validation_result


class CypherGenerator:
    """Generate allowlisted Cypher statements after deterministic validation."""

    def __init__(self, validator: OntologyValidator | None = None) -> None:
        self.validator = validator or OntologyValidator()

    def generate(self, graph: GraphIR) -> list[CypherStatement]:
        """Validate ``graph`` and emit nodes first, then relationships, in input order."""
        validation_result = self.validator.validate(graph)
        if not validation_result.is_valid:
            codes = ", ".join(error.code for error in validation_result.errors)
            raise CypherGenerationError(
                f"Graph IR failed ontology validation: {codes}",
                validation_result=validation_result,
            )

        self._ensure_supported_syntax(graph)
        entities_by_id = {entity.id: entity for entity in graph.entities}
        statements = [self._node_statement(entity) for entity in graph.entities]
        statements.extend(
            self._relationship_statement(
                relation,
                entities_by_id[relation.source],
                entities_by_id[relation.target],
            )
            for relation in graph.relations
        )
        return statements

    @staticmethod
    def _ensure_supported_syntax(graph: GraphIR) -> None:
        for entity in graph.entities:
            if entity.type not in NODE_IDENTITY_STRATEGIES:
                raise CypherGenerationError(f"Unsupported Cypher node label: {entity.type!r}")
        for relation in graph.relations:
            if relation.relation not in SUPPORTED_RELATIONSHIPS:
                raise CypherGenerationError(
                    f"Unsupported Cypher relationship type: {relation.relation!r}"
                )

    def _node_statement(self, entity: MedicalEntity) -> CypherStatement:
        identity_property, identity_value = self.resolve_node_identity(entity)
        query = (
            f"MERGE (node:{entity.type} "
            f"{{{identity_property}: $identity_value}})\n"
            "SET node += $properties"
        )
        return CypherStatement(
            query=query,
            parameters={
                "identity_value": identity_value,
                "properties": self._node_properties(
                    entity,
                    identity_property=identity_property,
                    identity_value=identity_value,
                ),
            },
        )

    def _relationship_statement(
        self,
        relation: MedicalRelation,
        source: MedicalEntity,
        target: MedicalEntity,
    ) -> CypherStatement:
        source_property, source_value = self.resolve_node_identity(source)
        target_property, target_value = self.resolve_node_identity(target)
        relationship_type = relation.relation
        if relationship_type not in SUPPORTED_RELATIONSHIPS:
            raise CypherGenerationError(
                f"Unsupported Cypher relationship type: {relationship_type!r}"
            )

        query = (
            f"MATCH (source:{source.type} {{{source_property}: $source_identity}})\n"
            f"MATCH (target:{target.type} {{{target_property}: $target_identity}})\n"
            f"MERGE (source)-[relationship:{relationship_type}]->(target)\n"
            "SET relationship += $properties"
        )
        return CypherStatement(
            query=query,
            parameters={
                "source_identity": source_value,
                "target_identity": target_value,
                "properties": self._relationship_properties(relation),
            },
        )

    @staticmethod
    def resolve_node_identity(entity: MedicalEntity) -> tuple[str, str]:
        """Resolve a node identity using the centralized ordered strategy."""
        strategy = NODE_IDENTITY_STRATEGIES.get(entity.type)
        if strategy is None:
            raise CypherGenerationError(f"Unsupported Cypher node label: {entity.type!r}")

        for property_name in strategy:
            value = CypherGenerator._identity_candidate(entity, property_name)
            if isinstance(value, str) and value.strip():
                return property_name, value

        raise CypherGenerationError(
            f"Entity {entity.id!r} of type {entity.type!r} has no usable identity; "
            f"expected one of {strategy}."
        )

    @staticmethod
    def _identity_candidate(entity: MedicalEntity, property_name: str) -> Any:
        if property_name == "patient_id":
            return entity.properties.get("patient_id")
        if property_name == "concept_id":
            return entity.concept_id or entity.properties.get("concept_id")
        if property_name == "canonical_name":
            return entity.canonical_name or entity.properties.get("name")
        raise CypherGenerationError(f"Unsupported node identity property: {property_name!r}")

    @staticmethod
    def _node_properties(
        entity: MedicalEntity,
        *,
        identity_property: str,
        identity_value: str,
    ) -> dict[str, Any]:
        if entity.type == "Patient":
            properties = {"patient_id": entity.properties.get("patient_id")}
        else:
            concept_id = entity.concept_id or entity.properties.get("concept_id")
            canonical_name = entity.canonical_name or entity.properties.get("name")
            surface_form = entity.surface_form or entity.properties.get("surface_form")
            properties = {
                name: value
                for name, value in (
                    ("concept_id", concept_id),
                    ("canonical_name", canonical_name),
                    ("surface_form", surface_form),
                )
                if value is not None
            }

        properties[identity_property] = identity_value
        return properties

    @staticmethod
    def _relationship_properties(relation: MedicalRelation) -> dict[str, Any]:
        properties: dict[str, Any] = {}

        for name in RELATIONSHIP_METADATA:
            dedicated_value = getattr(relation, name)
            if name == "negated":
                properties[name] = (
                    dedicated_value
                    if name in relation.model_fields_set
                    else relation.properties.get(name, dedicated_value)
                )
            else:
                value = dedicated_value
                if value is None:
                    value = relation.properties.get(name)
                if value is not None:
                    properties[name] = value

        if relation.relation == "TAKES":
            for name in TAKES_PROPERTIES:
                if name in relation.properties:
                    properties[name] = relation.properties[name]

        return properties


def generate_cypher(
    graph: GraphIR,
    validator: OntologyValidator | None = None,
) -> list[CypherStatement]:
    """Convenience entry point for deterministic Graph IR conversion."""
    return CypherGenerator(validator).generate(graph)
