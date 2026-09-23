"""Deterministic validation of Graph IR against a typed medical ontology."""

import math
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, Final

from medtext2kg.ontology.loader import load_ontology
from medtext2kg.ontology.models import Ontology, PropertyDefinition
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from medtext2kg.validation.models import ValidationError, ValidationResult

ENTITY_TYPE_NOT_ALLOWED = "ENTITY_TYPE_NOT_ALLOWED"
RELATION_TYPE_NOT_ALLOWED = "RELATION_TYPE_NOT_ALLOWED"
SOURCE_ENTITY_NOT_FOUND = "SOURCE_ENTITY_NOT_FOUND"
TARGET_ENTITY_NOT_FOUND = "TARGET_ENTITY_NOT_FOUND"
INVALID_RELATION_DOMAIN = "INVALID_RELATION_DOMAIN"
INVALID_RELATION_RANGE = "INVALID_RELATION_RANGE"
UNKNOWN_ENTITY_PROPERTY = "UNKNOWN_ENTITY_PROPERTY"
UNKNOWN_RELATION_PROPERTY = "UNKNOWN_RELATION_PROPERTY"
INVALID_PROPERTY_TYPE = "INVALID_PROPERTY_TYPE"
DUPLICATE_ENTITY_ID = "DUPLICATE_ENTITY_ID"


def _is_number(value: Any) -> bool:
    if type(value) is int:
        return True
    return type(value) is float and math.isfinite(value)


PROPERTY_TYPE_CHECKERS: Final[Mapping[str, Callable[[Any], bool]]] = MappingProxyType(
    {
        "string": lambda value: isinstance(value, str),
        "float": _is_number,
        "number": _is_number,
        "boolean": lambda value: isinstance(value, bool),
        "object": lambda value: isinstance(value, dict),
    }
)


class OntologyValidator:
    """Validate Graph IR without external services or mutable state."""

    def __init__(self, ontology: Ontology | None = None) -> None:
        self.ontology = ontology or load_ontology()
        self._entity_types = {
            definition.name: definition for definition in self.ontology.entity_types
        }
        self._relation_types = {
            definition.name: definition for definition in self.ontology.relation_types
        }

    def validate(self, graph: GraphIR) -> ValidationResult:
        """Return all independently detectable ontology violations in stable order."""
        errors: list[ValidationError] = []
        entities_by_id = {}
        first_entity_indices: dict[str, int] = {}

        for entity_index, entity in enumerate(graph.entities):
            if entity.id in entities_by_id:
                first_index = first_entity_indices[entity.id]
                errors.append(
                    ValidationError(
                        code=DUPLICATE_ENTITY_ID,
                        message=(
                            f"Entity ID {entity.id!r} at index {entity_index} duplicates "
                            f"the entity at index {first_index}; assign a unique graph-local ID."
                        ),
                        entity_id=entity.id,
                        entity_index=entity_index,
                        details={"first_entity_index": first_index},
                    )
                )
            else:
                entities_by_id[entity.id] = entity
                first_entity_indices[entity.id] = entity_index

            definition = self._entity_types.get(entity.type)
            if definition is None:
                errors.append(
                    ValidationError(
                        code=ENTITY_TYPE_NOT_ALLOWED,
                        message=(
                            f"Entity {entity.id!r} at index {entity_index} has unsupported type "
                            f"{entity.type!r}; allowed types are {sorted(self._entity_types)}."
                        ),
                        entity_id=entity.id,
                        entity_index=entity_index,
                        details={"actual_type": entity.type},
                    )
                )
                continue

            errors.extend(
                self._validate_properties(
                    properties=entity.properties,
                    definitions=definition.properties,
                    unknown_code=UNKNOWN_ENTITY_PROPERTY,
                    owner_label=f"Entity {entity.id!r} of type {entity.type!r}",
                    context={"entity_id": entity.id, "entity_index": entity_index},
                )
            )

        for relation_index, relation in enumerate(graph.relations):
            relation_context = self._relation_context(relation, relation_index)
            definition = self._relation_types.get(relation.relation)
            if definition is None:
                errors.append(
                    ValidationError(
                        code=RELATION_TYPE_NOT_ALLOWED,
                        message=(
                            f"Relation {relation.relation!r} at index {relation_index} is not "
                            f"allowed; allowed relations are {sorted(self._relation_types)}."
                        ),
                        **relation_context,
                        details={"actual_relation": relation.relation},
                    )
                )
            else:
                errors.extend(
                    self._validate_properties(
                        properties=relation.properties,
                        definitions=definition.properties,
                        unknown_code=UNKNOWN_RELATION_PROPERTY,
                        owner_label=(f"Relation {relation.relation!r} at index {relation_index}"),
                        context=relation_context,
                    )
                )

            source = entities_by_id.get(relation.source)
            if source is None:
                errors.append(
                    ValidationError(
                        code=SOURCE_ENTITY_NOT_FOUND,
                        message=(
                            f"Relation {relation.relation!r} at index {relation_index} references "
                            f"missing source entity ID {relation.source!r}."
                        ),
                        **relation_context,
                        details={"source": relation.source},
                    )
                )
            elif definition is not None and source.type != definition.domain:
                errors.append(
                    ValidationError(
                        code=INVALID_RELATION_DOMAIN,
                        message=(
                            f"Relation {relation.relation!r} at index {relation_index} requires "
                            f"source type {definition.domain!r}, but entity {source.id!r} has type "
                            f"{source.type!r}."
                        ),
                        **relation_context,
                        details={
                            "source": relation.source,
                            "expected_type": definition.domain,
                            "actual_type": source.type,
                        },
                    )
                )

            target = entities_by_id.get(relation.target)
            if target is None:
                errors.append(
                    ValidationError(
                        code=TARGET_ENTITY_NOT_FOUND,
                        message=(
                            f"Relation {relation.relation!r} at index {relation_index} references "
                            f"missing target entity ID {relation.target!r}."
                        ),
                        **relation_context,
                        details={"target": relation.target},
                    )
                )
            elif definition is not None and target.type != definition.range:
                errors.append(
                    ValidationError(
                        code=INVALID_RELATION_RANGE,
                        message=(
                            f"Relation {relation.relation!r} at index {relation_index} requires "
                            f"target type {definition.range!r}, but entity {target.id!r} has type "
                            f"{target.type!r}."
                        ),
                        **relation_context,
                        details={
                            "target": relation.target,
                            "expected_type": definition.range,
                            "actual_type": target.type,
                        },
                    )
                )

        return ValidationResult.from_errors(errors)

    @staticmethod
    def _relation_context(relation: MedicalRelation, relation_index: int) -> dict[str, Any]:
        return {"relation_id": relation.id, "relation_index": relation_index}

    @staticmethod
    def _validate_properties(
        *,
        properties: dict[str, Any],
        definitions: list[PropertyDefinition],
        unknown_code: str,
        owner_label: str,
        context: dict[str, Any],
    ) -> list[ValidationError]:
        errors: list[ValidationError] = []
        definitions_by_name = {definition.name: definition for definition in definitions}

        for property_name in sorted(properties):
            value = properties[property_name]
            definition = definitions_by_name.get(property_name)
            if definition is None:
                errors.append(
                    ValidationError(
                        code=unknown_code,
                        message=(
                            f"{owner_label} contains unsupported property {property_name!r}; "
                            f"allowed properties are {sorted(definitions_by_name)}."
                        ),
                        property_name=property_name,
                        **context,
                        details={"actual_value": value},
                    )
                )
                continue

            if not PROPERTY_TYPE_CHECKERS[definition.type](value):
                errors.append(
                    ValidationError(
                        code=INVALID_PROPERTY_TYPE,
                        message=(
                            f"{owner_label} property {property_name!r} must have ontology type "
                            f"{definition.type!r}, but received {type(value).__name__!r}."
                        ),
                        property_name=property_name,
                        **context,
                        details={
                            "expected_type": definition.type,
                            "actual_type": type(value).__name__,
                            "actual_value": value,
                        },
                    )
                )

        return errors


def validate_graph_ir(graph: GraphIR, ontology: Ontology | None = None) -> ValidationResult:
    """Convenience entry point for one-off Graph IR validation."""
    return OntologyValidator(ontology).validate(graph)
