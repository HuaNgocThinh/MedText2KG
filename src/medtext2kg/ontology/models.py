"""Typed definitions for the medical ontology configuration."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator


class DefinitionModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class PropertyDefinition(DefinitionModel):
    name: str = Field(min_length=1)
    type: Literal["string", "float", "number", "boolean", "object"]
    required: bool = False
    default: JsonValue = None

    @model_validator(mode="after")
    def validate_default(self) -> Self:
        if self.default is None:
            return self
        valid = {
            "string": isinstance(self.default, str),
            "float": type(self.default) in (int, float),
            "number": type(self.default) in (int, float),
            "boolean": isinstance(self.default, bool),
            "object": isinstance(self.default, dict),
        }
        if not valid[self.type]:
            raise ValueError(f"Default for {self.name!r} must match type {self.type!r}")
        return self


def ensure_unique(names: list[str], context: str) -> None:
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate names in {context}")


class EntityTypeDefinition(DefinitionModel):
    name: str = Field(min_length=1)
    description: str | None = None
    properties: list[PropertyDefinition] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique_properties(self) -> Self:
        ensure_unique([prop.name for prop in self.properties], f"{self.name} properties")
        return self


class RelationDefinition(EntityTypeDefinition):
    """Domain and range are entity type names, not graph entity IDs."""

    domain: str = Field(min_length=1)
    range: str = Field(min_length=1)


class Ontology(DefinitionModel):
    version: str = Field(min_length=1)
    description: str | None = None
    entity_types: list[EntityTypeDefinition] = Field(min_length=1)
    relation_types: list[RelationDefinition] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_definitions(self) -> Self:
        names = [entity.name for entity in self.entity_types]
        ensure_unique(names, "entity_types")
        ensure_unique([relation.name for relation in self.relation_types], "relation_types")
        for relation in self.relation_types:
            if relation.domain not in names or relation.range not in names:
                raise ValueError(f"Unknown domain or range in relation {relation.name!r}")
        return self
