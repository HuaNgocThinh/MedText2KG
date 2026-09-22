"""Database-independent medical graph intermediate representation."""

from typing import Self

from pydantic import Field, JsonValue, model_validator

from medtext2kg.schemas.common import IRModel
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.relation import MedicalRelation


class GraphIR(IRModel):
    document_id: str | None = None
    entities: list[MedicalEntity] = Field(default_factory=list)
    relations: list[MedicalRelation] = Field(default_factory=list)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        entity_ids = {entity.id for entity in self.entities}
        if len(entity_ids) != len(self.entities):
            raise ValueError("Entity IDs must be unique")
        for relation in self.relations:
            for endpoint in (relation.source, relation.target):
                if endpoint not in entity_ids:
                    raise ValueError(f"Relation references unknown entity ID: {endpoint!r}")
        return self
