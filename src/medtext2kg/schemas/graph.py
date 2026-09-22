"""Database-independent medical graph intermediate representation."""

from pydantic import Field, JsonValue

from medtext2kg.schemas.common import IRModel
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.relation import MedicalRelation


class GraphIR(IRModel):
    """A structurally valid graph ready for ontology validation.

    Cross-record constraints such as unique entity IDs and resolvable relation
    endpoints are intentionally handled by ``OntologyValidator``. Keeping them
    out of Pydantic parsing lets the validator report every issue in one pass.
    """

    document_id: str | None = None
    entities: list[MedicalEntity] = Field(default_factory=list)
    relations: list[MedicalRelation] = Field(default_factory=list)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
