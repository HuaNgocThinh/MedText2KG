"""Directed medical relationships referencing entity IDs."""

from pydantic import Field, JsonValue, StrictBool

from medtext2kg.schemas.common import Confidence, Identifier, IRModel, Provenance


class MedicalRelation(IRModel):
    id: Identifier | None = None
    source: Identifier
    relation: Identifier
    target: Identifier
    properties: dict[str, JsonValue] = Field(default_factory=dict)
    confidence: Confidence | None = None
    negated: StrictBool = False
    temporal: str | None = None
    provenance: Provenance | None = None
