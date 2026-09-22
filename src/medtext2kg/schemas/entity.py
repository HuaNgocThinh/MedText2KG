"""Medical entities identified by stable graph-local IDs."""

from pydantic import Field, JsonValue

from medtext2kg.schemas.common import Confidence, Identifier, IRModel, Provenance


class MedicalEntity(IRModel):
    id: Identifier
    type: Identifier
    surface_form: str | None = None
    canonical_name: str | None = None
    concept_id: str | None = None
    properties: dict[str, JsonValue] = Field(default_factory=dict)
    confidence: Confidence | None = None
    provenance: Provenance | None = None
