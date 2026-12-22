"""Typed contracts for ontology retrieval configuration and results."""

from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

OntologyDocumentKind = Literal["entity", "relation"]
InclusionReason = Literal["retrieved", "relation_endpoint", "fallback"]
FiniteScore = Annotated[float, Field(allow_inf_nan=False)]


class RetrievalModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RetrievalDescription(RetrievalModel):
    description: str = Field(min_length=1)

    @field_validator("description")
    @classmethod
    def normalize_description_whitespace(cls, value: str) -> str:
        normalized = " ".join(value.split())
        if not normalized:
            raise ValueError("description must not be blank")
        return normalized


class RetrievalFallbackConfig(RetrievalModel):
    enabled: bool = True
    include_core_entities: list[str] = Field(default_factory=lambda: ["Patient"])

    @field_validator("include_core_entities")
    @classmethod
    def validate_core_entities(cls, values: list[str]) -> list[str]:
        normalized = [value.strip() for value in values]
        if any(not value for value in normalized):
            raise ValueError("fallback entity names must not be blank")
        if len(normalized) != len(set(normalized)):
            raise ValueError("fallback entity names must be unique")
        return normalized


class OntologyRetrievalConfig(RetrievalModel):
    embedding_model: str = Field(min_length=1)
    # Optional for the historical v1 index.  New index versions must pin an
    # immutable Hugging Face commit so the embedding bytes are reproducible.
    embedding_revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    entity_top_k: int = Field(gt=0)
    relation_top_k: int = Field(gt=0)
    include_relation_endpoints: Literal[True] = True
    fallback: RetrievalFallbackConfig = Field(default_factory=RetrievalFallbackConfig)
    entities: dict[str, RetrievalDescription] = Field(min_length=1)
    relations: dict[str, RetrievalDescription] = Field(min_length=1)

    @field_validator("embedding_model")
    @classmethod
    def strip_model_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("embedding_model must not be blank")
        return stripped


class OntologyDocument(RetrievalModel):
    kind: OntologyDocumentKind
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    domain: str | None = None
    range: str | None = None
    embedding_text: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_endpoints(self) -> Self:
        if self.kind == "entity" and (self.domain is not None or self.range is not None):
            raise ValueError("entity documents must not define domain or range")
        if self.kind == "relation" and (not self.domain or not self.range):
            raise ValueError("relation documents require domain and range")
        return self


class OntologyDocumentSet(RetrievalModel):
    entities: list[OntologyDocument]
    relations: list[OntologyDocument]

    @model_validator(mode="after")
    def validate_document_kinds_and_names(self) -> Self:
        if any(document.kind != "entity" for document in self.entities):
            raise ValueError("entities must contain only entity documents")
        if any(document.kind != "relation" for document in self.relations):
            raise ValueError("relations must contain only relation documents")
        for documents in (self.entities, self.relations):
            names = [document.name for document in documents]
            if len(names) != len(set(names)):
                raise ValueError("ontology document names must be unique within each kind")
        return self


class RetrievedOntologyItem(OntologyDocument):
    similarity_score: FiniteScore | None = None
    rank: int | None = Field(default=None, ge=1)
    inclusion_reason: InclusionReason

    @classmethod
    def from_document(
        cls,
        document: OntologyDocument,
        *,
        inclusion_reason: InclusionReason,
        similarity_score: float | None = None,
        rank: int | None = None,
    ) -> "RetrievedOntologyItem":
        return cls(
            **document.model_dump(),
            inclusion_reason=inclusion_reason,
            similarity_score=similarity_score,
            rank=rank,
        )


class RetrievalMetadata(RetrievalModel):
    model: str = Field(min_length=1)
    entity_top_k: int = Field(gt=0)
    relation_top_k: int = Field(gt=0)
    include_relation_endpoints: Literal[True] = True
    similarity_strategy: Literal["cosine_similarity_via_normalized_inner_product"] = (
        "cosine_similarity_via_normalized_inner_product"
    )


class OntologyContext(RetrievalModel):
    entities: list[RetrievedOntologyItem] = Field(default_factory=list)
    relations: list[RetrievedOntologyItem] = Field(default_factory=list)
    retrieval_metadata: RetrievalMetadata

    @model_validator(mode="after")
    def validate_context(self) -> Self:
        if any(item.kind != "entity" for item in self.entities):
            raise ValueError("context entities must contain only entity documents")
        if any(item.kind != "relation" for item in self.relations):
            raise ValueError("context relations must contain only relation documents")
        for items in (self.entities, self.relations):
            names = [item.name for item in items]
            if len(names) != len(set(names)):
                raise ValueError("retrieved ontology item names must be unique within each kind")
        return self


class RetrievalIndexMetadata(RetrievalModel):
    format_version: Literal[1] = 1
    config: OntologyRetrievalConfig
    entity_document_count: int = Field(ge=1)
    relation_document_count: int = Field(ge=1)
    embedding_dimension: int = Field(ge=1)
    similarity_strategy: Literal["cosine_similarity_via_normalized_inner_product"] = (
        "cosine_similarity_via_normalized_inner_product"
    )
    provenance: dict[str, Any] = Field(default_factory=dict)
