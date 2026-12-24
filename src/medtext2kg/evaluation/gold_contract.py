"""Evaluation-only Gold/validation dataset contract for R5-05-03.

These models deliberately do not extend or replace the production GraphIR models.
They preserve annotation context (including unavailable fields and adjudication
metadata) that is needed to evaluate GraphIR later.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

GOLD_CONTRACT_ID = "r5_05_gold_validation_contract_v1"
GOLD_CONTRACT_VERSION = "1.0.0"
GOLD_CONTRACT_V2_ID = "r5_05_gold_validation_contract_v2"
GOLD_CONTRACT_V2_VERSION = "2.0.0"

DatasetSplit = Literal["train", "validation", "test"]
Eligibility = Literal[
    "ELIGIBLE_VALIDATION",
    "ELIGIBLE_DEVELOPMENT_ONLY",
    "TRAINING_ONLY",
    "HISTORICAL_BENCHMARK_ONLY",
    "SEALED_RESTRICTED",
    "INSUFFICIENT_EVIDENCE",
]
RecordAnnotationStatus = Literal[
    "complete",
    "partial",
    "unavailable",
    "not_applicable",
    "pending",
    "disputed",
    "adjudicated",
]
ReviewStatus = Literal["unreviewed", "pending", "approved", "rejected", "disputed", "adjudicated"]
AnnotationSourceType = Literal[
    "human",
    "machine_generated",
    "imported_historical",
    "independently_adjudicated",
]
IndependenceStatus = Literal["independent", "training_derived", "unknown"]
AdjudicationDecision = Literal["accept", "modify", "reject", "pending"]
ConceptMappingStatus = Literal[
    "mapped",
    "no_mapping",
    "unavailable",
    "uncertain",
    "disputed",
    "adjudicated",
]
AssertionPolarity = Literal[
    "positive",
    "negative",
    "uncertain",
    "unknown",
    "unavailable",
    "not_applicable",
]
NegationStatus = Literal["affirmed", "negated", "unknown", "unavailable", "not_applicable"]
CertaintyStatus = Literal["certain", "uncertain", "unknown", "unavailable", "not_applicable"]
TemporalValue = Literal[
    "current",
    "past",
    "historical",
    "future",
    "ongoing",
    "unknown",
    "unavailable",
    "not_applicable",
]
Experiencer = Literal["patient", "family", "other", "unknown", "unavailable", "not_applicable"]
DuplicateRelationPolicy = Literal["reject", "allow_distinct_assertions"]
SpanOverlapPolicy = Literal["reject", "allow_distinct_annotations"]


class GoldModel(BaseModel):
    """Strict base model: unknown fields are contract errors."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class TextSpan(GoldModel):
    """Zero-based, half-open Unicode code-point span ``[start, end)``."""

    # Bounds and ordering are intentionally checked by GoldDatasetValidator so
    # malformed annotations receive stable domain-specific diagnostics.
    start: int
    end: int


class SentenceBoundary(GoldModel):
    sentence_id: str = Field(min_length=1)
    span: TextSpan
    text: str | None = None


class SourceDocument(GoldModel):
    """Original source text and its sentence/offset coordinate system."""

    document_id: str = Field(min_length=1)
    source_text: str | None = None
    source_text_reference: str | None = Field(default=None, min_length=1)
    text_encoding: Literal["unicode_code_points"] = "unicode_code_points"
    source_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    sentences: list[SentenceBoundary] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_text_or_reference(self) -> Self:
        if self.source_text is None and self.source_text_reference is None:
            raise ValueError("source_text or source_text_reference is required")
        return self


class AnnotationProvenance(GoldModel):
    """Safe, pseudonymous annotation and adjudication metadata."""

    annotation_id: str = Field(min_length=1)
    source_type: AnnotationSourceType
    independence: IndependenceStatus = "unknown"
    annotator_id: str | None = Field(default=None, min_length=1)
    annotator_role: str | None = Field(default=None, min_length=1)
    annotated_at: datetime | None = None
    guideline_version: str | None = Field(default=None, min_length=1)
    review_status: ReviewStatus = "unreviewed"
    reviewer_id: str | None = Field(default=None, min_length=1)
    adjudication_decision: AdjudicationDecision | None = None
    adjudicated_at: datetime | None = None
    rationale_reference: str | None = Field(default=None, min_length=1)

    @field_validator("annotated_at", "adjudicated_at", mode="before")
    @classmethod
    def parse_iso_datetime(cls, value: object) -> object:
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                return value
        return value


class ClinicalContext(GoldModel):
    """Structured assertion fields; unknown values are never inferred."""

    assertion: AssertionPolarity = "unknown"
    negation: NegationStatus = "unknown"
    certainty: CertaintyStatus = "unknown"
    temporality: TemporalValue = "unknown"
    interval_start: date | None = None
    interval_end: date | None = None
    experiencer: Experiencer = "unknown"

    @field_validator("interval_start", "interval_end", mode="before")
    @classmethod
    def parse_iso_date(cls, value: object) -> object:
        if isinstance(value, str):
            try:
                return date.fromisoformat(value)
            except ValueError:
                return value
        return value


class ConceptMapping(GoldModel):
    """Concept mapping with explicit absence, uncertainty, and dispute states."""

    status: ConceptMappingStatus
    concept_id: str | None = Field(default=None, min_length=1)
    ontology_id: str | None = Field(default=None, min_length=1)
    ontology_version: str | None = Field(default=None, min_length=1)
    provenance: AnnotationProvenance | None = None


class GoldEntity(GoldModel):
    """One annotation-local entity mention and optional concept mapping."""

    annotation_id: str = Field(min_length=1)
    source_document_id: str = Field(min_length=1)
    sentence_id: str | None = Field(default=None, min_length=1)
    entity_type: str = Field(min_length=1)
    mention: str = Field(min_length=1)
    span: TextSpan
    canonical_name: str | None = Field(default=None, min_length=1)
    concept_mapping: ConceptMapping | None = None
    context: ClinicalContext | None = None
    annotation_status: RecordAnnotationStatus = "complete"
    review_status: ReviewStatus = "unreviewed"
    evidence_ids: list[str] = Field(default_factory=list)
    provenance: AnnotationProvenance | None = None


class GoldRelation(GoldModel):
    """Directed relation annotation using entity annotation IDs as endpoints."""

    annotation_id: str = Field(min_length=1)
    source_document_id: str = Field(min_length=1)
    source_entity_id: str = Field(min_length=1)
    target_entity_id: str = Field(min_length=1)
    relation_type: str = Field(min_length=1)
    context: ClinicalContext | None = None
    annotation_status: RecordAnnotationStatus = "complete"
    review_status: ReviewStatus = "unreviewed"
    evidence_ids: list[str] = Field(default_factory=list)
    provenance: AnnotationProvenance | None = None


class EvidenceAnnotation(GoldModel):
    """Exact source evidence for one entity or relation annotation."""

    evidence_id: str = Field(min_length=1)
    source_document_id: str = Field(min_length=1)
    sentence_id: str | None = Field(default=None, min_length=1)
    span: TextSpan
    evidence_text: str | None = None
    entity_annotation_id: str | None = Field(default=None, min_length=1)
    relation_annotation_id: str | None = Field(default=None, min_length=1)
    annotation_status: RecordAnnotationStatus = "complete"
    review_status: ReviewStatus = "unreviewed"
    provenance: AnnotationProvenance | None = None


class GoldRecord(GoldModel):
    """One sample/document record under a :class:`GoldDataset` envelope."""

    sample_id: str = Field(min_length=1)
    source_document_id: str = Field(min_length=1)
    source_document: SourceDocument
    lineage_parent_id: str | None = Field(default=None, min_length=1)
    lineage_parent_dataset_id: str | None = Field(default=None, min_length=1)
    eligibility: Eligibility | None = None
    annotation_status: RecordAnnotationStatus = "complete"
    gold_provenance: AnnotationProvenance | None = None
    entities: list[GoldEntity] = Field(default_factory=list)
    relations: list[GoldRelation] = Field(default_factory=list)
    evidence: list[EvidenceAnnotation] = Field(default_factory=list)


class GoldDataset(GoldModel):
    """Versioned dataset envelope used by the deterministic Gold validator."""

    contract_id: str
    contract_version: str
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    split: DatasetSplit
    eligibility: Eligibility
    duplicate_relation_policy: DuplicateRelationPolicy = "reject"
    span_overlap_policy: SpanOverlapPolicy = "reject"
    gold_provenance: AnnotationProvenance | None = None
    records: list[GoldRecord] = Field(min_length=1)


ConceptMappingStatusV2 = Literal[
    "mapped",
    "no_mapping",
    "unavailable",
    "uncertain",
    "disputed",
    "adjudicated",
    "not_assessed",
]


class ConceptMappingV2(GoldModel):
    """Gold v2 concept mapping, including R6-05's explicit deferred state."""

    status: ConceptMappingStatusV2
    concept_id: str | None = Field(default=None, min_length=1)
    ontology_id: str | None = Field(default=None, min_length=1)
    ontology_version: str | None = Field(default=None, min_length=1)
    provenance: AnnotationProvenance | None = None


class GoldEntityV2(GoldEntity):
    """Gold v2 entity with the v2-only concept mapping status set."""

    concept_mapping: ConceptMappingV2 | None = None


class GoldRecordV2(GoldRecord):
    """Gold v2 record; all other v1 record fields retain their contract."""

    entities: list[GoldEntityV2] = Field(default_factory=list)


class GoldDatasetV2(GoldDataset):
    """Versioned Gold v2 envelope without widening the v1 Pydantic models."""

    contract_id: Literal[GOLD_CONTRACT_V2_ID]
    contract_version: Literal[GOLD_CONTRACT_V2_VERSION]
    records: list[GoldRecordV2] = Field(min_length=1)


# Friendly aliases for callers that prefer annotation-oriented names.
GoldDatasetContract = GoldDataset
GoldEntityAnnotation = GoldEntity
GoldRelationAnnotation = GoldRelation
SourceTextDocument = SourceDocument
TextOffset = TextSpan
AssertionContext = ClinicalContext
