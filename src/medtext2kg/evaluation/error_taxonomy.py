"""Versioned deterministic error taxonomy and standardized error records for R5-05-05.

This module defines ``r5_05_error_taxonomy_v1`` (version ``1.0.0``), explicit
category specifications, applicability boundaries, and machine-readable
``DetailedErrorRecord`` structures without modifying production GraphIR,
R5-05-03 Gold contracts, or R5-05-04 scoring semantics.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

R5_ERROR_TAXONOMY_ID = "r5_05_error_taxonomy_v1"
R5_ERROR_TAXONOMY_VERSION = "1.0.0"


class ErrorCategory(StrEnum):
    """Canonical R5-05-05 error taxonomy categories."""

    # Entity errors
    ENTITY_OMISSION = "ENTITY_OMISSION"
    ENTITY_HALLUCINATION = "ENTITY_HALLUCINATION"
    ENTITY_BOUNDARY_ERROR = "ENTITY_BOUNDARY_ERROR"
    ENTITY_TYPE_ERROR = "ENTITY_TYPE_ERROR"

    # Relation errors
    RELATION_OMISSION = "RELATION_OMISSION"
    RELATION_HALLUCINATION = "RELATION_HALLUCINATION"
    RELATION_TYPE_ERROR = "RELATION_TYPE_ERROR"
    RELATION_DIRECTION_ERROR = "RELATION_DIRECTION_ERROR"

    # Ontology mapping error
    ONTOLOGY_MAPPING_ERROR = "ONTOLOGY_MAPPING_ERROR"

    # Clinical context errors
    NEGATION_ERROR = "NEGATION_ERROR"
    UNCERTAINTY_ERROR = "UNCERTAINTY_ERROR"
    TEMPORALITY_ERROR = "TEMPORALITY_ERROR"
    EXPERIENCER_ERROR = "EXPERIENCER_ERROR"

    # Grounding and semantic errors
    EVIDENCE_ERROR = "EVIDENCE_ERROR"
    UNSUPPORTED_INFERENCE = "UNSUPPORTED_INFERENCE"

    # Operational errors (distinct identities; never conflate failure modes)
    FORMAT_SCHEMA_ERROR = "FORMAT_SCHEMA_ERROR"
    GENERATION_FAILURE = "GENERATION_FAILURE"
    MISSING_PREDICTION = "MISSING_PREDICTION"
    ONTOLOGY_CONSTRAINT_VIOLATION = "ONTOLOGY_CONSTRAINT_VIOLATION"


class ErrorGranularity(StrEnum):
    """Structural level at which an error incident is anchored."""

    SAMPLE = "sample"
    ENTITY = "entity"
    RELATION = "relation"
    CONCEPT = "concept"
    CONTEXT = "context"
    EVIDENCE = "evidence"
    OPERATIONAL = "operational"


class ClassificationOrigin(StrEnum):
    """Distinguishes deterministic automatic labels from human adjudication."""

    AUTOMATIC_DETERMINISTIC = "automatic_deterministic"
    HUMAN_VERIFIED = "human_verified"


class VerificationStatus(StrEnum):
    """Human verification state; automatic analysis is never auto-verified."""

    UNVERIFIED = "unverified"
    VERIFIED = "verified"
    UNVERIFIABLE = "unverifiable"
    NOT_APPLICABLE = "not_applicable"


class ClassificationSupportStatus(StrEnum):
    """Whether automatic deterministic classification is possible with current schemas."""

    AUTOMATIC_SUPPORTED = "automatic_supported"
    CONDITIONAL_SCHEMA_REQUIRED = "conditional_schema_required"
    MANUAL_VERIFICATION_REQUIRED = "manual_verification_required"
    NOT_EVALUABLE_CURRENT_SCHEMA = "not_evaluable_current_schema"


class ApplicabilityState(StrEnum):
    """Explicit evaluation applicability for an error record or dimension."""

    APPLICABLE = "APPLICABLE"
    NOT_EVALUABLE = "NOT_EVALUABLE"
    UNVERIFIABLE = "UNVERIFIABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class UncertaintyState(StrEnum):
    """Explicit certainty/evidence limitation state for deterministic classification."""

    DETERMINED = "determined"
    PROVISIONAL_UNVERIFIED = "provisional_unverified"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNSUPPORTED_SCHEMA = "unsupported_schema"


class TaxonomyCategorySpec(BaseModel):
    """Complete deterministic specification for one error taxonomy category."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    category: ErrorCategory
    rule_id: str = Field(min_length=1)
    rule_version: str = "1.0.0"
    granularity: ErrorGranularity
    description: str = Field(min_length=1)
    classification_rule: str = Field(min_length=1)
    required_evidence: tuple[str, ...]
    applicability_conditions: str = Field(min_length=1)
    non_evaluable_cases: str = Field(min_length=1)
    related_metrics: tuple[str, ...]
    potential_overlaps: tuple[ErrorCategory, ...] = ()
    verification_requirements: str = Field(min_length=1)
    classification_support: ClassificationSupportStatus


ERROR_TAXONOMY_REGISTRY: dict[ErrorCategory, TaxonomyCategorySpec] = {
    ErrorCategory.ENTITY_OMISSION: TaxonomyCategorySpec(
        category=ErrorCategory.ENTITY_OMISSION,
        rule_id="R5_ERR_ENT_OMISSION",
        granularity=ErrorGranularity.ENTITY,
        description="An eligible, confirmed Gold entity lacks a corresponding predicted entity.",
        classification_rule=(
            "Parsed GraphIR exists, Gold record is available, Gold entity status is confirmed, "
            "and entity remains unmatched after structural, type-independent, and diagnostic "
            "boundary correspondence checks."
        ),
        required_evidence=("parsed_graph", "confirmed_gold_entity", "entity_alignment"),
        applicability_conditions="Gold record available and prediction parse_success is True.",
        non_evaluable_cases=(
            "Failed generation/parse/missing prediction, or Gold record/entity marked "
            "unavailable, not_applicable, pending, or disputed."
        ),
        related_metrics=("entity_full_f1_v1", "entity_span_exact_f1_v1", "entity_exact_match"),
        potential_overlaps=(
            ErrorCategory.ENTITY_TYPE_ERROR,
            ErrorCategory.ENTITY_BOUNDARY_ERROR,
        ),
        verification_requirements=(
            "Deterministic omission from complete Gold; human review needed if partial scope."
        ),
        classification_support=ClassificationSupportStatus.AUTOMATIC_SUPPORTED,
    ),
    ErrorCategory.ENTITY_HALLUCINATION: TaxonomyCategorySpec(
        category=ErrorCategory.ENTITY_HALLUCINATION,
        rule_id="R5_ERR_ENT_HALLUCINATION",
        granularity=ErrorGranularity.ENTITY,
        description=(
            "A predicted entity is unsupported under complete Gold annotations "
            "(provisional automatic diagnostic)."
        ),
        classification_rule=(
            "Parsed GraphIR exists, Gold record has complete/adjudicated scope, and predicted "
            "entity remains unmatched after structural, type, and diagnostic boundary alignment."
        ),
        required_evidence=("parsed_graph", "complete_gold_scope", "entity_alignment"),
        applicability_conditions="Complete or adjudicated Gold record and parsed GraphIR.",
        non_evaluable_cases=(
            "Partial or unavailable Gold scope (marked UNVERIFIABLE instead of confirmed "
            "hallucination)."
        ),
        related_metrics=("entity_full_f1_v1", "entity_duplicate_rate_v1"),
        potential_overlaps=(
            ErrorCategory.ENTITY_TYPE_ERROR,
            ErrorCategory.ENTITY_BOUNDARY_ERROR,
            ErrorCategory.UNSUPPORTED_INFERENCE,
        ),
        verification_requirements=(
            "Unmatched against Gold is provisional; independent human verification required to "
            "confirm clinical hallucination."
        ),
        classification_support=ClassificationSupportStatus.AUTOMATIC_SUPPORTED,
    ),
    ErrorCategory.ENTITY_BOUNDARY_ERROR: TaxonomyCategorySpec(
        category=ErrorCategory.ENTITY_BOUNDARY_ERROR,
        rule_id="R5_ERR_ENT_BOUNDARY",
        granularity=ErrorGranularity.ENTITY,
        description=(
            "A corresponding Gold/prediction mention pair disagrees on source character span."
        ),
        classification_rule=(
            "Same-document entity pair aligned by surface/canonical anchor or diagnostic 1-to-1 "
            "same-type text overlap has differing non-empty [start, end) spans."
        ),
        required_evidence=("gold_span", "predicted_span", "anchor_or_diagnostic_correspondence"),
        applicability_conditions="Both Gold and predicted entities carry valid half-open spans.",
        non_evaluable_cases="Predicted entity lacks provenance span (not labeled boundary error).",
        related_metrics=("entity_span_exact_f1_v1", "entity_full_f1_v1"),
        potential_overlaps=(
            ErrorCategory.ENTITY_OMISSION,
            ErrorCategory.ENTITY_HALLUCINATION,
            ErrorCategory.EVIDENCE_ERROR,
        ),
        verification_requirements="Span offsets verified deterministically against Gold span.",
        classification_support=ClassificationSupportStatus.AUTOMATIC_SUPPORTED,
    ),
    ErrorCategory.ENTITY_TYPE_ERROR: TaxonomyCategorySpec(
        category=ErrorCategory.ENTITY_TYPE_ERROR,
        rule_id="R5_ERR_ENT_TYPE",
        granularity=ErrorGranularity.ENTITY,
        description="A type-independently aligned entity pair disagrees on ontology entity type.",
        classification_rule=(
            "Accepted type-independent alignment pairs Gold and predicted entities with unequal "
            "entity types; deduplicated so one incident does not spawn omission+hallucination."
        ),
        required_evidence=("type_alignment_pair", "gold_entity_type", "prediction_entity_type"),
        applicability_conditions="Parsed GraphIR and type-independent anchor alignment match.",
        non_evaluable_cases="Unaligned entities with no shared span/surface/canonical anchor.",
        related_metrics=("entity_type_accuracy_v1", "entity_full_f1_v1"),
        potential_overlaps=(ErrorCategory.ENTITY_OMISSION, ErrorCategory.ENTITY_HALLUCINATION),
        verification_requirements="Deterministic mismatch on aligned anchor.",
        classification_support=ClassificationSupportStatus.AUTOMATIC_SUPPORTED,
    ),
    ErrorCategory.RELATION_OMISSION: TaxonomyCategorySpec(
        category=ErrorCategory.RELATION_OMISSION,
        rule_id="R5_ERR_REL_OMISSION",
        granularity=ErrorGranularity.RELATION,
        description="A confirmed Gold directed relation is absent from parsed GraphIR.",
        classification_rule=(
            "Gold relation is confirmed and remains unmatched after exact directed, endpoint-only "
            "type-error, and reversed-direction relation matching."
        ),
        required_evidence=("parsed_graph", "confirmed_gold_relation", "relation_alignment"),
        applicability_conditions="Gold record available and parsed GraphIR exists.",
        non_evaluable_cases="Failed inference or unavailable Gold relation annotation.",
        related_metrics=("relation_full_f1_v1", "relation_exact_match"),
        potential_overlaps=(
            ErrorCategory.RELATION_TYPE_ERROR,
            ErrorCategory.RELATION_DIRECTION_ERROR,
            ErrorCategory.ENTITY_OMISSION,
        ),
        verification_requirements="Deterministic omission against confirmed Gold relations.",
        classification_support=ClassificationSupportStatus.AUTOMATIC_SUPPORTED,
    ),
    ErrorCategory.RELATION_HALLUCINATION: TaxonomyCategorySpec(
        category=ErrorCategory.RELATION_HALLUCINATION,
        rule_id="R5_ERR_REL_HALLUCINATION",
        granularity=ErrorGranularity.RELATION,
        description=(
            "A predicted directed relation is unsupported under complete Gold annotations."
        ),
        classification_rule=(
            "Predicted relation remains unmatched against complete Gold after type-error and "
            "reversed-direction relation checks."
        ),
        required_evidence=("parsed_graph", "complete_gold_scope", "relation_alignment"),
        applicability_conditions="Complete or adjudicated Gold record and parsed GraphIR.",
        non_evaluable_cases="Partial or unavailable Gold relation annotation scope.",
        related_metrics=("relation_full_f1_v1", "relation_duplicate_rate_v1"),
        potential_overlaps=(
            ErrorCategory.RELATION_TYPE_ERROR,
            ErrorCategory.RELATION_DIRECTION_ERROR,
            ErrorCategory.UNSUPPORTED_INFERENCE,
        ),
        verification_requirements="Provisional automatic diagnostic requiring human review.",
        classification_support=ClassificationSupportStatus.AUTOMATIC_SUPPORTED,
    ),
    ErrorCategory.RELATION_TYPE_ERROR: TaxonomyCategorySpec(
        category=ErrorCategory.RELATION_TYPE_ERROR,
        rule_id="R5_ERR_REL_TYPE",
        granularity=ErrorGranularity.RELATION,
        description="Predicted directed endpoints align with Gold endpoints, but labels differ.",
        classification_rule=(
            "Endpoint alignment maps source->source and target->target in identical direction, "
            "and Gold relation_type != predicted relation label."
        ),
        required_evidence=("aligned_endpoints", "gold_relation_type", "prediction_relation_type"),
        applicability_conditions="Both relation endpoints aligned under entity_alignment.",
        non_evaluable_cases="Unaligned endpoints or reversed edge direction.",
        related_metrics=("relation_type_f1_v1", "relation_endpoint_f1_v1", "relation_full_f1_v1"),
        potential_overlaps=(ErrorCategory.RELATION_OMISSION, ErrorCategory.RELATION_HALLUCINATION),
        verification_requirements="Deterministic label comparison on aligned directed endpoints.",
        classification_support=ClassificationSupportStatus.AUTOMATIC_SUPPORTED,
    ),
    ErrorCategory.RELATION_DIRECTION_ERROR: TaxonomyCategorySpec(
        category=ErrorCategory.RELATION_DIRECTION_ERROR,
        rule_id="R5_ERR_REL_DIRECTION",
        granularity=ErrorGranularity.RELATION,
        description="Predicted relation connects the aligned Gold endpoints in reversed direction.",
        classification_rule=(
            "Predicted (u, r, v) maps via entity_alignment to (Gold_target, r, Gold_source) "
            "while forward (Gold_source, r, Gold_target) is absent."
        ),
        required_evidence=("entity_alignment", "gold_directed_edge", "reversed_predicted_edge"),
        applicability_conditions="Both endpoints aligned to Gold entities.",
        non_evaluable_cases="Endpoint entities unaligned.",
        related_metrics=("relation_direction_error_rate_v1", "relation_full_f1_v1"),
        potential_overlaps=(ErrorCategory.RELATION_OMISSION, ErrorCategory.RELATION_HALLUCINATION),
        verification_requirements="Deterministic edge orientation comparison.",
        classification_support=ClassificationSupportStatus.AUTOMATIC_SUPPORTED,
    ),
    ErrorCategory.ONTOLOGY_MAPPING_ERROR: TaxonomyCategorySpec(
        category=ErrorCategory.ONTOLOGY_MAPPING_ERROR,
        rule_id="R5_ERR_CONCEPT_MAP",
        granularity=ErrorGranularity.CONCEPT,
        description=(
            "Concept-independent entity pair disagrees on exact case-sensitive concept ID, "
            "or prediction omits a confirmed Gold concept mapping."
        ),
        classification_rule=(
            "Using Tier-4-disabled concept_alignment, Gold entity has mapped/adjudicated "
            "concept_id and predicted entity either omits concept_id or has non-identical ID."
        ),
        required_evidence=(
            "concept_alignment_pair",
            "confirmed_gold_concept_mapping",
            "predicted_concept_id",
        ),
        applicability_conditions=(
            "Gold concept status is mapped or adjudicated with non-empty concept_id."
        ),
        non_evaluable_cases=(
            "Gold concept status is uncertain, disputed, unavailable, or no_mapping."
        ),
        related_metrics=(
            "concept_id_exact_accuracy_v1",
            "concept_mapping_precision_v1",
            "concept_mapping_recall_v1",
            "entity_concept_id_f1_v1",
        ),
        potential_overlaps=(ErrorCategory.ENTITY_OMISSION,),
        verification_requirements="Exact character-level concept ID identity check.",
        classification_support=ClassificationSupportStatus.AUTOMATIC_SUPPORTED,
    ),
    ErrorCategory.NEGATION_ERROR: TaxonomyCategorySpec(
        category=ErrorCategory.NEGATION_ERROR,
        rule_id="R5_ERR_CTX_NEGATION",
        granularity=ErrorGranularity.CONTEXT,
        description="Aligned Gold/prediction relation disagrees on boolean negation state.",
        classification_rule=(
            "Aligned relation has Gold negation in {'negated', 'affirmed'} and predicted "
            "relation.negated disagrees with Gold polarity."
        ),
        required_evidence=("relation_alignment_pair", "gold_negation", "prediction_negated"),
        applicability_conditions="Aligned relation with confirmed Gold negation status.",
        non_evaluable_cases="Gold negation unknown, unavailable, or not_applicable.",
        related_metrics=("negation_exact_accuracy_v1", "graph_exact_match_v1"),
        potential_overlaps=(ErrorCategory.RELATION_OMISSION,),
        verification_requirements="Deterministic boolean comparison.",
        classification_support=ClassificationSupportStatus.AUTOMATIC_SUPPORTED,
    ),
    ErrorCategory.UNCERTAINTY_ERROR: TaxonomyCategorySpec(
        category=ErrorCategory.UNCERTAINTY_ERROR,
        rule_id="R5_ERR_CTX_UNCERTAINTY",
        granularity=ErrorGranularity.CONTEXT,
        description=("Disagreement on clinical assertion certainty (certain vs uncertain/hedged)."),
        classification_rule=(
            "Requires typed certainty field on both Gold and prediction schemas; automatically "
            "reported as NOT_EVALUABLE under current GraphIR unless typed diagnostics exist."
        ),
        required_evidence=("aligned_assertion", "gold_certainty", "typed_prediction_certainty"),
        applicability_conditions="Typed prediction certainty and confirmed Gold certainty.",
        non_evaluable_cases="Current production GraphIR does not expose typed certainty.",
        related_metrics=("certainty_exact_accuracy_v1", "context_complete_f1_v1"),
        potential_overlaps=(ErrorCategory.NEGATION_ERROR,),
        verification_requirements="Schema upgrade or explicit validated diagnostic annotations.",
        classification_support=ClassificationSupportStatus.NOT_EVALUABLE_CURRENT_SCHEMA,
    ),
    ErrorCategory.TEMPORALITY_ERROR: TaxonomyCategorySpec(
        category=ErrorCategory.TEMPORALITY_ERROR,
        rule_id="R5_ERR_CTX_TEMPORALITY",
        granularity=ErrorGranularity.CONTEXT,
        description="Aligned Gold/prediction relation disagrees on normalized temporal category.",
        classification_rule=(
            "Aligned relation has confirmed Gold temporality and normalized predicted temporal "
            "string disagrees."
        ),
        required_evidence=("relation_alignment_pair", "gold_temporality", "prediction_temporal"),
        applicability_conditions="Aligned relation with confirmed Gold temporality.",
        non_evaluable_cases=(
            "Gold temporality unknown/unavailable/not_applicable, or free-text date intervals."
        ),
        related_metrics=("temporality_exact_accuracy_v1", "graph_exact_match_v1"),
        potential_overlaps=(ErrorCategory.RELATION_OMISSION,),
        verification_requirements="Deterministic normalized temporal label comparison.",
        classification_support=ClassificationSupportStatus.AUTOMATIC_SUPPORTED,
    ),
    ErrorCategory.EXPERIENCER_ERROR: TaxonomyCategorySpec(
        category=ErrorCategory.EXPERIENCER_ERROR,
        rule_id="R5_ERR_CTX_EXPERIENCER",
        granularity=ErrorGranularity.CONTEXT,
        description="Disagreement on clinical experiencer (patient vs family/other).",
        classification_rule=(
            "Requires typed experiencer field on both Gold and prediction schemas; reported as "
            "NOT_EVALUABLE under current GraphIR without guessing from free text."
        ),
        required_evidence=(
            "aligned_assertion",
            "gold_experiencer",
            "typed_prediction_experiencer",
        ),
        applicability_conditions="Typed prediction experiencer and confirmed Gold experiencer.",
        non_evaluable_cases="Current production GraphIR does not expose typed experiencer.",
        related_metrics=("experiencer_exact_accuracy_v1", "context_complete_f1_v1"),
        potential_overlaps=(),
        verification_requirements="Schema upgrade or explicit validated diagnostic annotations.",
        classification_support=ClassificationSupportStatus.NOT_EVALUABLE_CURRENT_SCHEMA,
    ),
    ErrorCategory.EVIDENCE_ERROR: TaxonomyCategorySpec(
        category=ErrorCategory.EVIDENCE_ERROR,
        rule_id="R5_ERR_GROUNDING",
        granularity=ErrorGranularity.EVIDENCE,
        description=(
            "Prediction violates approved Gold evidence grounding (document, sentence, or span) "
            "or asserts invalid provenance (mismatched source document ID or out-of-bounds span)."
        ),
        classification_rule=(
            "Classified deterministically when an aligned prediction mismatches approved Gold "
            "evidence (missing span, wrong document, wrong sentence, wrong offsets) OR when an "
            "unmatched prediction's provenance references an incompatible document ID or out-of-"
            "bounds span against available source text."
        ),
        required_evidence=("prediction_provenance", "approved_gold_evidence_or_source_bounds"),
        applicability_conditions=(
            "Verified Gold evidence exists for aligned targets, or source document/bounds checks "
            "establish a provenance violation."
        ),
        non_evaluable_cases="Gold evidence absent/unapproved when no provenance violation occurs.",
        related_metrics=("evidence_span_exact_f1_v1", "evidence_attribution_accuracy_v1"),
        potential_overlaps=(
            ErrorCategory.ENTITY_BOUNDARY_ERROR,
            ErrorCategory.UNSUPPORTED_INFERENCE,
        ),
        verification_requirements="Exact offset and document/sentence ID match without imputation.",
        classification_support=ClassificationSupportStatus.AUTOMATIC_SUPPORTED,
    ),
    ErrorCategory.UNSUPPORTED_INFERENCE: TaxonomyCategorySpec(
        category=ErrorCategory.UNSUPPORTED_INFERENCE,
        rule_id="R5_ERR_UNSUPPORTED_INF",
        granularity=ErrorGranularity.SAMPLE,
        description=(
            "Clinical claim unsupported or contradicted by clinical chart narrative; requires "
            "human clinical verification and is never auto-confirmed by lexical/provenance "
            "heuristics."
        ),
        classification_rule=(
            "Not automatically confirmed from Gold-relative diffs or provenance mismatches alone. "
            "Requires manual verification (`MANUAL_VERIFICATION_REQUIRED`)."
        ),
        required_evidence=("human_clinical_review", "source_document_narrative"),
        applicability_conditions="Human chart-level clinical verification workflow.",
        non_evaluable_cases=(
            "All automatic-only evaluations without human chart review are marked non-evaluable "
            "or manual-verification-required rather than confirming clinical hallucination."
        ),
        related_metrics=("evidence_attribution_accuracy_v1", "entity_full_f1_v1"),
        potential_overlaps=(
            ErrorCategory.ENTITY_HALLUCINATION,
            ErrorCategory.RELATION_HALLUCINATION,
            ErrorCategory.EVIDENCE_ERROR,
        ),
        verification_requirements="Mandatory human clinical review.",
        classification_support=ClassificationSupportStatus.MANUAL_VERIFICATION_REQUIRED,
    ),
    ErrorCategory.FORMAT_SCHEMA_ERROR: TaxonomyCategorySpec(
        category=ErrorCategory.FORMAT_SCHEMA_ERROR,
        rule_id="R5_ERR_FORMAT_SCHEMA",
        granularity=ErrorGranularity.OPERATIONAL,
        description="Model generated output that failed JSON parsing or GraphIR schema validation.",
        classification_rule=(
            "Prediction outcome is MALFORMED_JSON or SCHEMA_FAILURE (never conflated with "
            "GENERATION_FAILURE or MISSING_PREDICTION)."
        ),
        required_evidence=("prediction_outcome", "parse_success_false"),
        applicability_conditions="All expected evaluation samples.",
        non_evaluable_cases="None (operational failure recorded regardless of Gold availability).",
        related_metrics=("parse_success_rate", "macro_f1_strict_v1"),
        potential_overlaps=(ErrorCategory.GENERATION_FAILURE,),
        verification_requirements="Deterministic parser/schema status check.",
        classification_support=ClassificationSupportStatus.AUTOMATIC_SUPPORTED,
    ),
    ErrorCategory.GENERATION_FAILURE: TaxonomyCategorySpec(
        category=ErrorCategory.GENERATION_FAILURE,
        rule_id="R5_ERR_GEN_FAIL",
        granularity=ErrorGranularity.OPERATIONAL,
        description="Inference attempt failed to complete or timed out prior to output parsing.",
        classification_rule="Prediction outcome is GENERATION_ERROR (generation_success=False).",
        required_evidence=("prediction_outcome", "generation_success_false"),
        applicability_conditions="All expected evaluation samples.",
        non_evaluable_cases="None (operational failure recorded regardless of Gold availability).",
        related_metrics=("generation_success_rate", "macro_f1_strict_v1"),
        potential_overlaps=(ErrorCategory.MISSING_PREDICTION,),
        verification_requirements="Deterministic operational outcome status.",
        classification_support=ClassificationSupportStatus.AUTOMATIC_SUPPORTED,
    ),
    ErrorCategory.MISSING_PREDICTION: TaxonomyCategorySpec(
        category=ErrorCategory.MISSING_PREDICTION,
        rule_id="R5_ERR_MISSING_PRED",
        granularity=ErrorGranularity.OPERATIONAL,
        description="Expected sample ID has no prediction row in the evaluated artifact.",
        classification_rule="Prediction outcome is MISSING_PREDICTION.",
        required_evidence=("expected_sample_id", "omitted_prediction_row"),
        applicability_conditions="All expected evaluation samples.",
        non_evaluable_cases="None.",
        related_metrics=("incomplete_run_rate", "generation_success_rate", "macro_f1_strict_v1"),
        potential_overlaps=(ErrorCategory.GENERATION_FAILURE,),
        verification_requirements="Deterministic expected-vs-received sample ID set check.",
        classification_support=ClassificationSupportStatus.AUTOMATIC_SUPPORTED,
    ),
    ErrorCategory.ONTOLOGY_CONSTRAINT_VIOLATION: TaxonomyCategorySpec(
        category=ErrorCategory.ONTOLOGY_CONSTRAINT_VIOLATION,
        rule_id="R5_ERR_ONTOLOGY_VIOL",
        granularity=ErrorGranularity.OPERATIONAL,
        description="Parsed GraphIR violated ontology node, relation domain/range, or type rules.",
        classification_rule=(
            "Prediction outcome is ONTOLOGY_INVALID (parse_success=True, ontology_valid=False). "
            "Semantic extraction errors are still inspected separately when Gold is available."
        ),
        required_evidence=("parsed_graph", "ontology_validator_result"),
        applicability_conditions="All parsed predictions.",
        non_evaluable_cases="Unparsed predictions.",
        related_metrics=(
            "ontology_valid_rate_v1",
            "ontology_valid_given_parse_v1",
            "domain_range_valid_rate_v1",
            "unknown_type_rate_v1",
        ),
        potential_overlaps=(ErrorCategory.ENTITY_TYPE_ERROR, ErrorCategory.RELATION_TYPE_ERROR),
        verification_requirements="Deterministic OntologyValidator check.",
        classification_support=ClassificationSupportStatus.AUTOMATIC_SUPPORTED,
    ),
}


class DetailedErrorRecord(BaseModel):
    """Typed, standardized, PHI-safe error record for R5-05-05 analysis."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Error identity
    error_id: str = Field(min_length=1)
    taxonomy_id: Literal["r5_05_error_taxonomy_v1"] = R5_ERROR_TAXONOMY_ID
    taxonomy_version: Literal["1.0.0"] = R5_ERROR_TAXONOMY_VERSION
    primary_category: ErrorCategory
    secondary_categories: list[ErrorCategory] = Field(default_factory=list)
    diagnostic_tags: list[str] = Field(default_factory=list)
    granularity: ErrorGranularity
    rule_id: str = Field(min_length=1)
    rule_version: str = "1.0.0"
    reason_code: str = Field(min_length=1)

    # Evaluation identity
    run_id: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    split: Literal["train", "validation", "test"]
    eligibility: str = Field(min_length=1)
    sample_id: str = Field(min_length=1)
    source_document_id: str = Field(min_length=1)
    parent_lineage_id: str | None = None
    model_name: str = Field(min_length=1)
    model_revision: str | None = None
    prompt_version: str | None = None
    configuration_reference: str | None = None
    scenario: str | None = None
    stratum: str | None = None

    # Error evidence (safe identifiers and structured diffs only; no full clinical text/PHI)
    gold_annotation_id: str | None = None
    prediction_item_id: str | None = None
    gold_item_type: str | None = None
    prediction_item_type: str | None = None
    alignment_reference: str | None = None
    affected_metrics: list[str] = Field(default_factory=list)
    discrepancy_evidence: dict[str, Any] = Field(default_factory=dict)
    applicability_status: ApplicabilityState = ApplicabilityState.APPLICABLE

    # Classification provenance
    classification_origin: ClassificationOrigin = ClassificationOrigin.AUTOMATIC_DETERMINISTIC
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED
    classification_reason: str = Field(min_length=1)
    uncertainty_state: UncertaintyState = UncertaintyState.DETERMINED
    is_confirmed_error: bool = Field(
        default=True,
        description=(
            "True iff a discrepancy is deterministically established against applicable evaluation "
            "evidence; distinct from human clinical verification (`verification_status`)."
        ),
    )


class UnavailableDimensionSummary(BaseModel):
    """Explicit report of categories/dimensions not evaluable on the analyzed population."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    category: ErrorCategory
    affected_sample_count: int = Field(ge=0)
    unavailable_item_count: int = Field(ge=0)
    applicability_status: ApplicabilityState
    reason: str = Field(min_length=1)
    schema_limitation: bool = False


class SampleAnalysisSummary(BaseModel):
    """Per-sample deterministic incident summary linked to R5-05-04 sample evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1)
    source_document_id: str = Field(min_length=1)
    parent_lineage_id: str | None = None
    outcome: str = Field(min_length=1)
    gold_available: bool
    graph_inspected: bool = False
    semantic_analysis_applicable: bool = False
    provenance_checks_applicable: bool = False
    gold_evidence_comparison_applicable: bool = False
    scenario: str | None = None
    stratum: str | None = None
    unique_incident_count: int = Field(ge=0)
    confirmed_incident_count: int = Field(ge=0)
    unverifiable_incident_count: int = Field(ge=0)
    category_assignment_count: int = Field(ge=0)
    confirmed_assignment_count: int = Field(default=0, ge=0)
    unverifiable_assignment_count: int = Field(default=0, ge=0)
    categories_observed: list[ErrorCategory] = Field(default_factory=list)
    applicable_categories: list[ErrorCategory] = Field(default_factory=list)
    unavailable_categories: list[ErrorCategory] = Field(default_factory=list)
    not_applicable_categories: list[ErrorCategory] = Field(default_factory=list)
    category_support_item_counts: dict[str, int] = Field(default_factory=dict)
    confirmed_gold_entity_type_counts: dict[str, int] = Field(default_factory=dict)
    observed_pred_entity_type_counts: dict[str, int] = Field(default_factory=dict)
    confirmed_gold_relation_type_counts: dict[str, int] = Field(default_factory=dict)
    observed_pred_relation_type_counts: dict[str, int] = Field(default_factory=dict)
    has_operational_failure: bool = False
    has_semantic_error: bool = False
    unverifiable_item_count: int = Field(ge=0)


class ErrorAnalysisReport(BaseModel):
    """Complete immutable R5-05-05 error analysis report for one run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    taxonomy_id: Literal["r5_05_error_taxonomy_v1"] = R5_ERROR_TAXONOMY_ID
    taxonomy_version: Literal["1.0.0"] = R5_ERROR_TAXONOMY_VERSION
    analysis_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    split: Literal["train", "validation", "test"]
    eligibility: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    model_revision: str | None = None
    prompt_version: str | None = None
    configuration_reference: str | None = None
    scenario: str | None = None
    stratum: str | None = None
    total_analyzed_samples: int = Field(ge=0)
    applicable_samples: int = Field(ge=0)
    unavailable_gold_samples: int = Field(ge=0)
    parsed_applicable_samples: int = Field(ge=0)
    operational_failure_samples: int = Field(ge=0)
    samples_with_errors: int = Field(ge=0)
    unique_incident_count: int = Field(ge=0)
    confirmed_incident_count: int = Field(default=0, ge=0)
    unverifiable_incident_count: int = Field(default=0, ge=0)
    category_assignment_count: int = Field(ge=0)
    confirmed_assignment_count: int = Field(default=0, ge=0)
    unverifiable_assignment_count: int = Field(default=0, ge=0)
    errors: list[DetailedErrorRecord] = Field(default_factory=list)
    unavailable_dimensions: list[UnavailableDimensionSummary] = Field(default_factory=list)
    sample_summaries: list[SampleAnalysisSummary] = Field(default_factory=list)
    provenance_notes: list[str] = Field(default_factory=list)


__all__ = [
    "ApplicabilityState",
    "ClassificationOrigin",
    "ClassificationSupportStatus",
    "DetailedErrorRecord",
    "ERROR_TAXONOMY_REGISTRY",
    "ErrorAnalysisReport",
    "ErrorCategory",
    "ErrorGranularity",
    "R5_ERROR_TAXONOMY_ID",
    "R5_ERROR_TAXONOMY_VERSION",
    "SampleAnalysisSummary",
    "TaxonomyCategorySpec",
    "UncertaintyState",
    "UnavailableDimensionSummary",
    "VerificationStatus",
]
