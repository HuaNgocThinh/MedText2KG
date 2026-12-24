"""Deterministic validation for the R5-05-03 Gold data contract.

This validator is intentionally separate from both production GraphIR validation
and scientific metric computation. It validates annotation records and returns
safe, structured diagnostics without including source text in messages.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from medtext2kg.evaluation.gold_contract import (
    GOLD_CONTRACT_ID,
    GOLD_CONTRACT_V2_ID,
    GOLD_CONTRACT_V2_VERSION,
    GOLD_CONTRACT_VERSION,
    AnnotationProvenance,
    ClinicalContext,
    ConceptMapping,
    ConceptMappingV2,
    EvidenceAnnotation,
    GoldDataset,
    GoldDatasetV2,
    GoldEntity,
    GoldRecord,
    GoldRecordV2,
    GoldRelation,
    SentenceBoundary,
    SourceDocument,
    TextSpan,
)
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.ontology.models import Ontology

GoldContractDataset = GoldDataset | GoldDatasetV2
GoldContractRecord = GoldRecord | GoldRecordV2


class GoldValidationSeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"


class GoldValidationError(BaseModel):
    """One stable, safe validation diagnostic."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    severity: GoldValidationSeverity = GoldValidationSeverity.ERROR
    location: str | None = None
    sample_id: str | None = None
    source_document_id: str | None = None
    annotation_id: str | None = None
    entity_id: str | None = None
    relation_id: str | None = None
    evidence_id: str | None = None
    field: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class GoldValidationResult(BaseModel):
    """Aggregate result; all detectable diagnostics are returned in stable order."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    errors: list[GoldValidationError] = Field(default_factory=list)
    warnings: list[GoldValidationError] = Field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Compatibility spelling used by the production validators."""

        return self.valid

    @classmethod
    def from_diagnostics(cls, diagnostics: list[GoldValidationError]) -> "GoldValidationResult":
        errors = [item for item in diagnostics if item.severity == GoldValidationSeverity.ERROR]
        warnings = [item for item in diagnostics if item.severity == GoldValidationSeverity.WARNING]
        return cls(valid=not errors, errors=errors, warnings=warnings)


# Stable codes are public API for repair and annotation tooling.
SCHEMA_VALIDATION_ERROR = "SCHEMA_VALIDATION_ERROR"
UNSUPPORTED_CONTRACT_ID = "UNSUPPORTED_CONTRACT_ID"
UNSUPPORTED_CONTRACT_VERSION = "UNSUPPORTED_CONTRACT_VERSION"
DUPLICATE_SAMPLE_ID = "DUPLICATE_SAMPLE_ID"
RECORD_NOT_IN_DATASET = "RECORD_NOT_IN_DATASET"
RECORD_ARGUMENT_MISMATCH = "RECORD_ARGUMENT_MISMATCH"
INCONSISTENT_DATASET_IDENTITY = "INCONSISTENT_DATASET_IDENTITY"
INCONSISTENT_RECORD_ELIGIBILITY = "INCONSISTENT_RECORD_ELIGIBILITY"
TRAINING_DATA_NOT_GOLD = "TRAINING_DATA_NOT_GOLD"
UNAPPROVED_FINAL_GOLD = "UNAPPROVED_FINAL_GOLD"
MACHINE_GENERATED_NOT_GOLD = "MACHINE_GENERATED_NOT_GOLD"
GOLD_INDEPENDENCE_NOT_ESTABLISHED = "GOLD_INDEPENDENCE_NOT_ESTABLISHED"
CONFLICTING_SOURCE_DOCUMENT = "CONFLICTING_SOURCE_DOCUMENT"
INVALID_LINEAGE = "INVALID_LINEAGE"
SOURCE_CHECKSUM_MISMATCH = "SOURCE_CHECKSUM_MISMATCH"
SOURCE_TEXT_UNAVAILABLE = "SOURCE_TEXT_UNAVAILABLE"
DUPLICATE_SENTENCE_ID = "DUPLICATE_SENTENCE_ID"
NEGATIVE_OFFSET = "NEGATIVE_OFFSET"
REVERSED_OFFSET = "REVERSED_OFFSET"
EMPTY_SPAN = "EMPTY_SPAN"
OFFSET_OUT_OF_RANGE = "OFFSET_OUT_OF_RANGE"
SPAN_TEXT_MISMATCH = "SPAN_TEXT_MISMATCH"
INVALID_SENTENCE_REFERENCE = "INVALID_SENTENCE_REFERENCE"
SPAN_OUTSIDE_SENTENCE = "SPAN_OUTSIDE_SENTENCE"
DUPLICATE_ENTITY_ID = "DUPLICATE_ENTITY_ID"
LINEAGE_PARENT_NOT_FOUND = "LINEAGE_PARENT_NOT_FOUND"
OVERLAPPING_ENTITY_SPAN = "OVERLAPPING_ENTITY_SPAN"
DUPLICATE_RELATION_ID = "DUPLICATE_RELATION_ID"
DUPLICATE_EVIDENCE_ID = "DUPLICATE_EVIDENCE_ID"
SOURCE_DOCUMENT_MISMATCH = "SOURCE_DOCUMENT_MISMATCH"
MISSING_ANNOTATION_PROVENANCE = "MISSING_ANNOTATION_PROVENANCE"
INVALID_ADJUDICATION = "INVALID_ADJUDICATION"
REJECTED_ANNOTATION = "REJECTED_ANNOTATION"
INVALID_ENTITY_TYPE = "INVALID_ENTITY_TYPE"
INVALID_RELATION_TYPE = "INVALID_RELATION_TYPE"
INVALID_RELATION_ENDPOINT = "INVALID_RELATION_ENDPOINT"
INVALID_RELATION_DOMAIN = "INVALID_RELATION_DOMAIN"
INVALID_RELATION_RANGE = "INVALID_RELATION_RANGE"
DUPLICATE_SEMANTIC_RELATION = "DUPLICATE_SEMANTIC_RELATION"
INVALID_CONCEPT_ID = "INVALID_CONCEPT_ID"
CONCEPT_ID_SEMANTICALLY_UNVERIFIED = "CONCEPT_ID_SEMANTICALLY_UNVERIFIED"
INVALID_CONCEPT_STATUS = "INVALID_CONCEPT_STATUS"
MISSING_CONCEPT_MAPPING_STATUS = "MISSING_CONCEPT_MAPPING_STATUS"
INVALID_CONTEXT = "INVALID_CONTEXT"
CONTRADICTORY_ANNOTATION_STATUS = "CONTRADICTORY_ANNOTATION_STATUS"
INVALID_EVIDENCE_REFERENCE = "INVALID_EVIDENCE_REFERENCE"
EVIDENCE_TARGET_MISMATCH = "EVIDENCE_TARGET_MISMATCH"
EVIDENCE_WRONG_DOCUMENT = "EVIDENCE_WRONG_DOCUMENT"

_CONCEPT_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]*$")


class GoldDatasetValidator:
    """Validate Gold records without changing them or calculating metrics."""

    def __init__(
        self,
        ontology: Ontology | None = None,
        *,
        concept_id_validator: Callable[[str, str, str], bool] | None = None,
    ) -> None:
        self.ontology = ontology or load_ontology()
        self.concept_id_validator = concept_id_validator
        self._entity_types = {item.name for item in self.ontology.entity_types}
        self._relations = {item.name: item for item in self.ontology.relation_types}

    @staticmethod
    def _parse_dataset_mapping(payload: Mapping[str, Any]) -> GoldContractDataset | None:
        contract_id = payload.get("contract_id")
        contract_version = payload.get("contract_version")
        if contract_id == GOLD_CONTRACT_ID:
            # Keep v1's historical parse/diagnostic behavior: the model parses
            # the envelope, then identity validation reports an unsupported v1
            # version alongside any other schema diagnostics.
            return GoldDataset.model_validate(payload)
        if contract_id == GOLD_CONTRACT_V2_ID and contract_version == GOLD_CONTRACT_V2_VERSION:
            return GoldDatasetV2.model_validate(payload)
        if contract_id is None:
            return GoldDataset.model_validate(payload)
        return None

    @staticmethod
    def _unsupported_contract_result(
        contract_id: Any,
        contract_version: Any,
    ) -> GoldValidationResult:
        diagnostics: list[GoldValidationError] = []
        supported_versions = {
            GOLD_CONTRACT_ID: GOLD_CONTRACT_VERSION,
            GOLD_CONTRACT_V2_ID: GOLD_CONTRACT_V2_VERSION,
        }
        if contract_id not in supported_versions:
            diagnostics.append(
                GoldValidationError(
                    code=UNSUPPORTED_CONTRACT_ID,
                    message="contract_id is not supported by this validator.",
                    location="contract_id",
                    field="contract_id",
                )
            )
        expected_version = supported_versions.get(contract_id)
        if expected_version is not None and contract_version != expected_version:
            diagnostics.append(
                GoldValidationError(
                    code=UNSUPPORTED_CONTRACT_VERSION,
                    message="contract_version is not supported for this contract_id.",
                    location="contract_version",
                    field="contract_version",
                    details={"supported": expected_version},
                )
            )
        return GoldValidationResult.from_diagnostics(diagnostics)

    def validate(self, payload: GoldContractDataset | Mapping[str, Any]) -> GoldValidationResult:
        """Parse and validate a dataset payload, returning safe structured errors."""

        try:
            if isinstance(payload, GoldDatasetV2):
                dataset = payload
            elif isinstance(payload, GoldDataset):
                dataset = payload
            elif isinstance(payload, Mapping):
                dataset = self._parse_dataset_mapping(payload)
                if dataset is None:
                    return self._unsupported_contract_result(
                        payload.get("contract_id"),
                        payload.get("contract_version"),
                    )
            else:
                return GoldValidationResult.from_diagnostics(
                    [
                        GoldValidationError(
                            code=SCHEMA_VALIDATION_ERROR,
                            message="Gold dataset payload must be a contract model or object.",
                            location="$",
                        )
                    ]
                )
        except ValidationError as exc:
            diagnostics = [
                GoldValidationError(
                    code=SCHEMA_VALIDATION_ERROR,
                    message=(
                        "Gold contract schema validation failed at "
                        f"{self._safe_location(error.get('loc', ()))}: "
                        f"{error.get('type', 'invalid')}"
                    ),
                    location=self._safe_location(error.get("loc", ())),
                    details={"pydantic_error_type": error.get("type", "invalid")},
                )
                for error in exc.errors()
            ]
            return GoldValidationResult.from_diagnostics(diagnostics)

        diagnostics: list[GoldValidationError] = []
        self._validate_dataset_identity(dataset, diagnostics)
        if dataset.gold_provenance is not None:
            self._validate_provenance(
                dataset.gold_provenance,
                diagnostics,
                location="gold_provenance",
                sample_id="<dataset>",
            )
            if dataset.eligibility == "ELIGIBLE_VALIDATION" and (
                dataset.gold_provenance.independence != "independent"
                or dataset.gold_provenance.source_type == "machine_generated"
            ):
                self._error(
                    diagnostics,
                    GOLD_INDEPENDENCE_NOT_ESTABLISHED,
                    "eligible validation dataset provenance must be independent and "
                    "non-machine-generated.",
                    location="gold_provenance",
                    field="gold_provenance.independence",
                )
        seen_samples: dict[str, int] = {}
        seen_documents: dict[str, tuple[str | None, str | None]] = {}
        sample_ids = {record.sample_id for record in dataset.records}

        for record_index, record in enumerate(dataset.records):
            record_location = f"records[{record_index}]"
            if record.sample_id in seen_samples:
                self._error(
                    diagnostics,
                    DUPLICATE_SAMPLE_ID,
                    "sample_id must be unique within a Gold dataset.",
                    location=record_location,
                    sample_id=record.sample_id,
                    field="sample_id",
                    details={"first_record_index": seen_samples[record.sample_id]},
                )
            else:
                seen_samples[record.sample_id] = record_index

            self._validate_record_identity(
                dataset,
                record,
                record_location,
                diagnostics,
                seen_documents,
                sample_ids,
            )
            self._validate_record_provenance(dataset, record, record_location, diagnostics)
            self._validate_source_document(record, record_location, diagnostics)
            self._validate_annotations(dataset, record, record_location, diagnostics)

        return GoldValidationResult.from_diagnostics(diagnostics)

    def validate_record(
        self,
        record: GoldContractRecord,
        *,
        dataset: GoldContractDataset | None = None,
    ) -> GoldValidationResult:
        """Validate ``record`` without discarding a supplied dataset context.

        A dataset context is meaningful only when the requested sample belongs to
        that dataset.  The matching record is replaced in a deep copy before
        validation, so lineage, duplicate policies, source identity and dataset
        eligibility are checked against the complete context without mutating
        either caller-owned model.  A missing sample fails closed.  If the same
        sample ID exists with different content, the supplied record is still
        validated and a mismatch diagnostic is added.
        """

        if dataset is None:
            is_v2_record = isinstance(record, GoldRecordV2)
            envelope_type = GoldDatasetV2 if is_v2_record else GoldDataset
            envelope = envelope_type(
                contract_id=GOLD_CONTRACT_V2_ID if is_v2_record else GOLD_CONTRACT_ID,
                contract_version=(
                    GOLD_CONTRACT_V2_VERSION if is_v2_record else GOLD_CONTRACT_VERSION
                ),
                dataset_id="standalone_gold",
                dataset_version="1.0.0",
                split="validation",
                eligibility=record.eligibility or "INSUFFICIENT_EVIDENCE",
                records=[record.model_copy(deep=True)],
            )
            return self.validate(envelope)

        if isinstance(dataset, GoldDatasetV2) != isinstance(record, GoldRecordV2):
            return GoldValidationResult.from_diagnostics(
                [
                    GoldValidationError(
                        code=SCHEMA_VALIDATION_ERROR,
                        message=(
                            "record model version does not match the supplied Gold dataset "
                            "contract version."
                        ),
                        location="records",
                        sample_id=record.sample_id,
                        field="contract_version",
                    )
                ]
            )

        matching_indices = [
            index
            for index, candidate in enumerate(dataset.records)
            if candidate.sample_id == record.sample_id
        ]
        if not matching_indices:
            return GoldValidationResult.from_diagnostics(
                [
                    GoldValidationError(
                        code=RECORD_NOT_IN_DATASET,
                        message="record.sample_id is not present in the supplied dataset.",
                        location="records",
                        sample_id=record.sample_id,
                        field="sample_id",
                        details={"dataset_id": dataset.dataset_id},
                    )
                ]
            )

        requested_dump = record.model_dump(mode="json")
        has_content_mismatch = any(
            candidate.model_dump(mode="json") != requested_dump
            for candidate in (dataset.records[index] for index in matching_indices)
        )
        records = [candidate.model_copy(deep=True) for candidate in dataset.records]
        for index in matching_indices:
            records[index] = record.model_copy(deep=True)
        context_dataset = dataset.model_copy(update={"records": records}, deep=True)
        result = self.validate(context_dataset)

        if not has_content_mismatch:
            return result

        mismatch = GoldValidationError(
            code=RECORD_ARGUMENT_MISMATCH,
            message=(
                "record content differs from the record with the same sample_id "
                "in the supplied dataset."
            ),
            location="records",
            sample_id=record.sample_id,
            field="sample_id",
            details={
                "dataset_id": dataset.dataset_id,
                "matching_record_indices": matching_indices,
            },
        )
        return GoldValidationResult.from_diagnostics([mismatch, *result.errors, *result.warnings])

    def _validate_dataset_identity(
        self,
        dataset: GoldContractDataset,
        diagnostics: list[GoldValidationError],
    ) -> None:
        is_v2_model = isinstance(dataset, GoldDatasetV2)
        expected_contract_id = GOLD_CONTRACT_V2_ID if is_v2_model else GOLD_CONTRACT_ID
        expected_contract_version = (
            GOLD_CONTRACT_V2_VERSION if is_v2_model else GOLD_CONTRACT_VERSION
        )
        if dataset.contract_id != expected_contract_id:
            self._error(
                diagnostics,
                UNSUPPORTED_CONTRACT_ID,
                "contract_id is not supported by this validator.",
                field="contract_id",
            )
        if dataset.contract_version != expected_contract_version:
            self._error(
                diagnostics,
                UNSUPPORTED_CONTRACT_VERSION,
                "contract_version is not supported by this validator.",
                field="contract_version",
                details={"supported": expected_contract_version},
            )
        if dataset.split == "train" and dataset.eligibility == "ELIGIBLE_VALIDATION":
            self._error(
                diagnostics,
                TRAINING_DATA_NOT_GOLD,
                "training split cannot be declared independent validation Gold.",
                field="eligibility",
            )
        if dataset.eligibility == "SEALED_RESTRICTED" and dataset.split != "test":
            self._error(
                diagnostics,
                INCONSISTENT_DATASET_IDENTITY,
                "SEALED_RESTRICTED data must use the test split.",
                field="split",
            )

    def _validate_record_identity(
        self,
        dataset: GoldDataset,
        record: GoldRecord,
        location: str,
        diagnostics: list[GoldValidationError],
        seen_documents: dict[str, tuple[str | None, str | None]],
        sample_ids: set[str],
    ) -> None:
        if record.source_document.document_id != record.source_document_id:
            self._error(
                diagnostics,
                SOURCE_DOCUMENT_MISMATCH,
                "source_document_id must match source_document.document_id.",
                location=f"{location}.source_document_id",
                sample_id=record.sample_id,
                source_document_id=record.source_document_id,
                field="source_document_id",
            )
        if record.lineage_parent_id == record.sample_id and record.lineage_parent_dataset_id in {
            None,
            dataset.dataset_id,
        }:
            self._error(
                diagnostics,
                INVALID_LINEAGE,
                "lineage_parent_id cannot equal sample_id.",
                location=location,
                sample_id=record.sample_id,
                field="lineage_parent_id",
            )
        elif record.lineage_parent_dataset_id is not None and record.lineage_parent_id is None:
            self._error(
                diagnostics,
                INVALID_LINEAGE,
                "lineage_parent_dataset_id requires lineage_parent_id.",
                location=location,
                sample_id=record.sample_id,
                field="lineage_parent_dataset_id",
            )
        elif (
            record.lineage_parent_id is not None
            and record.lineage_parent_dataset_id in {None, dataset.dataset_id}
            and record.lineage_parent_id not in sample_ids
        ):
            self._error(
                diagnostics,
                LINEAGE_PARENT_NOT_FOUND,
                "same-dataset lineage_parent_id must reference another sample.",
                location=location,
                sample_id=record.sample_id,
                field="lineage_parent_id",
                details={"lineage_parent_id": record.lineage_parent_id},
            )
        if record.eligibility is not None and record.eligibility != dataset.eligibility:
            self._error(
                diagnostics,
                INCONSISTENT_RECORD_ELIGIBILITY,
                "record eligibility must match the dataset eligibility.",
                location=location,
                sample_id=record.sample_id,
                field="eligibility",
            )

        source = record.source_document
        effective_checksum = source.source_sha256
        if effective_checksum is None and source.source_text is not None:
            effective_checksum = hashlib.sha256(source.source_text.encode("utf-8")).hexdigest()
        fingerprint = (effective_checksum, source.source_text_reference)
        prior = seen_documents.get(source.document_id)
        if prior is not None and prior != fingerprint:
            self._error(
                diagnostics,
                CONFLICTING_SOURCE_DOCUMENT,
                "the same source_document_id has conflicting identity metadata.",
                location=f"{location}.source_document",
                sample_id=record.sample_id,
                source_document_id=source.document_id,
            )
        else:
            seen_documents[source.document_id] = fingerprint

    def _validate_record_provenance(
        self,
        dataset: GoldDataset,
        record: GoldRecord,
        location: str,
        diagnostics: list[GoldValidationError],
    ) -> None:
        self._validate_provenance(
            record.gold_provenance,
            diagnostics,
            location=f"{location}.gold_provenance",
            sample_id=record.sample_id,
            source_document_id=record.source_document_id,
        )
        provenance = record.gold_provenance
        final_gold = dataset.eligibility == "ELIGIBLE_VALIDATION"
        if final_gold:
            if record.annotation_status not in {"complete", "adjudicated"}:
                self._error(
                    diagnostics,
                    UNAPPROVED_FINAL_GOLD,
                    "eligible validation Gold must be complete or adjudicated.",
                    location=location,
                    sample_id=record.sample_id,
                    field="annotation_status",
                )
            if provenance is None or provenance.independence != "independent":
                self._error(
                    diagnostics,
                    GOLD_INDEPENDENCE_NOT_ESTABLISHED,
                    "independent Gold provenance is not established.",
                    location=location,
                    sample_id=record.sample_id,
                    field="gold_provenance.independence",
                )
            if provenance is None or provenance.review_status not in {"approved", "adjudicated"}:
                self._error(
                    diagnostics,
                    UNAPPROVED_FINAL_GOLD,
                    "eligible validation Gold requires an approved adjudication status.",
                    location=location,
                    sample_id=record.sample_id,
                    field="gold_provenance.review_status",
                )
        if provenance is not None and provenance.source_type == "machine_generated":
            self._error(
                diagnostics,
                MACHINE_GENERATED_NOT_GOLD,
                "machine-generated labels cannot be declared independently verified Gold.",
                location=location,
                sample_id=record.sample_id,
                field="gold_provenance.source_type",
            )
        if record.annotation_status == "adjudicated" and (
            provenance is None
            or provenance.review_status not in {"approved", "adjudicated"}
            or provenance.adjudication_decision not in {"accept", "modify"}
        ):
            self._error(
                diagnostics,
                INVALID_ADJUDICATION,
                "adjudicated records require an approved accept/modify decision.",
                location=location,
                sample_id=record.sample_id,
            )
        if (
            record.annotation_status in {"pending", "disputed"}
            and dataset.eligibility == "ELIGIBLE_VALIDATION"
        ):
            self._error(
                diagnostics,
                UNAPPROVED_FINAL_GOLD,
                "pending or disputed annotations cannot be final validation Gold.",
                location=location,
                sample_id=record.sample_id,
                field="annotation_status",
            )

    def _validate_source_document(
        self,
        record: GoldRecord,
        location: str,
        diagnostics: list[GoldValidationError],
    ) -> None:
        source = record.source_document
        if source.source_text is not None and source.source_sha256:
            actual = hashlib.sha256(source.source_text.encode("utf-8")).hexdigest()
            if actual != source.source_sha256:
                self._error(
                    diagnostics,
                    SOURCE_CHECKSUM_MISMATCH,
                    "source_sha256 does not match the exact UTF-8 source text.",
                    location=f"{location}.source_document.source_sha256",
                    sample_id=record.sample_id,
                    source_document_id=record.source_document_id,
                )
        if source.source_text is None:
            self._warning(
                diagnostics,
                SOURCE_TEXT_UNAVAILABLE,
                "source text is unavailable; offset text checks cannot be completed.",
                location=f"{location}.source_document",
                sample_id=record.sample_id,
                source_document_id=record.source_document_id,
            )

        sentences: dict[str, SentenceBoundary] = {}
        for index, sentence in enumerate(source.sentences):
            sentence_location = f"{location}.source_document.sentences[{index}]"
            if sentence.sentence_id in sentences:
                self._error(
                    diagnostics,
                    DUPLICATE_SENTENCE_ID,
                    "sentence_id must be unique within a source document.",
                    location=sentence_location,
                    sample_id=record.sample_id,
                    source_document_id=source.document_id,
                    field="sentence_id",
                )
            else:
                sentences[sentence.sentence_id] = sentence
            self._validate_span(
                sentence.span,
                source,
                diagnostics,
                location=f"{sentence_location}.span",
                sample_id=record.sample_id,
                source_document_id=source.document_id,
            )
            if (
                source.source_text is not None
                and sentence.text is not None
                and self._span_in_text(sentence.span, source.source_text)
            ):
                if source.source_text[sentence.span.start : sentence.span.end] != sentence.text:
                    self._error(
                        diagnostics,
                        SPAN_TEXT_MISMATCH,
                        "sentence text does not match its exact source span.",
                        location=f"{sentence_location}.text",
                        sample_id=record.sample_id,
                        source_document_id=source.document_id,
                    )

    def _validate_annotations(
        self,
        dataset: GoldDataset,
        record: GoldRecord,
        location: str,
        diagnostics: list[GoldValidationError],
    ) -> None:
        entities: dict[str, GoldEntity] = {}
        for index, entity in enumerate(record.entities):
            entity_location = f"{location}.entities[{index}]"
            if entity.annotation_id in entities:
                self._error(
                    diagnostics,
                    DUPLICATE_ENTITY_ID,
                    "entity annotation_id must be unique within a record.",
                    location=entity_location,
                    sample_id=record.sample_id,
                    source_document_id=record.source_document_id,
                    annotation_id=entity.annotation_id,
                )
            else:
                entities[entity.annotation_id] = entity
            self._validate_entity(dataset, record, entity, entity_location, diagnostics)

        if dataset.span_overlap_policy == "reject":
            for left_index, left in enumerate(record.entities):
                for right in record.entities[left_index + 1 :]:
                    if self._spans_overlap(left.span, right.span):
                        self._error(
                            diagnostics,
                            OVERLAPPING_ENTITY_SPAN,
                            "overlapping entity spans require an explicit allow policy.",
                            location=f"{location}.entities",
                            sample_id=record.sample_id,
                            source_document_id=record.source_document_id,
                            details={
                                "left_annotation_id": left.annotation_id,
                                "right_annotation_id": right.annotation_id,
                                "span_overlap_policy": dataset.span_overlap_policy,
                            },
                        )

        relations: dict[str, GoldRelation] = {}
        semantic_relations: set[tuple[str, str, str]] = set()
        for index, relation in enumerate(record.relations):
            relation_location = f"{location}.relations[{index}]"
            if relation.annotation_id in relations:
                self._error(
                    diagnostics,
                    DUPLICATE_RELATION_ID,
                    "relation annotation_id must be unique within a record.",
                    location=relation_location,
                    sample_id=record.sample_id,
                    source_document_id=record.source_document_id,
                    annotation_id=relation.annotation_id,
                )
            else:
                relations[relation.annotation_id] = relation
            self._validate_relation(
                dataset,
                record,
                relation,
                relation_location,
                diagnostics,
                entities,
                semantic_relations,
            )

        evidence: dict[str, EvidenceAnnotation] = {}
        for index, item in enumerate(record.evidence):
            evidence_location = f"{location}.evidence[{index}]"
            if item.evidence_id in evidence:
                self._error(
                    diagnostics,
                    DUPLICATE_EVIDENCE_ID,
                    "evidence_id must be unique within a record.",
                    location=evidence_location,
                    sample_id=record.sample_id,
                    source_document_id=record.source_document_id,
                    evidence_id=item.evidence_id,
                )
            else:
                evidence[item.evidence_id] = item
            self._validate_evidence(
                dataset,
                record,
                item,
                evidence_location,
                diagnostics,
                entities,
                relations,
            )

        for entity_index, entity in enumerate(record.entities):
            for evidence_id in entity.evidence_ids:
                item = evidence.get(evidence_id)
                self._validate_evidence_link(
                    item,
                    expected_kind="entity",
                    expected_id=entity.annotation_id,
                    location=f"{location}.entities[{entity_index}].evidence_ids",
                    diagnostics=diagnostics,
                    sample_id=record.sample_id,
                )
        for relation_index, relation in enumerate(record.relations):
            for evidence_id in relation.evidence_ids:
                item = evidence.get(evidence_id)
                self._validate_evidence_link(
                    item,
                    expected_kind="relation",
                    expected_id=relation.annotation_id,
                    location=f"{location}.relations[{relation_index}].evidence_ids",
                    diagnostics=diagnostics,
                    sample_id=record.sample_id,
                )

    def _validate_entity(
        self,
        dataset: GoldDataset,
        record: GoldRecord,
        entity: GoldEntity,
        location: str,
        diagnostics: list[GoldValidationError],
    ) -> None:
        context = self._annotation_context(record, entity.annotation_id)
        if entity.source_document_id != record.source_document_id:
            self._error(
                diagnostics,
                SOURCE_DOCUMENT_MISMATCH,
                "entity source_document_id must match its record.",
                location=location,
                **context,
                field="source_document_id",
            )
        if entity.entity_type not in self._entity_types:
            self._error(
                diagnostics,
                INVALID_ENTITY_TYPE,
                "entity_type is not present in the configured ontology.",
                location=location,
                **context,
                field="entity_type",
                details={"entity_type": entity.entity_type},
            )
        self._validate_span(
            entity.span,
            record.source_document,
            diagnostics,
            location=f"{location}.span",
            sample_id=record.sample_id,
            source_document_id=record.source_document_id,
            sentence_id=entity.sentence_id,
        )
        if record.source_document.source_text is not None and self._span_in_text(
            entity.span, record.source_document.source_text
        ):
            actual = record.source_document.source_text[entity.span.start : entity.span.end]
            if actual != entity.mention:
                self._error(
                    diagnostics,
                    SPAN_TEXT_MISMATCH,
                    "entity mention does not match its exact source span.",
                    location=f"{location}.mention",
                    **context,
                )
        self._validate_provenance(
            entity.provenance, diagnostics, location=f"{location}.provenance", **context
        )
        self._validate_review_state(
            entity.annotation_status,
            entity.review_status,
            entity.provenance,
            diagnostics,
            location,
            context,
            final_gold=dataset.eligibility == "ELIGIBLE_VALIDATION",
        )
        if entity.concept_mapping is None:
            code = MISSING_CONCEPT_MAPPING_STATUS
            if entity.annotation_status in {"partial", "unavailable", "not_applicable"}:
                self._warning(
                    diagnostics,
                    code,
                    "concept mapping is unavailable and must be represented explicitly when known.",
                    location=location,
                    **context,
                )
            else:
                self._error(
                    diagnostics,
                    code,
                    "entity requires an explicit concept mapping status.",
                    location=location,
                    **context,
                )
        else:
            self._validate_concept_mapping(
                entity.concept_mapping,
                diagnostics,
                location=f"{location}.concept_mapping",
                sample_id=record.sample_id,
                source_document_id=record.source_document_id,
                annotation_id=entity.annotation_id,
                entity_id=entity.annotation_id,
                contract_id=dataset.contract_id,
                final_gold=dataset.eligibility == "ELIGIBLE_VALIDATION",
            )
        if entity.context is not None:
            self._validate_context(entity.context, diagnostics, f"{location}.context", context)

    def _validate_relation(
        self,
        dataset: GoldDataset,
        record: GoldRecord,
        relation: GoldRelation,
        location: str,
        diagnostics: list[GoldValidationError],
        entities: dict[str, GoldEntity],
        semantic_relations: set[tuple[str, str, str]],
    ) -> None:
        context = self._annotation_context(record, relation.annotation_id, relation=True)
        if relation.source_document_id != record.source_document_id:
            self._error(
                diagnostics,
                SOURCE_DOCUMENT_MISMATCH,
                "relation source_document_id must match its record.",
                location=location,
                **context,
                field="source_document_id",
            )
        source = entities.get(relation.source_entity_id)
        target = entities.get(relation.target_entity_id)
        if source is None or target is None:
            self._error(
                diagnostics,
                INVALID_RELATION_ENDPOINT,
                "relation source and target must reference existing entity annotation IDs.",
                location=location,
                **context,
                details={"source_exists": source is not None, "target_exists": target is not None},
            )
        definition = self._relations.get(relation.relation_type)
        if definition is None:
            self._error(
                diagnostics,
                INVALID_RELATION_TYPE,
                "relation_type is not present in the configured ontology.",
                location=location,
                **context,
                field="relation_type",
                details={"relation_type": relation.relation_type},
            )
        elif source is not None and target is not None:
            if source.entity_type != definition.domain:
                self._error(
                    diagnostics,
                    INVALID_RELATION_DOMAIN,
                    "relation source entity type violates the ontology domain.",
                    location=location,
                    **context,
                    details={"expected": definition.domain, "actual": source.entity_type},
                )
            if target.entity_type != definition.range:
                self._error(
                    diagnostics,
                    INVALID_RELATION_RANGE,
                    "relation target entity type violates the ontology range.",
                    location=location,
                    **context,
                    details={"expected": definition.range, "actual": target.entity_type},
                )
        key = (relation.source_entity_id, relation.relation_type, relation.target_entity_id)
        if dataset.duplicate_relation_policy == "reject" and key in semantic_relations:
            self._error(
                diagnostics,
                DUPLICATE_SEMANTIC_RELATION,
                "duplicate semantic relations are rejected by the dataset policy.",
                location=location,
                **context,
            )
        semantic_relations.add(key)
        self._validate_provenance(
            relation.provenance, diagnostics, location=f"{location}.provenance", **context
        )
        self._validate_review_state(
            relation.annotation_status,
            relation.review_status,
            relation.provenance,
            diagnostics,
            location,
            context,
            final_gold=dataset.eligibility == "ELIGIBLE_VALIDATION",
        )
        if relation.context is not None:
            self._validate_context(relation.context, diagnostics, f"{location}.context", context)

    def _validate_evidence(
        self,
        dataset: GoldDataset,
        record: GoldRecord,
        item: EvidenceAnnotation,
        location: str,
        diagnostics: list[GoldValidationError],
        entities: dict[str, GoldEntity],
        relations: dict[str, GoldRelation],
    ) -> None:
        context = self._annotation_context(record, item.evidence_id, evidence=True)
        if (item.entity_annotation_id is None) == (item.relation_annotation_id is None):
            self._error(
                diagnostics,
                INVALID_EVIDENCE_REFERENCE,
                "evidence must reference exactly one entity or relation annotation.",
                location=location,
                **context,
            )
        if item.source_document_id != record.source_document_id:
            self._error(
                diagnostics,
                EVIDENCE_WRONG_DOCUMENT,
                "evidence source_document_id must match its record.",
                location=location,
                **context,
            )
        self._validate_span(
            item.span,
            record.source_document,
            diagnostics,
            location=f"{location}.span",
            sample_id=record.sample_id,
            source_document_id=record.source_document_id,
            sentence_id=item.sentence_id,
        )
        if (
            record.source_document.source_text is not None
            and item.evidence_text is not None
            and self._span_in_text(item.span, record.source_document.source_text)
        ):
            actual = record.source_document.source_text[item.span.start : item.span.end]
            if actual != item.evidence_text:
                self._error(
                    diagnostics,
                    SPAN_TEXT_MISMATCH,
                    "evidence_text does not match its exact source span.",
                    location=f"{location}.evidence_text",
                    **context,
                )
        if item.entity_annotation_id is not None and item.entity_annotation_id not in entities:
            self._error(
                diagnostics,
                INVALID_EVIDENCE_REFERENCE,
                "evidence references a missing entity annotation.",
                location=location,
                **context,
                details={"target_type": "entity"},
            )
        if item.relation_annotation_id is not None and item.relation_annotation_id not in relations:
            self._error(
                diagnostics,
                INVALID_EVIDENCE_REFERENCE,
                "evidence references a missing relation annotation.",
                location=location,
                **context,
                details={"target_type": "relation"},
            )
        self._validate_provenance(
            item.provenance, diagnostics, location=f"{location}.provenance", **context
        )
        self._validate_review_state(
            item.annotation_status,
            item.review_status,
            item.provenance,
            diagnostics,
            location,
            context,
            final_gold=dataset.eligibility == "ELIGIBLE_VALIDATION",
        )

    def _validate_span(
        self,
        span: TextSpan,
        source: SourceDocument,
        diagnostics: list[GoldValidationError],
        *,
        location: str,
        sample_id: str,
        source_document_id: str,
        sentence_id: str | None = None,
    ) -> None:
        if span.start < 0 or span.end < 0:
            self._error(
                diagnostics,
                NEGATIVE_OFFSET,
                "offsets must be non-negative.",
                location=location,
                sample_id=sample_id,
                source_document_id=source_document_id,
            )
            return
        if span.end < span.start:
            self._error(
                diagnostics,
                REVERSED_OFFSET,
                "end offset must be greater than or equal to start offset.",
                location=location,
                sample_id=sample_id,
                source_document_id=source_document_id,
            )
            return
        if span.start == span.end:
            self._error(
                diagnostics,
                EMPTY_SPAN,
                "a source annotation span must contain at least one code point.",
                location=location,
                sample_id=sample_id,
                source_document_id=source_document_id,
            )
            return
        if source.source_text is None:
            self._warning(
                diagnostics,
                SOURCE_TEXT_UNAVAILABLE,
                "offset bounds cannot be checked without the original source text.",
                location=location,
                sample_id=sample_id,
                source_document_id=source_document_id,
            )
        elif span.end > len(source.source_text):
            self._error(
                diagnostics,
                OFFSET_OUT_OF_RANGE,
                "offset is outside the original Unicode source text.",
                location=location,
                sample_id=sample_id,
                source_document_id=source_document_id,
                details={"text_length_code_points": len(source.source_text)},
            )
            return
        if sentence_id is not None:
            sentence = next(
                (item for item in source.sentences if item.sentence_id == sentence_id), None
            )
            if sentence is None:
                self._error(
                    diagnostics,
                    INVALID_SENTENCE_REFERENCE,
                    "sentence_id does not exist in the source document.",
                    location=location,
                    sample_id=sample_id,
                    source_document_id=source_document_id,
                    field="sentence_id",
                )
            elif span.start < sentence.span.start or span.end > sentence.span.end:
                self._error(
                    diagnostics,
                    SPAN_OUTSIDE_SENTENCE,
                    "annotation span is outside its declared sentence boundary.",
                    location=location,
                    sample_id=sample_id,
                    source_document_id=source_document_id,
                    field="span",
                )

    @staticmethod
    def _spans_overlap(left: TextSpan, right: TextSpan) -> bool:
        """Return true only for non-empty spans with a shared code-point range."""

        if left.end <= left.start or right.end <= right.start:
            return False
        return max(left.start, right.start) < min(left.end, right.end)

    @staticmethod
    def _span_in_text(span: TextSpan, source_text: str) -> bool:
        return 0 <= span.start < span.end <= len(source_text)

    def _validate_concept_mapping(
        self,
        mapping: ConceptMapping | ConceptMappingV2,
        diagnostics: list[GoldValidationError],
        *,
        location: str,
        sample_id: str,
        source_document_id: str | None = None,
        annotation_id: str,
        entity_id: str | None = None,
        contract_id: str = GOLD_CONTRACT_ID,
        final_gold: bool = False,
    ) -> None:
        if mapping.status == "not_assessed":
            if contract_id != GOLD_CONTRACT_V2_ID or any(
                item is not None
                for item in (
                    mapping.concept_id,
                    mapping.ontology_id,
                    mapping.ontology_version,
                    mapping.provenance,
                )
            ):
                self._error(
                    diagnostics,
                    INVALID_CONCEPT_STATUS,
                    (
                        "not_assessed is supported only by Gold contract v2 and requires null "
                        "concept and provenance fields."
                    ),
                    location=location,
                    sample_id=sample_id,
                    source_document_id=source_document_id,
                    annotation_id=annotation_id,
                    entity_id=entity_id,
                )
            return
        if mapping.provenance is not None:
            self._validate_provenance(
                mapping.provenance,
                diagnostics,
                location=f"{location}.provenance",
                sample_id=sample_id,
                source_document_id=source_document_id,
                annotation_id=annotation_id,
                entity_id=entity_id,
            )
        if mapping.status == "no_mapping" and mapping.concept_id is not None:
            self._error(
                diagnostics,
                INVALID_CONCEPT_STATUS,
                "no_mapping concept status cannot contain a concept_id.",
                location=location,
                sample_id=sample_id,
                source_document_id=source_document_id,
                annotation_id=annotation_id,
                entity_id=entity_id,
            )
        if mapping.status == "unavailable" and mapping.concept_id is not None:
            self._error(
                diagnostics,
                INVALID_CONCEPT_STATUS,
                "unavailable concept status cannot contain a concept_id.",
                location=location,
                sample_id=sample_id,
                source_document_id=source_document_id,
                annotation_id=annotation_id,
                entity_id=entity_id,
            )
        if mapping.status in {"mapped", "adjudicated"} and not mapping.concept_id:
            self._error(
                diagnostics,
                INVALID_CONCEPT_STATUS,
                "mapped or adjudicated concept status requires concept_id.",
                location=location,
                sample_id=sample_id,
                annotation_id=annotation_id,
            )
        if mapping.concept_id and (not mapping.ontology_id or not mapping.ontology_version):
            self._error(
                diagnostics,
                INVALID_CONCEPT_STATUS,
                "concept_id requires ontology_id and ontology_version.",
                location=location,
                sample_id=sample_id,
                annotation_id=annotation_id,
            )
        if mapping.status in {"mapped", "adjudicated"} and mapping.provenance is None:
            self._error(
                diagnostics,
                MISSING_ANNOTATION_PROVENANCE,
                "mapped concept annotations require provenance.",
                location=f"{location}.provenance",
                sample_id=sample_id,
                source_document_id=source_document_id,
                annotation_id=annotation_id,
                entity_id=entity_id,
            )
        if (
            mapping.status in {"mapped", "adjudicated"}
            and mapping.provenance is not None
            and mapping.provenance.review_status not in {"approved", "adjudicated"}
        ):
            self._error(
                diagnostics,
                INVALID_ADJUDICATION,
                (
                    "mapped or adjudicated concept mappings require approved or "
                    "adjudicated provenance."
                ),
                location=f"{location}.provenance",
                sample_id=sample_id,
                source_document_id=source_document_id,
                annotation_id=annotation_id,
                entity_id=entity_id,
            )
        if (
            final_gold
            and mapping.status in {"mapped", "adjudicated"}
            and (
                mapping.provenance is None
                or mapping.provenance.review_status not in {"approved", "adjudicated"}
                or mapping.provenance.reviewer_id is None
                or mapping.provenance.adjudication_decision not in {"accept", "modify"}
            )
        ):
            self._error(
                diagnostics,
                UNAPPROVED_FINAL_GOLD,
                "eligible validation concept mappings require independent approved provenance.",
                location=f"{location}.provenance",
                sample_id=sample_id,
                source_document_id=source_document_id,
                annotation_id=annotation_id,
                entity_id=entity_id,
            )
        if (
            final_gold
            and mapping.status in {"mapped", "adjudicated"}
            and mapping.provenance is not None
            and (
                mapping.provenance.independence != "independent"
                or mapping.provenance.source_type == "machine_generated"
            )
        ):
            self._error(
                diagnostics,
                GOLD_INDEPENDENCE_NOT_ESTABLISHED,
                "final Gold concept mappings require independent non-machine provenance.",
                location=f"{location}.provenance",
                sample_id=sample_id,
                source_document_id=source_document_id,
                annotation_id=annotation_id,
                entity_id=entity_id,
            )
        if (
            mapping.concept_id is not None
            and mapping.provenance is None
            and mapping.status not in {"mapped", "adjudicated"}
        ):
            self._error(
                diagnostics,
                MISSING_ANNOTATION_PROVENANCE,
                "a supplied concept mapping requires provenance.",
                location=f"{location}.provenance",
                sample_id=sample_id,
                source_document_id=source_document_id,
                annotation_id=annotation_id,
                entity_id=entity_id,
            )
        if mapping.concept_id is None:
            return
        if not _CONCEPT_ID_PATTERN.fullmatch(mapping.concept_id):
            self._error(
                diagnostics,
                INVALID_CONCEPT_ID,
                "concept_id does not satisfy the contract identifier syntax.",
                location=f"{location}.concept_id",
                sample_id=sample_id,
                source_document_id=source_document_id,
                annotation_id=annotation_id,
                entity_id=entity_id,
            )
            return
        if self.concept_id_validator is None:
            self._warning(
                diagnostics,
                CONCEPT_ID_SEMANTICALLY_UNVERIFIED,
                "concept_id syntax is valid but semantic ontology lookup was not supplied.",
                location=f"{location}.concept_id",
                sample_id=sample_id,
                source_document_id=source_document_id,
                annotation_id=annotation_id,
                entity_id=entity_id,
            )
        elif not self.concept_id_validator(
            mapping.ontology_id or "",
            mapping.ontology_version or "",
            mapping.concept_id,
        ):
            self._error(
                diagnostics,
                INVALID_CONCEPT_ID,
                "concept_id is not recognized by the supplied ontology lookup.",
                location=f"{location}.concept_id",
                sample_id=sample_id,
                source_document_id=source_document_id,
                annotation_id=annotation_id,
                entity_id=entity_id,
            )

    @staticmethod
    def _validate_context(
        context: ClinicalContext,
        diagnostics: list[GoldValidationError],
        location: str,
        identity: dict[str, str],
    ) -> None:
        if context.assertion == "uncertain" and context.certainty == "certain":
            GoldDatasetValidator._error(
                diagnostics,
                INVALID_CONTEXT,
                "uncertain assertion cannot have certain certainty.",
                location=location,
                **identity,
            )
        if context.assertion == "negative" and context.negation == "affirmed":
            GoldDatasetValidator._error(
                diagnostics,
                INVALID_CONTEXT,
                "negative assertion cannot be affirmed.",
                location=location,
                **identity,
            )
        if context.assertion == "positive" and context.negation == "negated":
            GoldDatasetValidator._error(
                diagnostics,
                INVALID_CONTEXT,
                "positive assertion cannot be negated.",
                location=location,
                **identity,
            )
        if (
            context.interval_start
            and context.interval_end
            and context.interval_end < context.interval_start
        ):
            GoldDatasetValidator._error(
                diagnostics,
                INVALID_CONTEXT,
                "interval_end must not precede interval_start.",
                location=location,
                **identity,
            )
        if context.temporality not in {"past", "historical", "future", "ongoing", "current"} and (
            context.interval_start or context.interval_end
        ):
            GoldDatasetValidator._error(
                diagnostics,
                INVALID_CONTEXT,
                "date intervals require an interpretable temporality value.",
                location=location,
                **identity,
            )

    @staticmethod
    def _validate_provenance(
        provenance: AnnotationProvenance | None,
        diagnostics: list[GoldValidationError],
        *,
        location: str,
        sample_id: str,
        source_document_id: str | None = None,
        annotation_id: str | None = None,
        entity_id: str | None = None,
        relation_id: str | None = None,
        evidence_id: str | None = None,
    ) -> None:
        identity = {
            "sample_id": sample_id,
            "source_document_id": source_document_id,
            "annotation_id": annotation_id,
            "entity_id": entity_id,
            "relation_id": relation_id,
            "evidence_id": evidence_id,
        }
        if provenance is None:
            GoldDatasetValidator._error(
                diagnostics,
                MISSING_ANNOTATION_PROVENANCE,
                "annotation provenance is required.",
                location=location,
                **identity,
            )
            return
        if provenance.review_status in {"approved", "adjudicated"} and (
            provenance.reviewer_id is None
            or provenance.adjudication_decision not in {"accept", "modify"}
        ):
            GoldDatasetValidator._error(
                diagnostics,
                INVALID_ADJUDICATION,
                "approved annotation provenance requires reviewer and accept/modify decision.",
                location=location,
                **identity,
            )
        if provenance.review_status == "rejected" and provenance.adjudication_decision != "reject":
            GoldDatasetValidator._error(
                diagnostics,
                INVALID_ADJUDICATION,
                "rejected annotation provenance requires a reject decision.",
                location=location,
                **identity,
            )
        if provenance.adjudication_decision is not None and provenance.reviewer_id is None:
            GoldDatasetValidator._error(
                diagnostics,
                INVALID_ADJUDICATION,
                "an adjudication decision requires a pseudonymous reviewer ID.",
                location=location,
                **identity,
            )
        if (
            provenance.source_type == "independently_adjudicated"
            and provenance.independence != "independent"
        ):
            GoldDatasetValidator._error(
                diagnostics,
                GOLD_INDEPENDENCE_NOT_ESTABLISHED,
                "independently_adjudicated provenance must declare independent data lineage.",
                location=location,
                **identity,
            )

    @staticmethod
    def _validate_review_state(
        annotation_status: str,
        review_status: str,
        provenance: AnnotationProvenance | None,
        diagnostics: list[GoldValidationError],
        location: str,
        identity: dict[str, str],
        *,
        final_gold: bool = False,
    ) -> None:
        if annotation_status in {"complete", "adjudicated"} and review_status == "rejected":
            GoldDatasetValidator._error(
                diagnostics,
                REJECTED_ANNOTATION,
                "a rejected annotation cannot be marked complete or adjudicated.",
                location=location,
                **identity,
            )
        if annotation_status == "adjudicated" and (
            review_status not in {"approved", "adjudicated"}
            or provenance is None
            or provenance.adjudication_decision not in {"accept", "modify"}
        ):
            GoldDatasetValidator._error(
                diagnostics,
                INVALID_ADJUDICATION,
                "adjudicated annotations require an approved accept/modify decision.",
                location=location,
                **identity,
            )
        if annotation_status in {"pending", "disputed", "unavailable"} and review_status in {
            "approved",
            "adjudicated",
        }:
            GoldDatasetValidator._error(
                diagnostics,
                CONTRADICTORY_ANNOTATION_STATUS,
                "pending, disputed, or unavailable annotations cannot be approved.",
                location=location,
                **identity,
            )
        if review_status in {"approved", "adjudicated"} and (
            provenance is None or provenance.review_status not in {"approved", "adjudicated"}
        ):
            GoldDatasetValidator._error(
                diagnostics,
                INVALID_ADJUDICATION,
                "approved or adjudicated annotation review status is not supported by provenance.",
                location=location,
                **identity,
            )
        if final_gold and (
            annotation_status not in {"complete", "adjudicated"}
            or review_status not in {"approved", "adjudicated"}
            or provenance is None
            or provenance.review_status not in {"approved", "adjudicated"}
            or provenance.reviewer_id is None
            or provenance.adjudication_decision not in {"accept", "modify"}
            or provenance.independence != "independent"
            or provenance.source_type == "machine_generated"
        ):
            GoldDatasetValidator._error(
                diagnostics,
                UNAPPROVED_FINAL_GOLD,
                "eligible validation annotations require independent approved provenance.",
                location=location,
                **identity,
            )

    @staticmethod
    def _validate_evidence_link(
        item: EvidenceAnnotation | None,
        *,
        expected_kind: str,
        expected_id: str,
        location: str,
        diagnostics: list[GoldValidationError],
        sample_id: str,
    ) -> None:
        if item is None:
            GoldDatasetValidator._error(
                diagnostics,
                INVALID_EVIDENCE_REFERENCE,
                "annotation references a missing evidence_id.",
                location=location,
                sample_id=sample_id,
            )
            return
        actual_id = (
            item.entity_annotation_id if expected_kind == "entity" else item.relation_annotation_id
        )
        if actual_id != expected_id:
            GoldDatasetValidator._error(
                diagnostics,
                EVIDENCE_TARGET_MISMATCH,
                "evidence back-reference does not match the annotation evidence_ids list.",
                location=location,
                sample_id=sample_id,
                evidence_id=item.evidence_id,
                details={"expected_kind": expected_kind},
            )

    @staticmethod
    def _annotation_context(
        record: GoldRecord,
        annotation_id: str,
        *,
        relation: bool = False,
        evidence: bool = False,
    ) -> dict[str, str]:
        context: dict[str, str] = {
            "sample_id": record.sample_id,
            "source_document_id": record.source_document_id,
        }
        if relation:
            context["relation_id"] = annotation_id
        elif evidence:
            context["evidence_id"] = annotation_id
        else:
            context["entity_id"] = annotation_id
        return context

    @staticmethod
    def _safe_location(location: Any) -> str:
        if isinstance(location, tuple):
            return ".".join(str(part) for part in location) or "<root>"
        if isinstance(location, list):
            return ".".join(str(part) for part in location) or "<root>"
        return str(location) if location else "<root>"

    @staticmethod
    def _error(
        diagnostics: list[GoldValidationError],
        code: str,
        message: str,
        *,
        location: str | None = None,
        sample_id: str | None = None,
        source_document_id: str | None = None,
        annotation_id: str | None = None,
        entity_id: str | None = None,
        relation_id: str | None = None,
        evidence_id: str | None = None,
        field: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        diagnostics.append(
            GoldValidationError(
                code=code,
                message=message,
                location=location,
                sample_id=sample_id,
                source_document_id=source_document_id,
                annotation_id=annotation_id,
                entity_id=entity_id,
                relation_id=relation_id,
                evidence_id=evidence_id,
                field=field,
                details=details or {},
            )
        )

    @staticmethod
    def _warning(
        diagnostics: list[GoldValidationError],
        code: str,
        message: str,
        *,
        location: str | None = None,
        sample_id: str | None = None,
        source_document_id: str | None = None,
        annotation_id: str | None = None,
        entity_id: str | None = None,
        relation_id: str | None = None,
        evidence_id: str | None = None,
        field: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        diagnostics.append(
            GoldValidationError(
                code=code,
                message=message,
                severity=GoldValidationSeverity.WARNING,
                location=location,
                sample_id=sample_id,
                source_document_id=source_document_id,
                annotation_id=annotation_id,
                entity_id=entity_id,
                relation_id=relation_id,
                evidence_id=evidence_id,
                field=field,
                details=details or {},
            )
        )


def validate_gold_dataset(
    payload: GoldContractDataset | Mapping[str, Any],
    *,
    ontology: Ontology | None = None,
    concept_id_validator: Callable[[str, str, str], bool] | None = None,
) -> GoldValidationResult:
    """Convenience entry point for deterministic Gold contract validation."""

    return GoldDatasetValidator(
        ontology,
        concept_id_validator=concept_id_validator,
    ).validate(payload)


GoldValidator = GoldDatasetValidator
GoldValidationIssue = GoldValidationError
