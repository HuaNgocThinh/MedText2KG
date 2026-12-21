"""R5-SCI-05C hardened, scientific-only evaluation contracts.

This module is deliberately additive.  It does not change GraphIR, the
production ontology validator, or the accepted R5-05 scorer.  Its purpose is
to make identity evidence and graph-correctness applicability explicit for a
future, separately approved evaluation contract.

The implementation is conservative by construction:

* ``GraphIR.id`` is never treated as patient identity.
* A Patient identifier is accepted only from a declared field in the
  evaluation contract, not from a broad regular expression.
* Alphabetic values are valid because the repository ontology declares
  ``patient_id`` as a string; digits are not required.
* Punctuation is preserved during normalization.  This avoids silently
  creating identity collisions when the dataset-specific grammar is unknown.
* Structural one-Patient context is recorded as a diagnostic and never
  becomes identity equivalence by itself.
* Gold attributes are never copied into prediction objects.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from medtext2kg.evaluation.gold_contract import GoldEntity, GoldRecord
from medtext2kg.evaluation.scoring import (
    GraphPairScore,
    MetricStatus,
    PredictionOutcome,
    ScoringError,
)
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR

HARDENING_CONTRACT_VERSION = "r5_sci05c_eval_hardening_v1"
PATIENT_IDENTIFIER_TAXONOMY_VERSION = "r5_sci05c_patient_identifier_taxonomy_v1"
HARDENED_STRICT_POLICY = "H-S0_HARDENED_STRICT_V1"
HARDENED_EXPLICIT_IDENTITY_POLICY = "H-S1_HARDENED_EXPLICIT_IDENTITY_V1"
HARDENED_CONTEXT_DIAGNOSTIC_POLICY = "H-S2_STRUCTURAL_CONTEXT_DIAGNOSTIC_V1"

PatientSide = Literal["gold", "prediction"]
IdentifierDecisionValue = Literal["accepted", "rejected", "ambiguous", "conflict"]
IdentityDecisionValue = Literal[
    "accepted",
    "rejected",
    "missing_evidence",
    "ambiguous",
    "conflict",
    "structural_diagnostic_only",
]

GENERIC_PATIENT_LABELS: frozenset[str] = frozenset(
    {
        "patient",
        "the patient",
        "a patient",
        "patient entity",
        "subject",
        "the subject",
        "person",
        "individual",
    }
)


class IdentifierEvidenceSource(StrEnum):
    """Where one candidate identifier was observed."""

    GOLD_MENTION = "gold_entity_mention"
    GOLD_CANONICAL_NAME = "gold_entity_canonical_name"
    PREDICTION_PROPERTY = "prediction_entity_property"
    PREDICTION_SURFACE_FORM = "prediction_entity_surface_form"
    PREDICTION_CANONICAL_NAME = "prediction_entity_canonical_name"
    SOURCE_TEXT_SPAN = "frozen_source_text_span"


class PatientIdentifierContract(BaseModel):
    """Declared identifier fields and conservative normalization rules.

    The default fields are the only fields supported by repository evidence:
    the production ontology declares ``Patient.properties.patient_id`` as a
    string, while the Gold evaluation contract stores a mention and optional
    canonical name.  Dataset-specific aliases or prefixes must be added by an
    owner-approved contract revision; they are intentionally absent here.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    contract_version: str = PATIENT_IDENTIFIER_TAXONOMY_VERSION
    prediction_fields: tuple[str, ...] = ("properties.patient_id",)
    gold_fields: tuple[str, ...] = ("mention", "canonical_name")
    generic_labels: frozenset[str] = GENERIC_PATIENT_LABELS
    normalization_operations: tuple[str, ...] = (
        "unicode_nfc",
        "trim_outer_whitespace",
        "collapse_internal_whitespace",
        "casefold",
    )
    separator_policy: Literal["preserve"] = "preserve"
    evidence_references: tuple[str, ...] = (
        "configs/ontology.yaml:Patient.properties.patient_id",
        "configs/ontology/r3_ontology_v1.yaml:Patient.properties.patient_id",
        "src/medtext2kg/schemas/entity.py:MedicalEntity.properties",
        "src/medtext2kg/evaluation/gold_contract.py:GoldEntity",
    )


class IdentifierEvidence(BaseModel):
    """Auditable evidence for one accepted or rejected candidate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str = Field(min_length=1)
    side: PatientSide
    entity_id: str = Field(min_length=1)
    entity_type: str = Field(min_length=1)
    field_name: str = Field(min_length=1)
    original_value: str | None = None
    normalized_value: str | None = None
    source: IdentifierEvidenceSource
    source_text_span: tuple[int, int] | None = None
    normalization_operations: tuple[str, ...] = ()
    decision: IdentifierDecisionValue
    rejection_reason: str | None = None
    conflict_with: tuple[str, ...] = ()
    ambiguity: tuple[str, ...] = ()


class EntityIdentifierExtraction(BaseModel):
    """Identifier evidence and decision for one Patient entity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    side: PatientSide
    entity_id: str = Field(min_length=1)
    entity_type: str = Field(min_length=1)
    identifiers: tuple[str, ...] = ()
    evidence: tuple[IdentifierEvidence, ...] = ()
    decision: IdentifierDecisionValue
    rejection_reason: str | None = None


class GraphIdentifierAudit(BaseModel):
    """Graph-level Patient identifier inventory and collision audit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    side: PatientSide
    patient_entity_count: int = Field(ge=0)
    extraction: tuple[EntityIdentifierExtraction, ...] = ()
    identifier_to_entity_ids: dict[str, tuple[str, ...]] = {}
    accepted_entity_to_identifier: dict[str, str] = {}
    conflict_entity_ids: tuple[str, ...] = ()
    ambiguous_entity_ids: tuple[str, ...] = ()
    missing_identifier_entity_ids: tuple[str, ...] = ()

    @property
    def has_unresolved_conflict(self) -> bool:
        return bool(self.conflict_entity_ids or self.ambiguous_entity_ids)


class IdentityMapping(BaseModel):
    """One explicit Gold-to-prediction Patient mapping."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gold_entity_id: str = Field(min_length=1)
    prediction_entity_id: str = Field(min_length=1)
    normalized_identifier: str = Field(min_length=1)
    evidence_ids: tuple[str, ...] = ()
    evidence_sources: tuple[str, ...] = ()
    decision: Literal["accepted"] = "accepted"


class IdentityAlignmentResult(BaseModel):
    """Identity decisions for one sample and one hardened policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1)
    policy_id: str = Field(min_length=1)
    decision: IdentityDecisionValue
    gold_identifier_audit: GraphIdentifierAudit
    prediction_identifier_audit: GraphIdentifierAudit
    mappings: tuple[IdentityMapping, ...] = ()
    candidate_patient_mappings: tuple[tuple[str, str], ...] = ()
    context_evidence: tuple[IdentifierEvidence, ...] = ()
    conflict_checks: tuple[str, ...] = ()
    ambiguity_checks: tuple[str, ...] = ()
    rejection_reason: str | None = None
    entity_attributes_preserved: bool = True
    context_mode: Literal["none", "source_text_supported", "structural_diagnostic_only"] = "none"


class GraphCorrectnessDecision(BaseModel):
    """Separate scientific and operational graph-correctness decisions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1)
    outcome: str = Field(min_length=1)
    generation_success: bool
    parse_success: bool
    scorer_applicable: bool
    entity_counts_zero: bool
    relation_counts_zero: bool
    scientific_graph_correct: bool
    operationally_valid: bool
    operational_graph_correct: bool
    reason: str = Field(min_length=1)


class ContentPreservationAudit(BaseModel):
    """Proof that an evaluation adapter did not mutate prediction content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prediction_entity_ids: tuple[str, ...]
    prediction_content_unchanged: bool
    gold_content_unchanged: bool
    gold_fields_copied_into_prediction: bool
    relation_endpoint_mapping_only: bool
    changed_prediction_fields: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


def _entity_id(entity: GoldEntity | MedicalEntity) -> str:
    return entity.annotation_id if isinstance(entity, GoldEntity) else entity.id


def _entity_type(entity: GoldEntity | MedicalEntity) -> str:
    return entity.entity_type if isinstance(entity, GoldEntity) else entity.type


def _field_value(entity: GoldEntity | MedicalEntity, field_name: str) -> Any:
    if field_name == "properties.patient_id":
        if isinstance(entity, MedicalEntity):
            return entity.properties.get("patient_id")
        return None
    if field_name == "mention":
        return entity.mention if isinstance(entity, GoldEntity) else None
    if field_name == "canonical_name":
        return entity.canonical_name
    if field_name == "surface_form":
        return entity.surface_form if isinstance(entity, MedicalEntity) else None
    raise ValueError(f"unsupported identifier field: {field_name}")


def _source_for_field(side: PatientSide, field_name: str) -> IdentifierEvidenceSource:
    if field_name == "properties.patient_id":
        return IdentifierEvidenceSource.PREDICTION_PROPERTY
    if side == "gold" and field_name == "mention":
        return IdentifierEvidenceSource.GOLD_MENTION
    if side == "gold" and field_name == "canonical_name":
        return IdentifierEvidenceSource.GOLD_CANONICAL_NAME
    if field_name == "surface_form":
        return IdentifierEvidenceSource.PREDICTION_SURFACE_FORM
    return IdentifierEvidenceSource.PREDICTION_CANONICAL_NAME


def _stable_evidence_id(
    side: PatientSide,
    entity_id: str,
    field_name: str,
    value: str | None,
    decision: IdentifierDecisionValue,
) -> str:
    payload = json.dumps(
        [side, entity_id, field_name, value, decision],
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "id-evidence-" + hashlib.sha256(payload).hexdigest()[:16]


def normalize_patient_identifier(
    value: object,
    *,
    contract: PatientIdentifierContract | None = None,
) -> tuple[str | None, tuple[str, ...], str | None]:
    """Normalize an explicit string without imposing an invented grammar."""

    contract = contract or PatientIdentifierContract()
    if not isinstance(value, str):
        return None, (), "identifier is not a string"
    if not value or not value.strip():
        return None, (), "identifier is empty"
    if any(unicodedata.category(char).startswith("C") for char in value):
        return None, (), "identifier contains a control character"
    normalized = unicodedata.normalize("NFC", value)
    operations: list[str] = ["unicode_nfc"] if normalized != value else []
    trimmed = normalized.strip()
    if trimmed != normalized:
        operations.append("trim_outer_whitespace")
    collapsed = " ".join(trimmed.split())
    if collapsed != trimmed:
        operations.append("collapse_internal_whitespace")
    folded = collapsed.casefold()
    if folded != collapsed:
        operations.append("casefold")
    if folded in {label.casefold() for label in contract.generic_labels}:
        return None, tuple(operations), "generic Patient label is not an identity"
    return folded, tuple(operations), None


def _evidence(
    *,
    side: PatientSide,
    entity: GoldEntity | MedicalEntity,
    field_name: str,
    value: object,
    contract: PatientIdentifierContract,
    decision: IdentifierDecisionValue,
    rejection_reason: str | None = None,
    normalized_value: str | None = None,
    operations: tuple[str, ...] = (),
    source_text_span: tuple[int, int] | None = None,
    conflict_with: tuple[str, ...] = (),
    ambiguity: tuple[str, ...] = (),
) -> IdentifierEvidence:
    original = value if isinstance(value, str) else None
    return IdentifierEvidence(
        evidence_id=_stable_evidence_id(side, _entity_id(entity), field_name, original, decision),
        side=side,
        entity_id=_entity_id(entity),
        entity_type=_entity_type(entity),
        field_name=field_name,
        original_value=original,
        normalized_value=normalized_value,
        source=_source_for_field(side, field_name),
        source_text_span=source_text_span,
        normalization_operations=operations,
        decision=decision,
        rejection_reason=rejection_reason,
        conflict_with=conflict_with,
        ambiguity=ambiguity,
    )


def extract_patient_identifier(
    entity: GoldEntity | MedicalEntity,
    *,
    side: PatientSide,
    contract: PatientIdentifierContract | None = None,
) -> EntityIdentifierExtraction:
    """Extract declared Patient identity fields with provenance.

    This function intentionally has no digit requirement.  It also refuses a
    Patient-like value from an undeclared field, so a graph-local ID or an
    arbitrary surface form cannot silently become identity evidence.
    """

    contract = contract or PatientIdentifierContract()
    entity_id = _entity_id(entity)
    entity_type = _entity_type(entity)
    fields = contract.gold_fields if side == "gold" else contract.prediction_fields
    evidence: list[IdentifierEvidence] = []
    accepted: dict[str, list[IdentifierEvidence]] = defaultdict(list)

    if entity_type != "Patient":
        if isinstance(entity, MedicalEntity) and "patient_id" in entity.properties:
            evidence.append(
                _evidence(
                    side=side,
                    entity=entity,
                    field_name="properties.patient_id",
                    value=entity.properties.get("patient_id"),
                    contract=contract,
                    decision="rejected",
                    rejection_reason="identifier field belongs to a non-Patient entity",
                )
            )
        return EntityIdentifierExtraction(
            side=side,
            entity_id=entity_id,
            entity_type=entity_type,
            evidence=tuple(evidence),
            decision="rejected" if evidence else "ambiguous",
            rejection_reason="only Patient entities can provide Patient identity evidence",
        )

    for field_name in fields:
        value = _field_value(entity, field_name)
        if value is None:
            continue
        normalized, operations, reason = normalize_patient_identifier(value, contract=contract)
        decision: IdentifierDecisionValue = "accepted" if normalized is not None else "rejected"
        item = _evidence(
            side=side,
            entity=entity,
            field_name=field_name,
            value=value,
            contract=contract,
            decision=decision,
            rejection_reason=reason,
            normalized_value=normalized,
            operations=operations,
        )
        evidence.append(item)
        if normalized is not None:
            accepted[normalized].append(item)

    if not evidence:
        return EntityIdentifierExtraction(
            side=side,
            entity_id=entity_id,
            entity_type=entity_type,
            decision="ambiguous",
            rejection_reason="no declared Patient identifier field was present",
        )
    if len(accepted) > 1:
        values = tuple(sorted(accepted))
        evidence = [
            item.model_copy(
                update={
                    "decision": "conflict",
                    "conflict_with": values,
                    "rejection_reason": "one Patient entity has conflicting identifiers",
                }
            )
            if item.decision == "accepted"
            else item
            for item in evidence
        ]
        return EntityIdentifierExtraction(
            side=side,
            entity_id=entity_id,
            entity_type=entity_type,
            evidence=tuple(evidence),
            decision="conflict",
            rejection_reason="one Patient entity has conflicting identifiers",
        )
    if not accepted:
        return EntityIdentifierExtraction(
            side=side,
            entity_id=entity_id,
            entity_type=entity_type,
            evidence=tuple(evidence),
            decision="rejected",
            rejection_reason="all candidate values were generic or invalid",
        )
    identifier = next(iter(accepted))
    return EntityIdentifierExtraction(
        side=side,
        entity_id=entity_id,
        entity_type=entity_type,
        identifiers=(identifier,),
        evidence=tuple(evidence),
        decision="accepted",
    )


def audit_graph_patient_identifiers(
    graph_or_record: GraphIR | GoldRecord,
    *,
    side: PatientSide,
    contract: PatientIdentifierContract | None = None,
) -> GraphIdentifierAudit:
    """Inventory all Patient identity evidence and detect collisions."""

    entities: Sequence[GoldEntity | MedicalEntity] = (
        graph_or_record.entities
        if isinstance(graph_or_record, GraphIR)
        else graph_or_record.entities
    )
    extractions = tuple(
        extract_patient_identifier(entity, side=side, contract=contract)
        for entity in entities
        if _entity_type(entity) == "Patient"
    )
    by_identifier: dict[str, list[str]] = defaultdict(list)
    for extraction in extractions:
        for identifier in extraction.identifiers:
            by_identifier[identifier].append(extraction.entity_id)

    collisions = {
        identifier: tuple(sorted(entity_ids))
        for identifier, entity_ids in by_identifier.items()
        if len(set(entity_ids)) > 1
    }
    conflict_ids = set(
        extraction.entity_id for extraction in extractions if extraction.decision == "conflict"
    )
    for entity_ids in collisions.values():
        conflict_ids.update(entity_ids)
    ambiguous_ids = tuple(
        sorted(
            extraction.entity_id for extraction in extractions if extraction.decision == "ambiguous"
        )
    )
    missing_ids = tuple(
        sorted(
            extraction.entity_id
            for extraction in extractions
            if extraction.decision in {"ambiguous", "rejected"}
        )
    )
    accepted = {
        extraction.entity_id: extraction.identifiers[0]
        for extraction in extractions
        if extraction.decision == "accepted"
        and extraction.entity_id not in conflict_ids
        and len(extraction.identifiers) == 1
    }
    return GraphIdentifierAudit(
        side=side,
        patient_entity_count=len(extractions),
        extraction=extractions,
        identifier_to_entity_ids={
            identifier: tuple(sorted(entity_ids))
            for identifier, entity_ids in sorted(by_identifier.items())
        },
        accepted_entity_to_identifier=dict(sorted(accepted.items())),
        conflict_entity_ids=tuple(sorted(conflict_ids)),
        ambiguous_entity_ids=ambiguous_ids,
        missing_identifier_entity_ids=missing_ids,
    )


def _span_for_entity(entity: GoldEntity | MedicalEntity) -> tuple[int, int] | None:
    if isinstance(entity, GoldEntity):
        return entity.span.start, entity.span.end
    if entity.provenance and entity.provenance.text_span:
        return tuple(entity.provenance.text_span)
    return None


def _source_text_evidence(
    gold_entity: GoldEntity,
    prediction_entity: MedicalEntity,
    *,
    source_text: str | None,
    contract: PatientIdentifierContract,
) -> IdentifierEvidence | None:
    """Return source evidence only for identical, non-generic annotated spans."""

    if source_text is None:
        return None
    gold_span = _span_for_entity(gold_entity)
    pred_span = _span_for_entity(prediction_entity)
    if gold_span is None or pred_span is None or gold_span != pred_span:
        return None
    start, end = gold_span
    if start < 0 or end < start or end > len(source_text):
        return None
    raw = source_text[start:end]
    normalized, operations, reason = normalize_patient_identifier(raw, contract=contract)
    if normalized is None:
        return None
    return IdentifierEvidence(
        evidence_id=_stable_evidence_id(
            "prediction", prediction_entity.id, "source_text_span", raw, "accepted"
        ),
        side="prediction",
        entity_id=prediction_entity.id,
        entity_type=prediction_entity.type,
        field_name="source_text_span",
        original_value=raw,
        normalized_value=normalized,
        source=IdentifierEvidenceSource.SOURCE_TEXT_SPAN,
        source_text_span=(start, end),
        normalization_operations=operations,
        decision="accepted",
        rejection_reason=reason,
    )


def align_patient_identity(
    gold: GoldRecord,
    prediction: GraphIR,
    *,
    policy_id: str = HARDENED_EXPLICIT_IDENTITY_POLICY,
    source_text: str | None = None,
    contract: PatientIdentifierContract | None = None,
) -> IdentityAlignmentResult:
    """Align Patient entities using explicit, one-to-one identity evidence."""

    contract = contract or PatientIdentifierContract()
    gold_audit = audit_graph_patient_identifiers(gold, side="gold", contract=contract)
    prediction_audit = audit_graph_patient_identifiers(
        prediction, side="prediction", contract=contract
    )
    gold_patients = [entity for entity in gold.entities if entity.entity_type == "Patient"]
    prediction_patients = [entity for entity in prediction.entities if entity.type == "Patient"]

    if gold_audit.conflict_entity_ids or prediction_audit.conflict_entity_ids:
        return IdentityAlignmentResult(
            sample_id=gold.sample_id,
            policy_id=policy_id,
            decision="conflict",
            gold_identifier_audit=gold_audit,
            prediction_identifier_audit=prediction_audit,
            conflict_checks=(
                "duplicate_normalized_identifier_rejected",
                "per_entity_conflicting_identifiers_rejected",
            ),
            ambiguity_checks=("unresolved_identifier_ambiguity_rejected",),
            rejection_reason="one or more Patient identity conflicts remain unresolved",
            context_mode="none",
        )

    gold_by_id = {
        identifier: entity_id
        for entity_id, identifier in gold_audit.accepted_entity_to_identifier.items()
    }
    prediction_by_id = {
        identifier: entity_id
        for entity_id, identifier in prediction_audit.accepted_entity_to_identifier.items()
    }
    common = sorted(set(gold_by_id) & set(prediction_by_id))
    candidates = tuple(
        (gold_by_id[identifier], prediction_by_id[identifier]) for identifier in common
    )
    mappings: list[IdentityMapping] = []
    for identifier in common:
        gold_extract = next(
            item for item in gold_audit.extraction if item.entity_id == gold_by_id[identifier]
        )
        pred_extract = next(
            item
            for item in prediction_audit.extraction
            if item.entity_id == prediction_by_id[identifier]
        )
        evidence_items = tuple(
            item
            for extraction in (gold_extract, pred_extract)
            for item in extraction.evidence
            if item.normalized_value == identifier and item.decision == "accepted"
        )
        mappings.append(
            IdentityMapping(
                gold_entity_id=gold_by_id[identifier],
                prediction_entity_id=prediction_by_id[identifier],
                normalized_identifier=identifier,
                evidence_ids=tuple(item.evidence_id for item in evidence_items),
                evidence_sources=tuple(sorted({item.source.value for item in evidence_items})),
            )
        )

    if mappings and len(mappings) == len(gold_patients) == len(prediction_patients):
        return IdentityAlignmentResult(
            sample_id=gold.sample_id,
            policy_id=policy_id,
            decision="accepted",
            gold_identifier_audit=gold_audit,
            prediction_identifier_audit=prediction_audit,
            mappings=tuple(mappings),
            candidate_patient_mappings=candidates,
            conflict_checks=(
                "duplicate_normalized_identifier_rejected",
                "one_to_one_mapping_verified",
                "unresolved_conflict_absent",
            ),
            ambiguity_checks=("unresolved_identifier_ambiguity_absent",),
            context_mode="none",
        )

    if source_text is not None and len(gold_patients) == len(prediction_patients) == 1:
        source_evidence = _source_text_evidence(
            gold_patients[0], prediction_patients[0], source_text=source_text, contract=contract
        )
        if source_evidence is not None:
            gold_identifier = source_evidence.normalized_value
            assert gold_identifier is not None
            mapping = IdentityMapping(
                gold_entity_id=gold_patients[0].annotation_id,
                prediction_entity_id=prediction_patients[0].id,
                normalized_identifier=gold_identifier,
                evidence_ids=(source_evidence.evidence_id,),
                evidence_sources=(source_evidence.source.value,),
            )
            return IdentityAlignmentResult(
                sample_id=gold.sample_id,
                policy_id=policy_id,
                decision="accepted",
                gold_identifier_audit=gold_audit,
                prediction_identifier_audit=prediction_audit,
                mappings=(mapping,),
                candidate_patient_mappings=candidates,
                context_evidence=(source_evidence,),
                conflict_checks=("source_span_bounds_verified", "unresolved_conflict_absent"),
                ambiguity_checks=("single_patient_context_is_source_supported",),
                context_mode="source_text_supported",
            )

    if len(gold_patients) == len(prediction_patients) == 1:
        return IdentityAlignmentResult(
            sample_id=gold.sample_id,
            policy_id=HARDENED_CONTEXT_DIAGNOSTIC_POLICY,
            decision="structural_diagnostic_only",
            gold_identifier_audit=gold_audit,
            prediction_identifier_audit=prediction_audit,
            candidate_patient_mappings=candidates,
            conflict_checks=("explicit_conflict_absent",),
            ambiguity_checks=("single_patient_structure_is_not_identity_evidence",),
            rejection_reason="single-Patient structure is retained only as a diagnostic",
            context_mode="structural_diagnostic_only",
        )

    reason = (
        "explicit one-to-one Patient identity evidence is incomplete"
        if gold_patients or prediction_patients
        else "no Patient entities are available for identity alignment"
    )
    return IdentityAlignmentResult(
        sample_id=gold.sample_id,
        policy_id=policy_id,
        decision="missing_evidence",
        gold_identifier_audit=gold_audit,
        prediction_identifier_audit=prediction_audit,
        candidate_patient_mappings=candidates,
        conflict_checks=("duplicate_normalized_identifier_rejected",),
        ambiguity_checks=("one_to_one_identity_not_established",),
        rejection_reason=reason,
        context_mode="none",
    )


def remap_relation_endpoints(
    prediction: GraphIR,
    mapping: Mapping[str, str],
) -> tuple[tuple[str, str, str, str], ...]:
    """Return endpoint mappings without mutating or rewriting the prediction.

    Each row is ``(relation_id, original_source, mapped_source, mapped_target)``.
    The endpoint map is an evaluation-layer artifact; it is not a production
    GraphIR and must never be passed to a production ingestion path.
    """

    entity_ids = {entity.id for entity in prediction.entities}
    if len(mapping) != len(set(mapping)) or len(set(mapping.values())) != len(mapping):
        raise ScoringError("Patient identity endpoint mapping must be one-to-one")
    unknown = set(mapping) - entity_ids
    if unknown:
        raise ScoringError(
            f"identity mapping references unknown prediction entities: {sorted(unknown)}"
        )
    rows: list[tuple[str, str, str, str]] = []
    for index, relation in enumerate(prediction.relations):
        relation_id = relation.id or f"relation_{index}"
        rows.append(
            (
                relation_id,
                mapping.get(relation.source, relation.source),
                mapping.get(relation.target, relation.target),
                relation.relation,
            )
        )
    return tuple(rows)


def audit_content_preservation(
    prediction_before: GraphIR,
    prediction_after: GraphIR,
    gold_before: GoldRecord | None = None,
    gold_after: GoldRecord | None = None,
) -> ContentPreservationAudit:
    """Audit an adapter boundary using explicit before/after snapshots.

    A caller must provide both Gold snapshots to make a Gold-preservation claim.
    Comparing a Gold object with a copy made inside this function would be a
    tautological assertion and is intentionally not supported.
    """

    before = prediction_before.model_dump(mode="json")
    after = prediction_after.model_dump(mode="json")
    changed: list[str] = []
    for index, (before_entity, after_entity) in enumerate(
        zip(prediction_before.entities, prediction_after.entities)
    ):
        before_fields = before_entity.model_dump(mode="json")
        after_fields = after_entity.model_dump(mode="json")
        for field in before_fields:
            if before_fields[field] != after_fields.get(field):
                changed.append(f"entities[{index}].{field}")
    for index, (before_relation, after_relation) in enumerate(
        zip(prediction_before.relations, prediction_after.relations)
    ):
        if before_relation.model_dump(mode="json") != after_relation.model_dump(mode="json"):
            changed.append(f"relations[{index}]")
    prediction_unchanged = before == after
    gold_snapshot_supplied = gold_before is not None or gold_after is not None
    gold_unchanged = bool(
        gold_before is not None
        and gold_after is not None
        and gold_before.model_dump(mode="json") == gold_after.model_dump(mode="json")
    )
    gold_values = {
        value
        for entity in (gold_before.entities if gold_before is not None else ())
        for value in (entity.mention, entity.canonical_name)
        if value is not None
    }
    gold_fields_copied = False
    for before_entity, after_entity in zip(
        prediction_before.entities, prediction_after.entities
    ):
        for field in ("surface_form", "canonical_name", "concept_id"):
            before_value = getattr(before_entity, field)
            after_value = getattr(after_entity, field)
            if (
                before_value != after_value
                and isinstance(after_value, str)
                and after_value in gold_values
            ):
                gold_fields_copied = True
    return ContentPreservationAudit(
        prediction_entity_ids=tuple(entity.id for entity in prediction_before.entities),
        prediction_content_unchanged=prediction_unchanged,
        gold_content_unchanged=gold_unchanged,
        gold_fields_copied_into_prediction=gold_fields_copied,
        relation_endpoint_mapping_only=not any(
            field.startswith("entities[") for field in changed
        ),
        changed_prediction_fields=tuple(changed),
        limitations=(
            "Gold preservation is verified only when both explicit Gold snapshots are supplied",
            "value equality cannot detect a copy when Gold and prediction already contain "
            "identical text",
            f"gold_snapshot_supplied={gold_snapshot_supplied}",
        ),
    )


def hardened_graph_correctness(
    score: GraphPairScore | None,
    *,
    scorer_applicable: bool | None = None,
) -> GraphCorrectnessDecision:
    """Apply the hardened graph-correctness applicability guard.

    Scientific graph correctness is content correctness for a scoreable,
    successfully generated and parsed graph.  Operational graph correctness
    additionally requires an operationally valid prediction.  This preserves
    a useful distinction for scoreable but ontology-invalid diagnostics while
    preventing failures and scorer-inapplicable rows from becoming correct.
    """

    if score is None:
        return GraphCorrectnessDecision(
            sample_id="unknown",
            outcome="missing_score",
            generation_success=False,
            parse_success=False,
            scorer_applicable=False,
            entity_counts_zero=False,
            relation_counts_zero=False,
            scientific_graph_correct=False,
            operationally_valid=False,
            operational_graph_correct=False,
            reason="no score is available",
        )
    success = score.outcome in {
        PredictionOutcome.SUCCESS,
        PredictionOutcome.SUCCESSFUL_EMPTY_GRAPH,
    }
    generation_success = score.outcome not in {
        PredictionOutcome.GENERATION_ERROR,
        PredictionOutcome.MISSING_PREDICTION,
    }
    parse_success = score.outcome not in {
        PredictionOutcome.GENERATION_ERROR,
        PredictionOutcome.MALFORMED_JSON,
        PredictionOutcome.MISSING_PREDICTION,
    }
    graph_metric = score.graph_metrics.get("graph_exact_match_v1")
    entity_metric = score.entity_metrics.get("entity_full_f1_v1")
    relation_metric = score.relation_metrics.get("relation_full_f1_v1")
    # Scorer applicability is the ability to evaluate the extraction pair.  It
    # is deliberately distinct from graph-exactness applicability: a graph can
    # be successfully parsed and have applicable entity/relation counts while
    # graph exactness is NOT_EVALUABLE because a required assertion/context
    # field is absent from the frozen Gold/GraphIR contract.  The old guard
    # conflated these dimensions by requiring every metric (including the
    # graph-level metric) to be APPLICABLE, which incorrectly marked the six
    # zero-error extraction diagnostics as scorer-inapplicable.
    inferred_applicable = bool(
        generation_success
        and parse_success
        and entity_metric is not None
        and relation_metric is not None
        and entity_metric.status is MetricStatus.APPLICABLE
        and relation_metric.status is MetricStatus.APPLICABLE
    )
    applicable = inferred_applicable if scorer_applicable is None else scorer_applicable
    entity_zero = bool(
        entity_metric and entity_metric.counts.fp == 0 and entity_metric.counts.fn == 0
    )
    relation_zero = bool(
        relation_metric and relation_metric.counts.fp == 0 and relation_metric.counts.fn == 0
    )
    scientific = bool(
        success
        and parse_success
        and applicable
        and entity_zero
        and relation_zero
        and graph_metric is not None
        and graph_metric.status is MetricStatus.APPLICABLE
        and score.graph_exact_match is True
    )
    operationally_valid = score.outcome in {
        PredictionOutcome.SUCCESS,
        PredictionOutcome.SUCCESSFUL_EMPTY_GRAPH,
    }
    operational = scientific and operationally_valid
    if not generation_success:
        reason = "prediction generation failed"
    elif not parse_success:
        reason = "prediction parsing failed"
    elif not applicable:
        reason = "scorer applicability was not established"
    elif not entity_zero or not relation_zero:
        reason = "entity or relation false-positive/false-negative counts are non-zero"
    elif not scientific:
        reason = "graph exactness condition was not satisfied"
    elif not operationally_valid:
        reason = "scientific graph content was scoreable but operational status was invalid"
    else:
        reason = "applicable successful exact graph"
    return GraphCorrectnessDecision(
        sample_id=score.sample_id,
        outcome=score.outcome.value,
        generation_success=generation_success,
        parse_success=parse_success,
        scorer_applicable=applicable,
        entity_counts_zero=entity_zero,
        relation_counts_zero=relation_zero,
        scientific_graph_correct=scientific,
        operationally_valid=operationally_valid,
        operational_graph_correct=operational,
        reason=reason,
    )


__all__ = [
    "ContentPreservationAudit",
    "EntityIdentifierExtraction",
    "GENERIC_PATIENT_LABELS",
    "GraphCorrectnessDecision",
    "GraphIdentifierAudit",
    "HARDENED_CONTEXT_DIAGNOSTIC_POLICY",
    "HARDENED_EXPLICIT_IDENTITY_POLICY",
    "HARDENED_STRICT_POLICY",
    "HARDENING_CONTRACT_VERSION",
    "IdentityAlignmentResult",
    "IdentityMapping",
    "IdentifierEvidence",
    "IdentifierEvidenceSource",
    "PatientIdentifierContract",
    "PATIENT_IDENTIFIER_TAXONOMY_VERSION",
    "align_patient_identity",
    "audit_content_preservation",
    "audit_graph_patient_identifiers",
    "extract_patient_identifier",
    "hardened_graph_correctness",
    "normalize_patient_identifier",
    "remap_relation_endpoints",
]
