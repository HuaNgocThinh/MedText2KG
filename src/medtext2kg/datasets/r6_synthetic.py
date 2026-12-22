"""Preparation-only tooling for fresh R6 synthetic development fixtures.

This module never loads a model and never promotes generated candidate
references to human Gold. Persisted output requires an explicit external root.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from medtext2kg.evaluation.gold_contract import (
    GOLD_CONTRACT_ID,
    GOLD_CONTRACT_VERSION,
    AnnotationProvenance,
    ClinicalContext,
    ConceptMapping,
    EvidenceAnnotation,
    GoldDataset,
    GoldEntity,
    GoldRecord,
    GoldRelation,
    SourceDocument,
    TextSpan,
)
from medtext2kg.evaluation.gold_validator import GoldDatasetValidator
from medtext2kg.ontology.r3_schema import (
    R3_ENTITY_TYPES,
    R3_RELATION_ENDPOINTS,
    load_r3_ontology,
)
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from medtext2kg.validation.ontology_validator import OntologyValidator

R6_DATASET_ID = "r6_synthetic_dev_fixture_v1"
R6_DATASET_VERSION = "0.1.0"
R6_GENERATOR_VERSION = "r6_synthetic_author_v1"
R6_GUIDELINE_VERSION = "r6_synthetic_annotation_guideline_v1_draft"
R6_ONTOLOGY_ID = "r3_ontology_v1"
R6_ONTOLOGY_VERSION = "3.0.0"
R6_SPEC_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "benchmarks" / "r6_synthetic_dev_v1.json"
)
R6_GUIDELINE_PATH = (
    Path(__file__).resolve().parents[3]
    / "configs"
    / "benchmarks"
    / "r6_synthetic_annotation_guideline_v1_draft.md"
)
_ENTITY_TYPES = frozenset(R3_ENTITY_TYPES)
_RELATION_ENDPOINTS = {
    str(name): (str(domain), str(range)) for name, domain, range in R3_RELATION_ENDPOINTS
}


class R6PreparationError(ValueError):
    """A source, annotation, split, or artifact violates the R6 preparation contract."""


class ReviewLifecycle(StrEnum):
    CANDIDATE = "CANDIDATE"
    PENDING_HUMAN_REVIEW = "PENDING_HUMAN_REVIEW"
    HUMAN_REVIEWED = "HUMAN_REVIEWED"
    DISPUTED = "DISPUTED"
    ADJUDICATED = "ADJUDICATED"
    ELIGIBLE_GOLD = "ELIGIBLE_GOLD"
    REJECTED = "REJECTED"


class EntitySpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    annotation_id: str = Field(min_length=1)
    entity_type: str = Field(min_length=1)
    mention: str = Field(min_length=1)
    occurrence_index: int = Field(default=0, ge=0)
    context: ClinicalContext | None = None


class RelationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    annotation_id: str = Field(min_length=1)
    source_entity_id: str = Field(min_length=1)
    target_entity_id: str = Field(min_length=1)
    relation_type: str = Field(min_length=1)
    evidence_text: str = Field(min_length=1)
    evidence_occurrence_index: int = Field(default=0, ge=0)
    negated: bool = False
    temporal: str | None = None
    properties: dict[str, Any] = Field(default_factory=dict)
    context: ClinicalContext | None = None


class UnsupportedMentionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    mention: str = Field(min_length=1)
    occurrence_index: int = Field(default=0, ge=0)
    reason: str = Field(min_length=1)


class ScenarioSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    document_id: str = Field(min_length=1)
    patient_id: str | None = None
    scenario_family_id: str = Field(min_length=1)
    categories: tuple[str, ...] = Field(min_length=1)
    source_text: str = Field(min_length=1)
    entities: tuple[EntitySpec, ...] = ()
    relations: tuple[RelationSpec, ...] = ()
    unsupported_mentions: tuple[UnsupportedMentionSpec, ...] = ()

    @model_validator(mode="after")
    def validate_local_references(self) -> Self:
        entity_ids = [item.annotation_id for item in self.entities]
        if len(entity_ids) != len(set(entity_ids)):
            raise ValueError("entity annotation IDs must be unique within a scenario")
        relation_ids = [item.annotation_id for item in self.relations]
        if len(relation_ids) != len(set(relation_ids)):
            raise ValueError("relation annotation IDs must be unique within a scenario")
        entity_id_set = set(entity_ids)
        missing = sorted(
            {
                endpoint
                for relation in self.relations
                for endpoint in (relation.source_entity_id, relation.target_entity_id)
                if endpoint not in entity_id_set
            }
        )
        if missing:
            raise ValueError(f"relation endpoints are absent from entities: {missing}")
        return self


class R6DatasetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    dataset_id: Literal["r6_synthetic_dev_fixture_v1"]
    dataset_version: str
    fixture_status: Literal["DEVELOPMENT_FIXTURE_ONLY"]
    generator_version: Literal["r6_synthetic_author_v1"]
    gold_contract_id: Literal["r5_05_gold_validation_contract_v1"]
    gold_contract_version: Literal["1.0.0"]
    guideline_version: str
    ontology_id: Literal["r3_ontology_v1"]
    ontology_version: Literal["3.0.0"]
    random_seed: int | None
    scenarios: tuple[ScenarioSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_population(self) -> Self:
        document_ids = [item.document_id for item in self.scenarios]
        family_ids = [item.scenario_family_id for item in self.scenarios]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("document IDs must be unique")
        if len(family_ids) != len(set(family_ids)):
            raise ValueError("development fixtures must use fresh, unique scenario families")
        return self


class SourceRegistryRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    dataset_id: str
    dataset_version: str
    document_id: str
    synthetic_patient_id: str | None
    scenario_family_id: str
    guideline_version: str
    guideline_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    parent_lineage_id: str | None = None
    transformation_lineage_id: str | None = None
    categories: tuple[str, ...]
    authoring_method: Literal["manually_authored_scenario_spec"]
    generator_version: str
    random_seed: int | None
    source_text: str
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split_role: Literal["development_fixture"] = "development_fixture"
    lifecycle_status: ReviewLifecycle


class GroupedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    document_id: str = Field(min_length=1)
    source_text: str
    role: Literal["development_fixture", "development", "pilot", "future_sealed_test"]
    patient_id: str | None = None
    scenario_family_id: str | None = None
    parent_lineage_id: str | None = None
    transformation_lineage_id: str | None = None


class ReviewEvidence(BaseModel):
    """A typed receipt for real review; fixture receipts can never promote Gold."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    reviewer_id: str = Field(min_length=1)
    guideline_version: str = Field(min_length=1)
    reviewed_at: datetime
    independent: bool
    fixture_only: bool = False
    adjudication_decision: Literal["accept", "modify", "reject"] | None = None


class EligibilityDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    eligible: bool
    lifecycle_state: ReviewLifecycle
    blockers: tuple[str, ...] = ()


class AnnotationEntitySubmission(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    annotation_id: str = Field(min_length=1)
    entity_type: str = Field(min_length=1)
    mention: str = Field(min_length=1)
    span: TextSpan
    context: ClinicalContext | None = None


class AnnotationRelationSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    annotation_id: str = Field(min_length=1)
    source_entity_id: str = Field(min_length=1)
    target_entity_id: str = Field(min_length=1)
    relation_type: str = Field(min_length=1)
    evidence_text: str = Field(min_length=1)
    evidence_span: TextSpan
    negated: bool = False
    temporal: str | None = None
    properties: dict[str, Any] = Field(default_factory=dict)
    context: ClinicalContext | None = None


class AnnotationSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    document_id: str = Field(min_length=1)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reviewer_id: str = Field(min_length=1)
    guideline_version: str = Field(min_length=1)
    guideline_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    submitted_at: datetime
    fixture_only: bool = False
    entities: tuple[AnnotationEntitySubmission, ...] = ()
    relations: tuple[AnnotationRelationSubmission, ...] = ()

    @model_validator(mode="after")
    def validate_annotation_structure(self) -> Self:
        entity_ids = [item.annotation_id for item in self.entities]
        relation_ids = [item.annotation_id for item in self.relations]
        if len(entity_ids) != len(set(entity_ids)):
            raise ValueError("entity annotation IDs must be unique within a submission")
        if len(relation_ids) != len(set(relation_ids)):
            raise ValueError("relation annotation IDs must be unique within a submission")

        invalid_types = sorted({item.entity_type for item in self.entities} - _ENTITY_TYPES)
        if invalid_types:
            raise ValueError(f"unsupported entity type(s): {invalid_types}")

        entity_types = {item.annotation_id: item.entity_type for item in self.entities}
        for relation in self.relations:
            endpoints = _RELATION_ENDPOINTS.get(relation.relation_type)
            if endpoints is None:
                raise ValueError(f"unsupported relation type: {relation.relation_type}")
            source_type = entity_types.get(relation.source_entity_id)
            target_type = entity_types.get(relation.target_entity_id)
            if source_type is None or target_type is None:
                raise ValueError("relation endpoints must reference submitted entities")
            if (source_type, target_type) != endpoints:
                raise ValueError(
                    f"{relation.relation_type} expects {endpoints[0]}→{endpoints[1]}, "
                    f"got {source_type}→{target_type}"
                )
        return self


@dataclass(frozen=True, slots=True)
class PreparedDevelopmentFixture:
    spec: R6DatasetSpec
    registry: tuple[SourceRegistryRecord, ...]
    candidate_gold: GoldDataset
    candidate_graphs: tuple[GraphIR, ...]
    candidate_relation_properties: tuple[dict[str, Any], ...]
    gold_validation: tuple[dict[str, Any], ...]
    graph_validation: tuple[dict[str, Any], ...]
    leakage_audit: dict[str, Any]
    ontology_sha256: str
    specification_sha256: str
    guideline_sha256: str
    specification_bytes: bytes
    guideline_bytes: bytes


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def canonical_json_bytes(value: Any) -> bytes:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _line_bytes(values: Iterable[Any]) -> bytes:
    return b"".join(canonical_json_bytes(value) for value in values)


def _find_occurrence(text: str, target: str, occurrence_index: int) -> TextSpan:
    matches = list(re.finditer(re.escape(target), text))
    if occurrence_index >= len(matches):
        raise R6PreparationError(
            f"occurrence {occurrence_index} of {target!r} is absent from source text"
        )
    match = matches[occurrence_index]
    return TextSpan(start=match.start(), end=match.end())


def _validate_scenario_ontology(scenario: ScenarioSpec) -> None:
    entities = {item.annotation_id: item for item in scenario.entities}
    patient_entities = [item for item in scenario.entities if item.entity_type == "Patient"]
    invalid = sorted({item.entity_type for item in scenario.entities} - _ENTITY_TYPES)
    if invalid:
        raise R6PreparationError(f"unsupported entity type(s) in {scenario.document_id}: {invalid}")
    if (scenario.patient_id is None) != (len(patient_entities) == 0):
        raise R6PreparationError(
            f"{scenario.document_id}: synthetic patient ID must match an explicit Patient entity"
        )
    for relation in scenario.relations:
        endpoints = _RELATION_ENDPOINTS.get(relation.relation_type)
        if endpoints is None:
            raise R6PreparationError(
                f"unsupported relation type {relation.relation_type!r} in {scenario.document_id}"
            )
        source, target = entities[relation.source_entity_id], entities[relation.target_entity_id]
        if (source.entity_type, target.entity_type) != endpoints:
            raise R6PreparationError(
                f"{scenario.document_id}:{relation.annotation_id} expects {endpoints[0]}→"
                f"{endpoints[1]}, got {source.entity_type}→{target.entity_type}"
            )


def load_r6_dataset_spec(path: str | Path = R6_SPEC_PATH) -> tuple[R6DatasetSpec, bytes]:
    raw = Path(path).read_bytes()
    try:
        spec = R6DatasetSpec.model_validate_json(raw)
    except (ValidationError, ValueError) as exc:
        raise R6PreparationError(f"invalid R6 scenario specification: {exc}") from exc
    if (
        spec.gold_contract_id != GOLD_CONTRACT_ID
        or spec.gold_contract_version != GOLD_CONTRACT_VERSION
    ):
        raise R6PreparationError("scenario spec does not match the supported Gold contract")
    if spec.guideline_version != R6_GUIDELINE_VERSION:
        raise R6PreparationError("scenario spec references an unsupported annotation guideline")
    ontology = load_r3_ontology()
    if ontology.version != R6_ONTOLOGY_VERSION:
        raise R6PreparationError("loaded R3 ontology version differs from the R6 contract")
    for scenario in spec.scenarios:
        _validate_scenario_ontology(scenario)
    return spec, raw


def _candidate_record(scenario: ScenarioSpec) -> GoldRecord:
    # Conflicting source statements do not prove annotator disagreement.
    status: Literal["pending", "disputed"] = "pending"
    source_hash = sha256_bytes(scenario.source_text.encode("utf-8"))
    entities: list[GoldEntity] = []
    evidence: list[EvidenceAnnotation] = []

    def candidate_provenance(annotation_id: str) -> AnnotationProvenance:
        return AnnotationProvenance(
            annotation_id=annotation_id,
            source_type="machine_generated",
            independence="unknown",
            guideline_version=R6_GUIDELINE_VERSION,
            review_status="pending",
        )

    for entity in scenario.entities:
        span = _find_occurrence(scenario.source_text, entity.mention, entity.occurrence_index)
        evidence_id = f"evidence-entity-{entity.annotation_id}"
        entities.append(
            GoldEntity(
                annotation_id=entity.annotation_id,
                source_document_id=scenario.document_id,
                entity_type=entity.entity_type,
                mention=entity.mention,
                span=span,
                canonical_name=entity.mention,
                concept_mapping=ConceptMapping(status="unavailable"),
                context=entity.context,
                annotation_status=status,
                review_status=status,
                evidence_ids=[evidence_id],
                provenance=candidate_provenance(f"provenance-entity-{entity.annotation_id}"),
            )
        )
        evidence.append(
            EvidenceAnnotation(
                evidence_id=evidence_id,
                source_document_id=scenario.document_id,
                span=span,
                evidence_text=entity.mention,
                entity_annotation_id=entity.annotation_id,
                annotation_status=status,
                review_status=status,
                provenance=candidate_provenance(f"provenance-evidence-{evidence_id}"),
            )
        )

    relations: list[GoldRelation] = []
    for relation in scenario.relations:
        span = _find_occurrence(
            scenario.source_text, relation.evidence_text, relation.evidence_occurrence_index
        )
        evidence_id = f"evidence-relation-{relation.annotation_id}"
        relations.append(
            GoldRelation(
                annotation_id=relation.annotation_id,
                source_document_id=scenario.document_id,
                source_entity_id=relation.source_entity_id,
                target_entity_id=relation.target_entity_id,
                relation_type=relation.relation_type,
                context=relation.context,
                annotation_status=status,
                review_status=status,
                evidence_ids=[evidence_id],
                provenance=candidate_provenance(f"provenance-relation-{relation.annotation_id}"),
            )
        )
        evidence.append(
            EvidenceAnnotation(
                evidence_id=evidence_id,
                source_document_id=scenario.document_id,
                span=span,
                evidence_text=relation.evidence_text,
                relation_annotation_id=relation.annotation_id,
                annotation_status=status,
                review_status=status,
                provenance=candidate_provenance(f"provenance-evidence-{evidence_id}"),
            )
        )

    return GoldRecord(
        sample_id=scenario.document_id,
        source_document_id=scenario.document_id,
        source_document=SourceDocument(
            document_id=scenario.document_id,
            source_text=scenario.source_text,
            source_sha256=source_hash,
        ),
        eligibility="INSUFFICIENT_EVIDENCE",
        annotation_status=status,
        gold_provenance=candidate_provenance(f"provenance-record-{scenario.document_id}"),
        entities=entities,
        relations=relations,
        evidence=evidence,
    )


def _graph_for_scenario(scenario: ScenarioSpec) -> GraphIR:
    node_ids: dict[str, str] = {}
    nodes: dict[str, MedicalEntity] = {}
    for entity in scenario.entities:
        node_id = (
            f"{entity.entity_type.casefold()}:{entity.annotation_id.casefold().replace('_', '-')}"
        )
        node_ids[entity.annotation_id] = node_id
        if entity.entity_type == "Patient":
            if scenario.patient_id is None:
                raise R6PreparationError("Patient entity lacks a synthetic patient ID")
            properties: dict[str, Any] = {"patient_id": scenario.patient_id}
        else:
            properties = {"name": entity.mention, "surface_form": entity.mention}
        nodes[node_id] = MedicalEntity(
            id=node_id,
            type=entity.entity_type,
            surface_form=entity.mention,
            canonical_name=entity.mention,
            properties=properties,
        )
    relations: list[MedicalRelation] = []
    for relation in scenario.relations:
        props = dict(relation.properties)
        props["negated"] = relation.negated
        if relation.temporal is not None:
            props["temporal"] = relation.temporal
        relations.append(
            MedicalRelation(
                id=relation.annotation_id,
                source=node_ids[relation.source_entity_id],
                relation=relation.relation_type,
                target=node_ids[relation.target_entity_id],
                properties=props,
                negated=relation.negated,
                temporal=relation.temporal,
            )
        )
    return GraphIR(
        document_id=scenario.document_id,
        entities=list(nodes.values()),
        relations=relations,
        metadata={
            "dataset_id": R6_DATASET_ID,
            "dataset_version": R6_DATASET_VERSION,
            "scenario_family_id": scenario.scenario_family_id,
            "fixture_status": "DEVELOPMENT_FIXTURE_ONLY",
        },
    )


def _registry_record(
    spec: R6DatasetSpec, scenario: ScenarioSpec, guideline_sha256: str
) -> SourceRegistryRecord:
    return SourceRegistryRecord(
        dataset_id=spec.dataset_id,
        dataset_version=spec.dataset_version,
        document_id=scenario.document_id,
        guideline_version=spec.guideline_version,
        guideline_sha256=guideline_sha256,
        synthetic_patient_id=scenario.patient_id,
        scenario_family_id=scenario.scenario_family_id,
        categories=scenario.categories,
        authoring_method="manually_authored_scenario_spec",
        generator_version=spec.generator_version,
        random_seed=spec.random_seed,
        source_text=scenario.source_text,
        source_sha256=sha256_bytes(scenario.source_text.encode("utf-8")),
        lifecycle_status=ReviewLifecycle.CANDIDATE,
    )


def normalized_text_sha256(text: str) -> str:
    normalized = " ".join(text.casefold().split())
    return sha256_bytes(normalized.encode("utf-8"))


def _group_tokens(record: GroupedDocument) -> tuple[str, ...]:
    tokens = []
    for prefix, value in (
        ("patient", record.patient_id),
        ("family", record.scenario_family_id),
        ("parent", record.parent_lineage_id),
        ("transform", record.transformation_lineage_id),
    ):
        if value:
            tokens.append(f"{prefix}:{value}")
    return tuple(tokens)


def _components(records: tuple[GroupedDocument, ...]) -> tuple[tuple[int, ...], ...]:
    parent = list(range(len(records)))

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[max(root_left, root_right)] = min(root_left, root_right)

    first_for_token: dict[str, int] = {}
    for index, record in enumerate(records):
        for token in _group_tokens(record):
            if token in first_for_token:
                union(index, first_for_token[token])
            else:
                first_for_token[token] = index
    grouped: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        grouped[find(index)].append(index)
    return tuple(tuple(value) for _, value in sorted(grouped.items()))


def assign_grouped_split_roles(
    records: Iterable[GroupedDocument],
    proportions: Mapping[str, float],
    *,
    seed: int,
    allow_future_test: bool = False,
) -> dict[str, str]:
    """Deterministically assign transitive group components, never individual rows."""
    ordered = tuple(records)
    if not ordered:
        raise R6PreparationError("cannot split an empty population")
    if len({item.document_id for item in ordered}) != len(ordered):
        raise R6PreparationError("document IDs must be unique before splitting")
    allowed = {"development", "pilot"}
    if allow_future_test:
        allowed.add("future_sealed_test")
    if not proportions or set(proportions) - allowed:
        raise R6PreparationError("split roles include an unauthorized or unsupported role")
    if any(not isinstance(value, (int, float)) or value <= 0 for value in proportions.values()):
        raise R6PreparationError("split proportions must be positive")
    if abs(sum(proportions.values()) - 1.0) > 1e-9:
        raise R6PreparationError("split proportions must sum to one")

    roles = tuple(sorted(proportions))
    targets = {role: len(ordered) * proportions[role] for role in roles}
    counts = dict.fromkeys(roles, 0)
    assignment: dict[str, str] = {}
    groups = []
    for component in _components(ordered):
        members = tuple(ordered[index] for index in component)
        keys = sorted(token for member in members for token in _group_tokens(member))
        group_key = keys[0] if keys else min(item.document_id for item in members)
        digest = hashlib.sha256(f"{seed}\0{group_key}".encode("utf-8")).hexdigest()
        groups.append((digest, members))
    for _, members in sorted(groups):
        size = len(members)

        def projected_error(role: str) -> tuple[float, str]:
            error = sum(
                ((counts[name] + (size if name == role else 0)) - targets[name]) ** 2
                for name in roles
            )
            tie = hashlib.sha256(f"{seed}\0{role}".encode("utf-8")).hexdigest()
            return error, tie

        selected = min(roles, key=projected_error)
        counts[selected] += size
        for member in members:
            assignment[member.document_id] = selected
    return assignment


def _near_duplicate_candidates(
    records: tuple[GroupedDocument, ...], ngram_size: int = 5
) -> list[dict[str, Any]]:
    """Flag shared exact token n-grams for human review; never classifies duplicates."""
    if ngram_size < 2:
        raise R6PreparationError("review-candidate n-gram size must be at least two tokens")
    token_sets: dict[str, set[tuple[str, ...]]] = {}
    for record in records:
        tokens = " ".join(record.source_text.casefold().split()).split()
        token_sets[record.document_id] = {
            tuple(tokens[index : index + ngram_size])
            for index in range(max(0, len(tokens) - ngram_size + 1))
        }
    candidates = []
    for left_index, left in enumerate(records):
        for right in records[left_index + 1 :]:
            shared = token_sets[left.document_id] & token_sets[right.document_id]
            if shared:
                candidates.append(
                    {
                        "left_document_id": left.document_id,
                        "right_document_id": right.document_id,
                        "shared_token_ngrams": [list(item) for item in sorted(shared)],
                        "classification": "REVIEW_REQUIRED_NOT_AUTO_DUPLICATE",
                    }
                )
    return candidates


def audit_grouped_leakage(records: Iterable[GroupedDocument]) -> dict[str, Any]:
    ordered = tuple(records)
    issues: list[dict[str, Any]] = []
    ids = [item.document_id for item in ordered]
    for document_id, count in sorted(Counter(ids).items()):
        if count > 1:
            issues.append({"code": "DUPLICATE_DOCUMENT_ID", "document_id": document_id})

    for kind, getter in (
        ("EXACT_TEXT_DUPLICATE", lambda item: sha256_bytes(item.source_text.encode("utf-8"))),
        ("NORMALIZED_TEXT_DUPLICATE", lambda item: normalized_text_sha256(item.source_text)),
    ):
        members: dict[str, list[GroupedDocument]] = defaultdict(list)
        for record in ordered:
            members[getter(record)].append(record)
        for digest, group in sorted(members.items()):
            if len(group) > 1:
                issues.append(
                    {
                        "code": kind,
                        "fingerprint": digest,
                        "document_ids": sorted(item.document_id for item in group),
                        "roles": sorted({item.role for item in group}),
                    }
                )

    for component in _components(ordered):
        members = tuple(ordered[index] for index in component)
        roles = sorted({item.role for item in members})
        if len(roles) > 1:
            issues.append(
                {
                    "code": "TRANSITIVE_GROUP_CROSS_SPLIT",
                    "document_ids": sorted(item.document_id for item in members),
                    "roles": roles,
                }
            )

    near = _near_duplicate_candidates(ordered)
    issues.sort(key=lambda item: (item["code"], str(item.get("document_id", ""))))
    return {
        "audit_version": "r6_grouped_leakage_audit_v1",
        "valid": not issues,
        "record_count": len(ordered),
        "duplicate_document_id_count": sum(
            item["code"] == "DUPLICATE_DOCUMENT_ID" for item in issues
        ),
        "exact_text_duplicate_groups": sum(
            item["code"] == "EXACT_TEXT_DUPLICATE" for item in issues
        ),
        "normalized_text_duplicate_groups": sum(
            item["code"] == "NORMALIZED_TEXT_DUPLICATE" for item in issues
        ),
        "transitive_group_cross_split_count": sum(
            item["code"] == "TRANSITIVE_GROUP_CROSS_SPLIT" for item in issues
        ),
        "near_duplicate_review_candidates": near,
        "near_duplicate_rule": (
            "shared exact 5-token n-gram; review candidates only, "
            "not validated duplicate classification"
        ),
        "issues": issues,
        "historical_training_template_overlap": "UNVERIFIED_RESTRICTED_TEST_PAYLOAD_NOT_ACCESSED",
        "model_pretraining_contamination": "UNKNOWN",
    }


def _guideline_identity_blockers(
    source_record: SourceRegistryRecord, guideline_bytes: bytes
) -> tuple[str, ...]:
    try:
        SourceRegistryRecord.model_validate(source_record.model_dump(mode="python"))
    except ValidationError:
        return ("SOURCE_REGISTRY_INVALID",)
    blockers: list[str] = []
    if sha256_bytes(guideline_bytes) != source_record.guideline_sha256:
        blockers.append("ANNOTATION_GUIDELINE_IDENTITY_MISMATCH")
    try:
        guideline_text = guideline_bytes.decode("utf-8")
    except UnicodeDecodeError:
        guideline_text = ""
    approved_status = re.search(
        r"^\*\*Status:\*\* Owner-approved\.$", guideline_text, flags=re.MULTILINE
    )
    first_line = guideline_text.splitlines()[0] if guideline_text else ""
    if (
        source_record.guideline_version not in guideline_text
        or approved_status is None
        or "DRAFT" in first_line.upper()
    ):
        blockers.append("ANNOTATION_GUIDELINE_NOT_APPROVED")
    return tuple(blockers)


def evaluate_gold_eligibility(
    *,
    state: ReviewLifecycle,
    guideline_bytes: bytes,
    initial_reviews: Iterable[ReviewEvidence],
    adjudication: ReviewEvidence | None,
    source_record: SourceRegistryRecord,
    gold_dataset: GoldDataset,
) -> EligibilityDecision:
    try:
        source_record = SourceRegistryRecord.model_validate(source_record.model_dump(mode="python"))
    except ValidationError:
        return EligibilityDecision(
            eligible=False,
            lifecycle_state=state,
            blockers=("SOURCE_REGISTRY_INVALID",),
        )
    reviews = tuple(initial_reviews)
    expected_guideline_version = source_record.guideline_version
    blockers: list[str] = []
    if (
        source_record.dataset_id == R6_DATASET_ID
        or source_record.split_role == "development_fixture"
    ):
        blockers.append("DEVELOPMENT_FIXTURE_INELIGIBLE")
    if sha256_bytes(source_record.source_text.encode("utf-8")) != source_record.source_sha256:
        blockers.append("SOURCE_REGISTRY_CHECKSUM_INVALID")
    blockers.extend(_guideline_identity_blockers(source_record, guideline_bytes))
    matching_records = [
        record for record in gold_dataset.records if record.sample_id == source_record.document_id
    ]
    source_matches_gold = (
        gold_dataset.dataset_id == source_record.dataset_id
        and gold_dataset.dataset_version == source_record.dataset_version
        and len(matching_records) == 1
        and matching_records[0].source_document_id == source_record.document_id
        and matching_records[0].source_document.document_id == source_record.document_id
        and matching_records[0].source_document.source_text == source_record.source_text
        and matching_records[0].source_document.source_sha256 == source_record.source_sha256
    )
    if not source_matches_gold:
        blockers.append("SOURCE_REGISTRY_GOLD_MISMATCH")
    gold_validation = GoldDatasetValidator(load_r3_ontology()).validate(
        gold_dataset.model_dump(mode="python")
    )
    if gold_dataset.eligibility != "ELIGIBLE_VALIDATION" or not gold_validation.is_valid:
        blockers.append("R3_GOLD_VALIDATION_FAILED")
    if state != ReviewLifecycle.ADJUDICATED:
        blockers.append("ANNOTATION_NOT_ADJUDICATED")
    if len(reviews) < 2 or len({item.reviewer_id for item in reviews}) < 2:
        blockers.append("TWO_INDEPENDENT_INITIAL_ANNOTATORS_REQUIRED")
    if any(item.fixture_only or not item.independent for item in reviews):
        blockers.append("INITIAL_REVIEW_PROVENANCE_NOT_INDEPENDENT")
    if any(item.guideline_version != expected_guideline_version for item in reviews):
        blockers.append("INITIAL_REVIEW_GUIDELINE_VERSION_MISMATCH")
    if adjudication is None:
        blockers.append("ADJUDICATOR_EVIDENCE_REQUIRED")
    elif (
        adjudication.fixture_only
        or not adjudication.independent
        or adjudication.adjudication_decision not in {"accept", "modify"}
        or adjudication.reviewer_id in {item.reviewer_id for item in reviews}
        or adjudication.guideline_version != expected_guideline_version
    ):
        blockers.append("ADJUDICATION_PROVENANCE_INVALID")
    return EligibilityDecision(
        eligible=not blockers,
        lifecycle_state=ReviewLifecycle.ELIGIBLE_GOLD if not blockers else state,
        blockers=tuple(dict.fromkeys(blockers)),
    )


def transition_review_lifecycle(
    current: ReviewLifecycle,
    target: ReviewLifecycle,
    *,
    initial_reviews: Iterable[ReviewEvidence] = (),
    adjudication: ReviewEvidence | None = None,
    source_record: SourceRegistryRecord | None = None,
    guideline_bytes: bytes | None = None,
    gold_dataset: GoldDataset | None = None,
    disagreement_confirmed: bool = False,
    rejection_reason: str | None = None,
) -> ReviewLifecycle:
    """Validate one evidence-backed lifecycle transition without creating evidence."""
    reviews = tuple(initial_reviews)
    if current == ReviewLifecycle.CANDIDATE and target == ReviewLifecycle.PENDING_HUMAN_REVIEW:
        return target

    if target == ReviewLifecycle.REJECTED and current != ReviewLifecycle.ELIGIBLE_GOLD:
        if not rejection_reason or not rejection_reason.strip():
            raise R6PreparationError("rejection requires an explicit reason")
        return target

    initial_review_transition = (
        current == ReviewLifecycle.PENDING_HUMAN_REVIEW
        and target in {ReviewLifecycle.HUMAN_REVIEWED, ReviewLifecycle.DISPUTED}
    ) or (current == ReviewLifecycle.HUMAN_REVIEWED and target == ReviewLifecycle.DISPUTED)
    if initial_review_transition:
        if source_record is None or guideline_bytes is None:
            raise R6PreparationError(
                "review transitions require the source registry and guideline bytes"
            )
        guideline_blockers = _guideline_identity_blockers(source_record, guideline_bytes)
        reviewer_ids = {item.reviewer_id for item in reviews}
        if (
            guideline_blockers
            or len(reviews) < 2
            or len(reviewer_ids) < 2
            or any(item.fixture_only or not item.independent for item in reviews)
            or any(item.guideline_version != source_record.guideline_version for item in reviews)
        ):
            raise R6PreparationError(
                "two independent reviews under an approved guideline are required"
            )
        if target == ReviewLifecycle.DISPUTED and not disagreement_confirmed:
            raise R6PreparationError("DISPUTED requires an explicit annotation disagreement")
        if target == ReviewLifecycle.HUMAN_REVIEWED and disagreement_confirmed:
            raise R6PreparationError("a confirmed disagreement must enter DISPUTED")
        return target

    if (
        current in {ReviewLifecycle.HUMAN_REVIEWED, ReviewLifecycle.DISPUTED}
        and target == ReviewLifecycle.ADJUDICATED
    ):
        if source_record is None or guideline_bytes is None:
            raise R6PreparationError(
                "adjudication transitions require the source registry and guideline bytes"
            )
        guideline_blockers = _guideline_identity_blockers(source_record, guideline_bytes)
        if (
            guideline_blockers
            or adjudication is None
            or adjudication.fixture_only
            or not adjudication.independent
            or adjudication.guideline_version != source_record.guideline_version
            or adjudication.adjudication_decision not in {"accept", "modify"}
            or adjudication.reviewer_id in {item.reviewer_id for item in reviews}
        ):
            raise R6PreparationError("valid independent adjudicator evidence is required")
        return target

    if current == ReviewLifecycle.ADJUDICATED and target == ReviewLifecycle.ELIGIBLE_GOLD:
        if source_record is None or gold_dataset is None or guideline_bytes is None:
            raise R6PreparationError(
                "Gold eligibility requires source, guideline bytes and complete Gold dataset"
            )
        decision = evaluate_gold_eligibility(
            state=current,
            guideline_bytes=guideline_bytes,
            initial_reviews=reviews,
            adjudication=adjudication,
            source_record=source_record,
            gold_dataset=gold_dataset,
        )
        if not decision.eligible:
            raise R6PreparationError("Gold eligibility blocked: " + ", ".join(decision.blockers))
        return target

    raise R6PreparationError(f"unsupported lifecycle transition: {current} -> {target}")


def import_annotation_submissions(
    path: str | Path,
    registry: Iterable[SourceRegistryRecord],
) -> tuple[AnnotationSubmission, ...]:
    registry_records = tuple(registry)
    source_ids = [item.document_id for item in registry_records]
    if len(source_ids) != len(set(source_ids)):
        raise R6PreparationError("source registry document IDs must be unique")
    source_by_id = {item.document_id: item for item in registry_records}
    if not source_by_id:
        raise R6PreparationError("annotation import requires a source registry")
    imported: list[AnnotationSubmission] = []
    seen: set[tuple[str, str]] = set()
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            submission = AnnotationSubmission.model_validate_json(line)
        except (ValidationError, ValueError) as exc:
            raise R6PreparationError(
                f"invalid annotation submission at line {line_number}: {exc}"
            ) from exc
        source = source_by_id.get(submission.document_id)
        if source is None:
            raise R6PreparationError(f"unknown annotation document {submission.document_id!r}")
        if submission.source_sha256 != source.source_sha256:
            raise R6PreparationError(f"source checksum mismatch for {submission.document_id}")
        if sha256_bytes(source.source_text.encode("utf-8")) != source.source_sha256:
            raise R6PreparationError(
                f"source registry checksum mismatch for {submission.document_id}"
            )
        if submission.guideline_version != source.guideline_version:
            raise R6PreparationError(f"guideline version mismatch for {submission.document_id}")
        if submission.guideline_sha256 != source.guideline_sha256:
            raise R6PreparationError(f"guideline checksum mismatch for {submission.document_id}")
        key = (submission.document_id, submission.reviewer_id)
        if key in seen:
            raise R6PreparationError("a reviewer submitted more than once for one document")
        seen.add(key)
        text = source.source_text
        for entity in submission.entities:
            if (
                entity.span.start < 0
                or entity.span.end <= entity.span.start
                or entity.span.end > len(text)
                or text[entity.span.start : entity.span.end] != entity.mention
            ):
                raise R6PreparationError(
                    f"entity evidence mismatch in {submission.document_id}:{entity.annotation_id}"
                )
        for relation in submission.relations:
            if (
                relation.evidence_span.start < 0
                or relation.evidence_span.end <= relation.evidence_span.start
                or relation.evidence_span.end > len(text)
                or text[relation.evidence_span.start : relation.evidence_span.end]
                != relation.evidence_text
            ):
                raise R6PreparationError(
                    "relation evidence mismatch in "
                    f"{submission.document_id}:{relation.annotation_id}"
                )
        imported.append(submission)
    return tuple(imported)


def _annotation_package_files(
    registry: tuple[SourceRegistryRecord, ...], guideline_bytes: bytes
) -> dict[str, bytes]:
    if not registry:
        raise R6PreparationError("cannot export an empty annotation package")
    if any(
        item.guideline_version != R6_GUIDELINE_VERSION
        or item.guideline_sha256 != sha256_bytes(guideline_bytes)
        for item in registry
    ):
        raise R6PreparationError("annotation guideline identity differs from source registry")
    source_documents = [
        {
            "dataset_id": item.dataset_id,
            "dataset_version": item.dataset_version,
            "document_id": item.document_id,
            "synthetic_patient_id": item.synthetic_patient_id,
            "scenario_family_id": item.scenario_family_id,
            "categories": list(item.categories),
            "source_text": item.source_text,
            "source_sha256": item.source_sha256,
        }
        for item in registry
    ]
    blank_tasks = [
        {
            "document_id": item.document_id,
            "source_sha256": item.source_sha256,
            "guideline_version": item.guideline_version,
            "guideline_sha256": item.guideline_sha256,
            "annotator_id": None,
            "submitted_at": None,
            "entities": [],
            "relations": [],
            "annotation_status": "pending",
        }
        for item in registry
    ]
    # Candidate graphs and expected labels are deliberately absent from this package.
    return {
        "source_documents.jsonl": _line_bytes(source_documents),
        "blank_annotation_tasks.jsonl": _line_bytes(blank_tasks),
        "annotation_guideline_v1_draft.md": guideline_bytes,
        "README.md": (
            "# R6 synthetic annotation package (DRAFT)\n\n"
            "Development fixtures only. Do not treat these records as Gold. "
            "Initial annotators must not receive candidate references, expected graphs, "
            "or model outputs.\n"
        ).encode("utf-8"),
    }


def _ensure_external_root(output_root: str | Path) -> Path:
    raw_path = Path(output_root).expanduser()
    if raw_path.is_symlink():
        raise R6PreparationError("artifact root must not be a symlink")
    resolved = raw_path.resolve()
    repository = Path(__file__).resolve().parents[3]
    if resolved == repository or repository in resolved.parents:
        raise R6PreparationError("dataset artifacts must be written outside the repository")
    return resolved


def _write_file_exclusive(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as destination:
            descriptor = None
            destination.write(payload)
            destination.flush()
            os.fsync(destination.fileno())
    except FileExistsError as exc:
        raise R6PreparationError(f"refusing to overwrite existing artifact: {path}") from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)


def prepare_development_fixture(
    *,
    spec_path: str | Path = R6_SPEC_PATH,
    guideline_path: str | Path = R6_GUIDELINE_PATH,
) -> PreparedDevelopmentFixture:
    spec, spec_bytes = load_r6_dataset_spec(spec_path)
    guideline_bytes = Path(guideline_path).read_bytes()
    guideline_text = guideline_bytes.decode("utf-8")
    if R6_GUIDELINE_VERSION not in guideline_text:
        raise R6PreparationError("annotation guideline does not declare its version")
    root = Path(__file__).resolve().parents[3]
    ontology_path = root / "configs" / "ontology" / "r3_ontology_v1.yaml"
    guideline_sha256 = sha256_bytes(guideline_bytes)
    registry = tuple(
        _registry_record(spec, scenario, guideline_sha256) for scenario in spec.scenarios
    )
    candidate_gold = GoldDataset(
        contract_id=GOLD_CONTRACT_ID,
        contract_version=GOLD_CONTRACT_VERSION,
        dataset_id=spec.dataset_id,
        dataset_version=spec.dataset_version,
        split="validation",
        eligibility="INSUFFICIENT_EVIDENCE",
        duplicate_relation_policy="reject",
        span_overlap_policy="allow_distinct_annotations",
        records=[_candidate_record(scenario) for scenario in spec.scenarios],
    )
    ontology = load_r3_ontology()
    gold_validator = GoldDatasetValidator(ontology)
    gold_results = []
    for record in candidate_gold.records:
        one_record = candidate_gold.model_copy(update={"records": [record]})
        result = gold_validator.validate(one_record)
        errors = [item.code for item in result.errors]
        unexpected_errors = sorted(set(errors) - {"MACHINE_GENERATED_NOT_GOLD"})
        if unexpected_errors:
            raise R6PreparationError(
                f"candidate Gold has structural errors for {record.sample_id}: {unexpected_errors}"
            )
        gold_results.append(
            {
                "document_id": record.source_document_id,
                "structural_checks_passed": not unexpected_errors,
                "gold_validator_rejected_candidate": "MACHINE_GENERATED_NOT_GOLD" in errors,
                "error_count": len(result.errors),
                "warning_count": len(result.warnings),
                "warning_codes": [item.code for item in result.warnings],
                "error_codes": errors,
                "eligibility": "INSUFFICIENT_EVIDENCE",
            }
        )

    graphs = tuple(_graph_for_scenario(scenario) for scenario in spec.scenarios)
    graph_validator = OntologyValidator(ontology)
    graph_results = []
    for graph in graphs:
        result = graph_validator.validate(graph)
        if not result.is_valid:
            raise R6PreparationError(
                f"candidate GraphIR failed R3 validation for {graph.document_id}: "
                f"{[item.code for item in result.errors]}"
            )
        graph_results.append({"document_id": graph.document_id, "valid": True, "error_count": 0})

    properties = tuple(
        {
            "document_id": scenario.document_id,
            "relation_annotation_id": relation.annotation_id,
            "properties": relation.properties,
            "candidate_only": True,
        }
        for scenario in spec.scenarios
        for relation in scenario.relations
        if relation.properties
    )
    audit_records = tuple(
        GroupedDocument(
            document_id=item.document_id,
            source_text=item.source_text,
            role="development_fixture",
            patient_id=item.synthetic_patient_id,
            scenario_family_id=item.scenario_family_id,
            parent_lineage_id=item.parent_lineage_id,
            transformation_lineage_id=item.transformation_lineage_id,
        )
        for item in registry
    )
    return PreparedDevelopmentFixture(
        spec=spec,
        registry=registry,
        candidate_gold=candidate_gold,
        candidate_graphs=graphs,
        candidate_relation_properties=properties,
        gold_validation=tuple(gold_results),
        graph_validation=tuple(graph_results),
        leakage_audit=audit_grouped_leakage(audit_records),
        ontology_sha256=sha256_file(ontology_path),
        specification_sha256=sha256_bytes(spec_bytes),
        guideline_sha256=sha256_bytes(guideline_bytes),
        specification_bytes=spec_bytes,
        guideline_bytes=guideline_bytes,
    )


def export_annotation_package(
    output_dir: str | Path,
    registry: Iterable[SourceRegistryRecord],
    *,
    guideline_path: str | Path = R6_GUIDELINE_PATH,
) -> dict[str, str]:
    ordered = tuple(registry)
    if not ordered:
        raise R6PreparationError("cannot export an empty annotation package")
    files = _annotation_package_files(ordered, Path(guideline_path).read_bytes())
    destination = _ensure_external_root(output_dir)
    if destination.exists():
        raise R6PreparationError(f"refusing to overwrite annotation package: {destination}")
    checksums = {name: sha256_bytes(content) for name, content in sorted(files.items())}
    manifest = {
        "package_id": "r6_synthetic_annotation_package_v1",
        "dataset_id": R6_DATASET_ID,
        "dataset_version": R6_DATASET_VERSION,
        "status": "DRAFT_DEVELOPMENT_FIXTURES_ONLY",
        "contains_candidate_references": False,
        "contains_model_predictions": False,
        "guideline_version": R6_GUIDELINE_VERSION,
        "files": checksums,
    }
    for name, content in files.items():
        _write_file_exclusive(destination / name, content)
    manifest_bytes = canonical_json_bytes(manifest)
    _write_file_exclusive(destination / "package_manifest.json", manifest_bytes)
    checksums["package_manifest.json"] = sha256_bytes(manifest_bytes)
    return checksums


def prepare_development_artifacts(
    output_root: str | Path,
    *,
    spec_path: str | Path = R6_SPEC_PATH,
    guideline_path: str | Path = R6_GUIDELINE_PATH,
    prepared_fixture: PreparedDevelopmentFixture | None = None,
) -> Path:
    root = _ensure_external_root(output_root)
    fixture = prepared_fixture or prepare_development_fixture(
        spec_path=spec_path, guideline_path=guideline_path
    )
    destination = root / fixture.spec.dataset_id / fixture.spec.dataset_version
    if destination.exists():
        raise R6PreparationError(f"refusing to overwrite existing dataset artifacts: {destination}")

    category_counts = Counter(
        category for item in fixture.spec.scenarios for category in item.categories
    )
    entity_support = Counter(
        entity.entity_type for scenario in fixture.spec.scenarios for entity in scenario.entities
    )
    relation_support = Counter(
        relation.relation_type
        for scenario in fixture.spec.scenarios
        for relation in scenario.relations
    )
    lifecycle_counts = Counter(item.lifecycle_status.value for item in fixture.registry)
    generator_path = Path(__file__).resolve()
    generator_script_path = (
        generator_path.parents[3] / "scripts" / "prepare_r6_synthetic_dataset.py"
    )
    outputs: dict[str, bytes] = {
        "scenario_specification.json": fixture.specification_bytes,
        "source_registry.jsonl": _line_bytes(fixture.registry),
        "candidate_reference_gold_contract.json": canonical_json_bytes(fixture.candidate_gold),
        "development_candidate_graphs.jsonl": _line_bytes(fixture.candidate_graphs),
        "candidate_relation_properties.jsonl": _line_bytes(fixture.candidate_relation_properties),
        "gold_validation_audit.jsonl": _line_bytes(fixture.gold_validation),
        "graph_validation_audit.jsonl": _line_bytes(fixture.graph_validation),
        "leakage_audit.json": canonical_json_bytes(fixture.leakage_audit),
    }
    package_files = _annotation_package_files(fixture.registry, fixture.guideline_bytes)
    package_manifest = {
        "package_id": "r6_synthetic_annotation_package_v1",
        "dataset_id": fixture.spec.dataset_id,
        "dataset_version": fixture.spec.dataset_version,
        "status": "DRAFT_DEVELOPMENT_FIXTURES_ONLY",
        "contains_candidate_references": False,
        "contains_model_predictions": False,
        "guideline_version": fixture.spec.guideline_version,
        "files": {name: sha256_bytes(value) for name, value in sorted(package_files.items())},
    }
    for name, content in package_files.items():
        outputs[f"annotation_package/{name}"] = content
    outputs["annotation_package/package_manifest.json"] = canonical_json_bytes(package_manifest)
    artifact_manifest = {
        "manifest_id": "r6_synthetic_dataset_manifest_v1",
        "dataset_id": fixture.spec.dataset_id,
        "dataset_version": fixture.spec.dataset_version,
        "fixture_status": fixture.spec.fixture_status,
        "split_roles_created": ["development_fixture"],
        "pilot_population_created": False,
        "future_r7_test_created": False,
        "ontology": {
            "id": fixture.spec.ontology_id,
            "version": fixture.spec.ontology_version,
            "sha256": fixture.ontology_sha256,
        },
        "gold_contract": {
            "id": fixture.spec.gold_contract_id,
            "version": fixture.spec.gold_contract_version,
        },
        "guideline": {
            "version": fixture.spec.guideline_version,
            "status": "DRAFT_NOT_OWNER_APPROVED",
            "path": Path(guideline_path).name,
            "sha256": fixture.guideline_sha256,
        },
        "generator": {
            "version": fixture.spec.generator_version,
            "module": "src/medtext2kg/datasets/r6_synthetic.py",
            "module_sha256": sha256_file(generator_path),
            "cli": "scripts/prepare_r6_synthetic_dataset.py",
            "cli_sha256": sha256_file(generator_script_path),
        },
        "source_specification": {
            "path": Path(spec_path).name,
            "sha256": fixture.specification_sha256,
        },
        "source_registry_sha256": sha256_bytes(outputs["source_registry.jsonl"]),
        "scenario_family_ids": sorted({item.scenario_family_id for item in fixture.registry}),
        "split_policy": {
            "status": "DEVELOPMENT_FIXTURES_ONLY_NO_POPULATION_SPLIT_ASSIGNED",
            "group_keys": [
                "synthetic_patient_id",
                "scenario_family_id",
                "parent_lineage_id",
                "transformation_lineage_id",
            ],
            "assignment": (
                "Deterministic hash-ordered transitive groups and greedy squared-deviation "
                "allocation; final seed and allocation require R6-04 approval."
            ),
            "future_test_population_created": False,
        },
        "population_contract": {
            "development": "bounded_fixture_only",
            "pilot": "contract_prepared_population_not_created",
            "future_r7_sealed_test": (
                "not_created; authorized custodian and external storage required"
            ),
        },
        "specification_sha256": fixture.specification_sha256,
        "seed": fixture.spec.random_seed,
        "counts": {
            "development_fixture_documents": len(fixture.registry),
            "scenario_families": len({item.scenario_family_id for item in fixture.registry}),
            "candidate_references": len(fixture.candidate_gold.records),
            "unsupported_mentions": sum(
                len(scenario.unsupported_mentions) for scenario in fixture.spec.scenarios
            ),
            "human_reviewed": 0,
            "adjudicated": 0,
            "eligible_gold": 0,
            "lifecycle": dict(sorted(lifecycle_counts.items())),
            "entities_by_type": dict(sorted(entity_support.items())),
            "relations_by_type": dict(sorted(relation_support.items())),
            "scenario_categories": dict(sorted(category_counts.items())),
        },
        "gold_validation": {
            "structural_checks_passed": all(
                item["structural_checks_passed"] for item in fixture.gold_validation
            ),
            "gold_validator_rejected_all_candidates": all(
                item["gold_validator_rejected_candidate"] for item in fixture.gold_validation
            ),
            "candidate_eligibility": "INSUFFICIENT_EVIDENCE",
            "excluded_from_scoring": {
                "development_fixtures": len(fixture.registry),
                "machine_prepared_candidate_references": len(fixture.candidate_gold.records),
                "reason": (
                    "No independent human annotation or adjudication exists; fixture and "
                    "candidate labels are not Gold."
                ),
            },
        },
        "graph_validation": {
            "ontology_passed": all(item["valid"] for item in fixture.graph_validation)
        },
        "leakage_audit": fixture.leakage_audit,
        "historical_payload_overlap": {
            "project_template_marker_review": "See bounded source comparison in local report.",
            "consumed_or_sealed_payloads": "UNVERIFIED_NOT_ACCESSED",
        },
        "model_pretraining_contamination": "UNKNOWN",
        "files": {name: sha256_bytes(content) for name, content in sorted(outputs.items())},
        "future_test_contract": {
            "status": "NOT_CREATED",
            "owner_approved_custodian_required": True,
            "owner_approved_external_storage_required": True,
            "test_content_excluded_from_model_development": True,
        },
        "reproduction": (
            "python scripts/prepare_r6_synthetic_dataset.py --output-root "
            "<owner-approved-external-artifact-root>"
        ),
    }
    manifest_bytes = canonical_json_bytes(artifact_manifest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        destination.mkdir(mode=0o700)
    except FileExistsError as exc:
        raise R6PreparationError(
            f"refusing to overwrite existing dataset artifacts: {destination}"
        ) from exc
    for name, content in outputs.items():
        _write_file_exclusive(destination / name, content)
    _write_file_exclusive(destination / "dataset_manifest.json", manifest_bytes)
    return destination


def verify_prepared_artifacts(dataset_dir: str | Path) -> dict[str, Any]:
    directory = Path(dataset_dir)
    if directory.is_symlink():
        raise R6PreparationError("artifact verification rejects symlink directories")
    manifest_path = directory / "dataset_manifest.json"
    if manifest_path.is_symlink():
        raise R6PreparationError("artifact verification rejects a symlink manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected: dict[str, str] = manifest["files"]
    actual_paths: dict[str, Path] = {}
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise R6PreparationError("artifact verification rejects symlinks")
        if path.is_file() and path != manifest_path:
            actual_paths[path.relative_to(directory).as_posix()] = path
    missing = sorted(set(expected) - set(actual_paths))
    unexpected = sorted(set(actual_paths) - set(expected))
    mismatched = sorted(
        name
        for name in set(expected) & set(actual_paths)
        if sha256_file(actual_paths[name]) != expected[name]
    )
    return {
        "valid": not (missing or unexpected or mismatched),
        "missing_files": missing,
        "unexpected_files": unexpected,
        "checksum_mismatches": mismatched,
        "manifest_sha256": sha256_file(manifest_path),
        "file_count": len(expected),
    }


def fixture_summary(fixture: PreparedDevelopmentFixture) -> dict[str, Any]:
    category_counts = Counter(
        category for item in fixture.spec.scenarios for category in item.categories
    )
    entity_support = Counter(
        entity.entity_type for scenario in fixture.spec.scenarios for entity in scenario.entities
    )
    relation_support = Counter(
        relation.relation_type
        for scenario in fixture.spec.scenarios
        for relation in scenario.relations
    )
    return {
        "dataset_id": fixture.spec.dataset_id,
        "dataset_version": fixture.spec.dataset_version,
        "fixture_count": len(fixture.registry),
        "scenario_family_count": len({item.scenario_family_id for item in fixture.registry}),
        "candidate_reference_count": len(fixture.candidate_gold.records),
        "entity_support": dict(sorted(entity_support.items())),
        "relation_support": dict(sorted(relation_support.items())),
        "category_coverage": dict(sorted(category_counts.items())),
        "human_reviewed_count": 0,
        "adjudicated_count": 0,
        "eligible_gold_count": 0,
        "candidate_structure_passed": all(
            item["structural_checks_passed"] for item in fixture.gold_validation
        ),
        "gold_validator_rejected_all_candidates": all(
            item["gold_validator_rejected_candidate"] for item in fixture.gold_validation
        ),
        "graph_validation_passed": all(item["valid"] for item in fixture.graph_validation),
        "leakage_audit_valid": fixture.leakage_audit["valid"],
        "ontology_sha256": fixture.ontology_sha256,
        "specification_sha256": fixture.specification_sha256,
        "guideline_sha256": fixture.guideline_sha256,
        "near_duplicate_review_candidates": len(
            fixture.leakage_audit["near_duplicate_review_candidates"]
        ),
    }
