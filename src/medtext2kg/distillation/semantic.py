"""Deterministic GraphIR normalization and exact semantic comparison."""

from collections import Counter

from pydantic import BaseModel, ConfigDict, Field

from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR

PATIENT_PLACEHOLDER = "__PATIENT__"
UNNAMED_ENTITY_PLACEHOLDER = "__UNNAMED__"


class SemanticNormalizationError(ValueError):
    """A graph cannot be normalized because its local references are ambiguous."""


class SemanticEntity(BaseModel):
    """Entity identity independent of a GraphIR-local ID."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str = Field(min_length=1)
    name: str = Field(min_length=1)


class SemanticRelation(BaseModel):
    """A relation between normalized semantic entity identities."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: SemanticEntity
    relation: str = Field(min_length=1)
    target: SemanticEntity


class SemanticComparisonResult(BaseModel):
    """Exact multiset comparison with deterministic, serializable differences."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entity_exact_match: bool
    relation_exact_match: bool
    semantic_exact_match: bool
    teacher_entity_count: int = Field(ge=0)
    gold_entity_count: int = Field(ge=0)
    teacher_relation_count: int = Field(ge=0)
    gold_relation_count: int = Field(ge=0)
    missing_entities: list[SemanticEntity] = Field(default_factory=list)
    extra_entities: list[SemanticEntity] = Field(default_factory=list)
    missing_relations: list[SemanticRelation] = Field(default_factory=list)
    extra_relations: list[SemanticRelation] = Field(default_factory=list)


def normalize_comparison_string(value: str) -> str:
    """Normalize human-readable comparison text without fuzzy matching."""
    return " ".join(value.split()).casefold()


def normalize_entity(entity: MedicalEntity) -> SemanticEntity:
    """Convert one entity to a stable semantic identity."""
    if entity.type == "Patient":
        return SemanticEntity(type=entity.type, name=PATIENT_PLACEHOLDER)

    property_name = entity.properties.get("name")
    candidates = (
        entity.surface_form,
        entity.canonical_name,
        property_name if isinstance(property_name, str) else None,
        entity.concept_id,
    )
    semantic_name = next(
        (
            normalized
            for candidate in candidates
            if candidate is not None and (normalized := normalize_comparison_string(candidate))
        ),
        UNNAMED_ENTITY_PLACEHOLDER,
    )
    return SemanticEntity(type=entity.type, name=semantic_name)


def compare_graphs(teacher_graph: GraphIR, gold_graph: GraphIR) -> SemanticComparisonResult:
    """Compare entity and relation multisets after graph-local ID normalization."""
    teacher_entities, teacher_relations = _normalize_graph(teacher_graph)
    gold_entities, gold_relations = _normalize_graph(gold_graph)
    missing_entities = gold_entities - teacher_entities
    extra_entities = teacher_entities - gold_entities
    missing_relations = gold_relations - teacher_relations
    extra_relations = teacher_relations - gold_relations
    entity_exact_match = not missing_entities and not extra_entities
    relation_exact_match = not missing_relations and not extra_relations

    return SemanticComparisonResult(
        entity_exact_match=entity_exact_match,
        relation_exact_match=relation_exact_match,
        semantic_exact_match=entity_exact_match and relation_exact_match,
        teacher_entity_count=len(teacher_graph.entities),
        gold_entity_count=len(gold_graph.entities),
        teacher_relation_count=len(teacher_graph.relations),
        gold_relation_count=len(gold_graph.relations),
        missing_entities=_sorted_entity_elements(missing_entities),
        extra_entities=_sorted_entity_elements(extra_entities),
        missing_relations=_sorted_relation_elements(missing_relations),
        extra_relations=_sorted_relation_elements(extra_relations),
    )


def _normalize_graph(
    graph: GraphIR,
) -> tuple[Counter[SemanticEntity], Counter[SemanticRelation]]:
    entities_by_id: dict[str, SemanticEntity] = {}
    entity_counter: Counter[SemanticEntity] = Counter()
    for entity in graph.entities:
        if entity.id in entities_by_id:
            raise SemanticNormalizationError(f"Duplicate graph-local entity ID: {entity.id!r}")
        normalized = normalize_entity(entity)
        entities_by_id[entity.id] = normalized
        entity_counter[normalized] += 1

    relation_counter: Counter[SemanticRelation] = Counter()
    for relation in graph.relations:
        source = entities_by_id.get(relation.source)
        target = entities_by_id.get(relation.target)
        if source is None:
            raise SemanticNormalizationError(
                f"Relation references missing source entity ID: {relation.source!r}"
            )
        if target is None:
            raise SemanticNormalizationError(
                f"Relation references missing target entity ID: {relation.target!r}"
            )
        relation_counter[
            SemanticRelation(
                source=source,
                relation=relation.relation,
                target=target,
            )
        ] += 1
    return entity_counter, relation_counter


def _sorted_entity_elements(counter: Counter[SemanticEntity]) -> list[SemanticEntity]:
    return sorted(counter.elements(), key=lambda item: (item.type, item.name))


def _sorted_relation_elements(counter: Counter[SemanticRelation]) -> list[SemanticRelation]:
    return sorted(
        counter.elements(),
        key=lambda item: (
            item.source.type,
            item.source.name,
            item.relation,
            item.target.type,
            item.target.name,
        ),
    )
