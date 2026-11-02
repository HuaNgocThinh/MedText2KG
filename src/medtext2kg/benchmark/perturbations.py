"""Deterministic, clinically interpretable perturbations for R3-03."""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from medtext2kg.benchmark.difficulty import DifficultyTag
from medtext2kg.datasets.models import DatasetSample
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation

TYPO_MAP_VERSION = "r3_typo_allowlist_v1"
ABBREVIATION_MAP_VERSION = "r3_abbreviation_allowlist_v1"
PARAPHRASE_RULE_VERSION = "r3_paraphrase_rules_v1"

TYPO_MAP: Mapping[str, str] = MappingProxyType(
    {
        "pneumonia": "pnemonia",
        "hypertension": "hypertention",
        "amlodipine": "amlodipne",
        "bronchitis": "bronchits",
        "cough": "cogh",
        "fever": "fevr",
    }
)
ABBREVIATION_MAP: Mapping[str, str] = MappingProxyType(
    {
        "shortness of breath": "SOB",
        "chest x-ray": "CXR",
        "hypertension": "HTN",
    }
)
PARAPHRASE_MAP: Mapping[str, str] = MappingProxyType(
    {
        "the patient reports": "the patient describes",
        "the patient has": "the patient's record documents",
        "the patient takes": "the patient is currently taking",
        "the patient underwent": "the patient completed",
    }
)

OPERATOR_VERSIONS: Mapping[DifficultyTag, str] = MappingProxyType(
    {
        DifficultyTag.CLEAN: "r3_clean_v1",
        DifficultyTag.PARAPHRASED: PARAPHRASE_RULE_VERSION,
        DifficultyTag.TYPO: TYPO_MAP_VERSION,
        DifficultyTag.ABBREVIATION: ABBREVIATION_MAP_VERSION,
        DifficultyTag.NEGATION: "r3_negation_graph_transform_v1",
        DifficultyTag.UNCERTAINTY: "r3_uncertainty_graph_transform_v1",
        DifficultyTag.IRRELEVANT_CONTEXT: "r3_irrelevant_context_v1",
        DifficultyTag.LONG_CONTEXT: "r3_long_context_v1",
        DifficultyTag.MULTI_SYMPTOM: "r3_multi_symptom_pool_v1",
        DifficultyTag.MULTI_DISEASE: "r3_multi_disease_pool_v1",
        DifficultyTag.HISTORICAL_CONTEXT: "r3_historical_graph_transform_v1",
        DifficultyTag.CONFLICTING_INFORMATION: "r3_conflict_adjudication_v1",
        DifficultyTag.IMPLICIT_RELATION: "r3_implicit_relation_templates_v1",
        DifficultyTag.OOD_TERMINOLOGY: "unsupported_until_r3_04",
    }
)

CONTROLLED_SYMPTOM_POOL = ("Fatigue", "Nausea", "Dizziness")
CONTROLLED_DISEASE_POOL = ("Pneumonia", "Hypertension", "Influenza")


class PerturbationNotApplicable(ValueError):
    """A safe deterministic operator cannot be applied to the source sample."""


@dataclass(frozen=True, slots=True)
class PerturbationResult:
    text: str
    gold_graph: GraphIR
    transformations: tuple[str, ...]


def _require_gold(sample: DatasetSample) -> GraphIR:
    if sample.gold_graph is None:
        raise PerturbationNotApplicable(f"Source sample {sample.id!r} has no Gold GraphIR")
    return sample.gold_graph


def _entity_name(entity: MedicalEntity) -> str:
    candidates = (
        entity.canonical_name,
        entity.properties.get("name"),
        entity.surface_form,
        entity.concept_id,
    )
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    raise PerturbationNotApplicable(
        f"Entity {entity.id!r} of type {entity.type!r} has no renderable name"
    )


def _entity_index(graph: GraphIR) -> dict[str, MedicalEntity]:
    return {entity.id: entity for entity in graph.entities}


def _relation_sentence(
    relation: MedicalRelation,
    entities: Mapping[str, MedicalEntity],
    *,
    implicit: bool = False,
) -> str:
    source = entities[relation.source]
    target = entities[relation.target]
    target_name = _entity_name(target)
    source_name = "the patient" if source.type == "Patient" else _entity_name(source)

    if relation.negated:
        negated_templates = {
            "HAS_DISEASE": f"The patient does not have {target_name}.",
            "HAS_SYMPTOM": f"The patient denies {target_name}.",
            "TAKES": f"The patient is not taking {target_name}.",
            "TREATS": f"{source_name} is not stated to treat {target_name}.",
            "UNDERWENT_TEST": f"The patient did not undergo {target_name}.",
            "INDICATES": f"{source_name} does not indicate {target_name}.",
        }
        return negated_templates[relation.relation]

    direct_templates = {
        "HAS_DISEASE": f"The patient has {target_name}.",
        "HAS_SYMPTOM": f"The patient reports {target_name}.",
        "TAKES": f"The patient takes {target_name}.",
        "TREATS": f"{source_name} treats {target_name}.",
        "UNDERWENT_TEST": f"The patient underwent {target_name}.",
        "INDICATES": f"{source_name} indicates {target_name}.",
    }
    implicit_templates = {
        "HAS_DISEASE": f"The patient's chart documents {target_name}.",
        "HAS_SYMPTOM": f"The patient presents with {target_name}.",
        "TAKES": f"The current medication list includes {target_name} for the patient.",
        "TREATS": f"The stated purpose of {source_name} is treatment of {target_name}.",
        "UNDERWENT_TEST": f"The record documents completion of {target_name} for the patient.",
        "INDICATES": f"According to the report, {source_name} provides evidence of {target_name}.",
    }
    return (implicit_templates if implicit else direct_templates)[relation.relation]


def _render_graph(graph: GraphIR, *, implicit_relation_id: str | None = None) -> str:
    entities = _entity_index(graph)
    sentences = [
        _relation_sentence(
            relation,
            entities,
            implicit=relation.id == implicit_relation_id,
        )
        for relation in graph.relations
    ]
    if not sentences:
        return "No current confirmed graph fact is stated."
    return " ".join(sentences)


def _replace_first_controlled(
    text: str,
    replacements: Mapping[str, str],
) -> tuple[str, str, str]:
    matches: list[tuple[int, int, str, re.Match[str]]] = []
    for source in replacements:
        match = re.search(re.escape(source), text, flags=re.IGNORECASE)
        if match is not None:
            matches.append((match.start(), -len(source), source, match))
    if not matches:
        raise PerturbationNotApplicable("No controlled lexical rule applies to the source text")
    _start, _negative_length, source, match = min(matches)
    replacement = replacements[source]
    transformed = text[: match.start()] + replacement + text[match.end() :]
    return transformed, match.group(0), replacement


def _first_relation(
    graph: GraphIR,
    relation_types: tuple[str, ...],
) -> tuple[int, MedicalRelation]:
    for index, relation in enumerate(graph.relations):
        if relation.relation in relation_types and not relation.negated:
            return index, relation
    raise PerturbationNotApplicable(
        f"Gold GraphIR has no eligible positive relation among {relation_types}"
    )


def _remove_relation_and_orphan_target(
    graph: GraphIR,
    relation_index: int,
    generated_sample_id: str,
) -> tuple[GraphIR, MedicalRelation, MedicalEntity]:
    relation = graph.relations[relation_index]
    entities = _entity_index(graph)
    target = entities[relation.target]
    relations = [
        item.model_copy(deep=True)
        for index, item in enumerate(graph.relations)
        if index != relation_index
    ]
    referenced_ids = {item.source for item in relations} | {item.target for item in relations}
    retained_entities = [
        item.model_copy(deep=True)
        for item in graph.entities
        if item.id != target.id or item.id in referenced_ids
    ]
    transformed = graph.model_copy(
        deep=True,
        update={
            "document_id": generated_sample_id,
            "entities": retained_entities,
            "relations": relations,
        },
    )
    return transformed, relation, target


def _choose_new_name(existing: set[str], pool: tuple[str, ...]) -> str:
    folded = {name.casefold() for name in existing}
    for candidate in pool:
        if candidate.casefold() not in folded:
            return candidate
    raise PerturbationNotApplicable("Controlled clinical concept pool is exhausted")


def clean(sample: DatasetSample, _seed: int, _sample_id: str) -> PerturbationResult:
    return PerturbationResult(
        text=sample.text,
        gold_graph=_require_gold(sample).model_copy(deep=True),
        transformations=("retained_source_text_and_gold",),
    )


def paraphrased(sample: DatasetSample, _seed: int, _sample_id: str) -> PerturbationResult:
    text, source, replacement = _replace_first_controlled(sample.text, PARAPHRASE_MAP)
    return PerturbationResult(
        text=text,
        gold_graph=_require_gold(sample).model_copy(deep=True),
        transformations=(f"phrase:{source}->{replacement}",),
    )


def typo(sample: DatasetSample, _seed: int, _sample_id: str) -> PerturbationResult:
    text, source, replacement = _replace_first_controlled(sample.text, TYPO_MAP)
    return PerturbationResult(
        text=text,
        gold_graph=_require_gold(sample).model_copy(deep=True),
        transformations=(f"allowlisted_typo:{source}->{replacement}",),
    )


def abbreviation(sample: DatasetSample, _seed: int, _sample_id: str) -> PerturbationResult:
    text, source, replacement = _replace_first_controlled(sample.text, ABBREVIATION_MAP)
    return PerturbationResult(
        text=text,
        gold_graph=_require_gold(sample).model_copy(deep=True),
        transformations=(f"allowlisted_abbreviation:{source}->{replacement}",),
    )


def irrelevant_context(sample: DatasetSample, _seed: int, _sample_id: str) -> PerturbationResult:
    return PerturbationResult(
        text=f"The patient works as a teacher. {sample.text}",
        gold_graph=_require_gold(sample).model_copy(deep=True),
        transformations=("prepended_nonclinical_occupation_context",),
    )


def long_context(sample: DatasetSample, _seed: int, _sample_id: str) -> PerturbationResult:
    prefix = (
        "The appointment was scheduled during a routine weekday clinic. "
        "Administrative details were reviewed before the clinical note. "
        "The patient arrived with the required identification."
    )
    return PerturbationResult(
        text=f"{prefix} {sample.text}",
        gold_graph=_require_gold(sample).model_copy(deep=True),
        transformations=("prepended_three_medically_irrelevant_context_sentences",),
    )


def negation(sample: DatasetSample, _seed: int, sample_id: str) -> PerturbationResult:
    graph = _require_gold(sample)
    index, _relation = _first_relation(graph, ("HAS_SYMPTOM", "HAS_DISEASE"))
    relations = [item.model_copy(deep=True) for item in graph.relations]
    relations[index] = relations[index].model_copy(update={"negated": True})
    transformed = graph.model_copy(
        deep=True,
        update={"document_id": sample_id, "relations": relations},
    )
    return PerturbationResult(
        text=_render_graph(transformed),
        gold_graph=transformed,
        transformations=(f"negated_relation:{relations[index].id or index}",),
    )


def uncertainty(sample: DatasetSample, _seed: int, sample_id: str) -> PerturbationResult:
    graph = _require_gold(sample)
    index, _relation = _first_relation(graph, ("HAS_DISEASE",))
    transformed, _removed_relation, target = _remove_relation_and_orphan_target(
        graph, index, sample_id
    )
    uncertain_sentence = f"Possible {_entity_name(target)} was considered but is not confirmed."
    remaining = _render_graph(transformed)
    text = uncertain_sentence if not transformed.relations else f"{remaining} {uncertain_sentence}"
    return PerturbationResult(
        text=text,
        gold_graph=transformed,
        transformations=(f"removed_unconfirmed_positive_disease:{target.id}",),
    )


def historical_context(sample: DatasetSample, _seed: int, sample_id: str) -> PerturbationResult:
    graph = _require_gold(sample)
    index, _relation = _first_relation(graph, ("HAS_DISEASE",))
    transformed, _removed_relation, target = _remove_relation_and_orphan_target(
        graph, index, sample_id
    )
    historical_sentence = f"The patient had {_entity_name(target)} five years ago."
    remaining = _render_graph(transformed)
    text = (
        historical_sentence if not transformed.relations else f"{remaining} {historical_sentence}"
    )
    return PerturbationResult(
        text=text,
        gold_graph=transformed,
        transformations=(f"removed_historical_current_disease:{target.id}",),
    )


def _patient_id(graph: GraphIR) -> str:
    for entity in graph.entities:
        if entity.type == "Patient":
            return entity.id
    raise PerturbationNotApplicable("Gold GraphIR has no Patient entity")


def _add_patient_fact(
    graph: GraphIR,
    *,
    generated_sample_id: str,
    entity_type: str,
    relation_type: str,
    controlled_pool: tuple[str, ...],
) -> tuple[GraphIR, str]:
    existing_names = {
        _entity_name(entity) for entity in graph.entities if entity.type == entity_type
    }
    name = _choose_new_name(existing_names, controlled_pool)
    slug = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")
    entity_id = f"{generated_sample_id}:{entity_type.casefold()}:{slug}"
    relation_id = f"{generated_sample_id}:{relation_type.casefold()}:{slug}"
    entities = [item.model_copy(deep=True) for item in graph.entities]
    entities.append(
        MedicalEntity(
            id=entity_id,
            type=entity_type,
            surface_form=name,
            canonical_name=name,
            properties={"name": name},
        )
    )
    relations = [item.model_copy(deep=True) for item in graph.relations]
    relations.append(
        MedicalRelation(
            id=relation_id,
            source=_patient_id(graph),
            relation=relation_type,
            target=entity_id,
        )
    )
    transformed = graph.model_copy(
        deep=True,
        update={
            "document_id": generated_sample_id,
            "entities": entities,
            "relations": relations,
        },
    )
    return transformed, name


def multi_symptom(sample: DatasetSample, _seed: int, sample_id: str) -> PerturbationResult:
    transformed, name = _add_patient_fact(
        _require_gold(sample),
        generated_sample_id=sample_id,
        entity_type="Symptom",
        relation_type="HAS_SYMPTOM",
        controlled_pool=CONTROLLED_SYMPTOM_POOL,
    )
    return PerturbationResult(
        text=_render_graph(transformed),
        gold_graph=transformed,
        transformations=(f"added_controlled_symptom:{name}",),
    )


def multi_disease(sample: DatasetSample, _seed: int, sample_id: str) -> PerturbationResult:
    transformed, name = _add_patient_fact(
        _require_gold(sample),
        generated_sample_id=sample_id,
        entity_type="Disease",
        relation_type="HAS_DISEASE",
        controlled_pool=CONTROLLED_DISEASE_POOL,
    )
    return PerturbationResult(
        text=_render_graph(transformed),
        gold_graph=transformed,
        transformations=(f"added_controlled_disease:{name}",),
    )


def conflicting_information(
    sample: DatasetSample, _seed: int, sample_id: str
) -> PerturbationResult:
    graph = _require_gold(sample)
    index, removed_relation = _first_relation(graph, ("HAS_DISEASE",))
    transformed, _removed_relation, old_target = _remove_relation_and_orphan_target(
        graph, index, sample_id
    )
    existing = {_entity_name(entity) for entity in transformed.entities if entity.type == "Disease"}
    existing.add(_entity_name(old_target))
    confirmed_name = _choose_new_name(existing, CONTROLLED_DISEASE_POOL)
    slug = re.sub(r"[^a-z0-9]+", "-", confirmed_name.casefold()).strip("-")
    confirmed_id = f"{sample_id}:disease:{slug}"
    entities = [item.model_copy(deep=True) for item in transformed.entities]
    entities.append(
        MedicalEntity(
            id=confirmed_id,
            type="Disease",
            surface_form=confirmed_name,
            canonical_name=confirmed_name,
            properties={"name": confirmed_name},
        )
    )
    relations = [item.model_copy(deep=True) for item in transformed.relations]
    relations.append(
        MedicalRelation(
            id=f"{sample_id}:has_disease:{slug}",
            source=removed_relation.source,
            relation="HAS_DISEASE",
            target=confirmed_id,
        )
    )
    adjudicated = transformed.model_copy(
        deep=True,
        update={"entities": entities, "relations": relations},
    )
    conflict = (
        f"Initially {_entity_name(old_target)} was suspected, but later information "
        f"confirmed {confirmed_name}."
    )
    other_relations = relations[:-1]
    other_graph = adjudicated.model_copy(update={"relations": other_relations})
    prefix = _render_graph(other_graph) if other_relations else ""
    text = f"{prefix} {conflict}".strip()
    return PerturbationResult(
        text=text,
        gold_graph=adjudicated,
        transformations=(
            f"adjudicated_initial_suspicion:{old_target.id}",
            f"confirmed_controlled_disease:{confirmed_id}",
        ),
    )


def implicit_relation(sample: DatasetSample, _seed: int, sample_id: str) -> PerturbationResult:
    graph = _require_gold(sample)
    if not graph.relations:
        raise PerturbationNotApplicable("Gold GraphIR has no relation to express implicitly")
    transformed = graph.model_copy(deep=True, update={"document_id": sample_id})
    selected = transformed.relations[0]
    return PerturbationResult(
        text=_render_graph(transformed, implicit_relation_id=selected.id),
        gold_graph=transformed,
        transformations=(f"indirect_textual_expression:{selected.id or 0}",),
    )


def ood_terminology(_sample: DatasetSample, _seed: int, _sample_id: str) -> PerturbationResult:
    raise PerturbationNotApplicable("ood_terminology generation is intentionally deferred to R3-04")


PerturbationOperator = Callable[[DatasetSample, int, str], PerturbationResult]
PERTURBATION_OPERATORS: Mapping[DifficultyTag, PerturbationOperator] = MappingProxyType(
    {
        DifficultyTag.CLEAN: clean,
        DifficultyTag.PARAPHRASED: paraphrased,
        DifficultyTag.TYPO: typo,
        DifficultyTag.ABBREVIATION: abbreviation,
        DifficultyTag.NEGATION: negation,
        DifficultyTag.UNCERTAINTY: uncertainty,
        DifficultyTag.IRRELEVANT_CONTEXT: irrelevant_context,
        DifficultyTag.LONG_CONTEXT: long_context,
        DifficultyTag.MULTI_SYMPTOM: multi_symptom,
        DifficultyTag.MULTI_DISEASE: multi_disease,
        DifficultyTag.HISTORICAL_CONTEXT: historical_context,
        DifficultyTag.CONFLICTING_INFORMATION: conflicting_information,
        DifficultyTag.IMPLICIT_RELATION: implicit_relation,
        DifficultyTag.OOD_TERMINOLOGY: ood_terminology,
    }
)


def apply_perturbation(
    sample: DatasetSample,
    tag: DifficultyTag,
    *,
    seed: int,
    generated_sample_id: str,
) -> PerturbationResult:
    try:
        operator = PERTURBATION_OPERATORS[tag]
    except KeyError as exc:
        raise PerturbationNotApplicable(f"No operator is registered for {tag!r}") from exc
    return operator(sample, seed, generated_sample_id)
