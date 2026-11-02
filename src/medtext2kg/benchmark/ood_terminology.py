"""Manually curated, deterministic terminology shifts for R3-04."""

import re
from dataclasses import dataclass

from medtext2kg.benchmark.ood_models import TERMINOLOGY_VERSION, TerminologyMapping
from medtext2kg.schemas.graph import GraphIR


class TerminologyNotApplicable(ValueError):
    pass


class AmbiguousTerminologyError(TerminologyNotApplicable):
    pass


class UnknownTerminologyMappingError(ValueError):
    pass


SAFE_TERMINOLOGY_MAPPINGS: tuple[TerminologyMapping, ...] = (
    TerminologyMapping(
        mapping_id="symptom_fever_to_pyrexia",
        source_phrase="fever",
        target_phrase="pyrexia",
        canonical_concept="Fever",
        entity_type="Symptom",
        semantic_preserving=True,
        ambiguity_status="unambiguous",
        allowed_contexts=("matching_symptom_entity",),
        version=TERMINOLOGY_VERSION,
    ),
    TerminologyMapping(
        mapping_id="symptom_shortness_of_breath_to_dyspnea",
        source_phrase="shortness of breath",
        target_phrase="dyspnea",
        canonical_concept="Shortness of breath",
        entity_type="Symptom",
        semantic_preserving=True,
        ambiguity_status="unambiguous",
        allowed_contexts=("matching_symptom_entity",),
        version=TERMINOLOGY_VERSION,
    ),
    TerminologyMapping(
        mapping_id="symptom_difficulty_breathing_to_dyspnea",
        source_phrase="difficulty breathing",
        target_phrase="dyspnea",
        canonical_concept="Difficulty breathing",
        entity_type="Symptom",
        semantic_preserving=True,
        ambiguity_status="unambiguous",
        allowed_contexts=("matching_symptom_entity",),
        version=TERMINOLOGY_VERSION,
    ),
    TerminologyMapping(
        mapping_id="symptom_runny_nose_to_rhinorrhea",
        source_phrase="runny nose",
        target_phrase="rhinorrhea",
        canonical_concept="Runny nose",
        entity_type="Symptom",
        semantic_preserving=True,
        ambiguity_status="unambiguous",
        allowed_contexts=("matching_symptom_entity",),
        version=TERMINOLOGY_VERSION,
    ),
    TerminologyMapping(
        mapping_id="disease_high_blood_pressure_to_hypertension",
        source_phrase="high blood pressure",
        target_phrase="hypertension",
        canonical_concept="Hypertension",
        entity_type="Disease",
        semantic_preserving=True,
        ambiguity_status="unambiguous",
        allowed_contexts=("matching_disease_entity",),
        version=TERMINOLOGY_VERSION,
    ),
)

AMBIGUOUS_SOURCE_PHRASES = ("cold", "pressure", "attack", "sugar", "stroke-like")
MAPPING_BY_ID = {mapping.mapping_id: mapping for mapping in SAFE_TERMINOLOGY_MAPPINGS}


@dataclass(frozen=True, slots=True)
class TerminologySubstitution:
    text: str
    mapping: TerminologyMapping


def get_mapping(mapping_id: str) -> TerminologyMapping:
    try:
        return MAPPING_BY_ID[mapping_id]
    except KeyError as exc:
        raise UnknownTerminologyMappingError(f"Unknown terminology mapping: {mapping_id}") from exc


def _entity_names(graph: GraphIR, entity_type: str) -> set[str]:
    names: set[str] = set()
    for entity in graph.entities:
        if entity.type != entity_type:
            continue
        for name in (entity.surface_form, entity.canonical_name, entity.properties.get("name")):
            if isinstance(name, str) and name.strip():
                names.add(name.casefold())
    return names


def _mapping_is_supported(mapping: TerminologyMapping, graph: GraphIR) -> bool:
    if not mapping.semantic_preserving or mapping.ambiguity_status != "unambiguous":
        return False
    names = _entity_names(graph, mapping.entity_type)
    return (
        mapping.source_phrase.casefold() in names or mapping.canonical_concept.casefold() in names
    )


def apply_lexical_ood(
    text: str,
    graph: GraphIR,
    *,
    mapping_id: str | None = None,
) -> TerminologySubstitution:
    """Apply the first safe entity-grounded substitution, or fail closed."""
    candidates = (get_mapping(mapping_id),) if mapping_id else SAFE_TERMINOLOGY_MAPPINGS
    matches: list[tuple[int, int, TerminologyMapping, re.Match[str]]] = []
    for order, mapping in enumerate(candidates):
        pattern = re.compile(rf"(?<!\w){re.escape(mapping.source_phrase)}(?!\w)", re.IGNORECASE)
        match = pattern.search(text)
        if match and _mapping_is_supported(mapping, graph):
            matches.append((match.start(), order, mapping, match))

    ambiguous_matches = [
        (phrase, match)
        for phrase in AMBIGUOUS_SOURCE_PHRASES
        if (match := re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, re.IGNORECASE))
    ]
    for phrase, ambiguous_match in ambiguous_matches:
        covered_by_safe_context = any(
            safe_match.start() <= ambiguous_match.start()
            and safe_match.end() >= ambiguous_match.end()
            for _, _, _, safe_match in matches
        )
        if not covered_by_safe_context:
            raise AmbiguousTerminologyError(
                f"Ambiguous terminology {phrase!r} has no narrow deterministic context rule"
            )
    if matches:
        _, _, mapping, match = min(matches, key=lambda item: (item[0], item[1]))
        transformed = text[: match.start()] + mapping.target_phrase + text[match.end() :]
        return TerminologySubstitution(text=transformed, mapping=mapping)

    raise TerminologyNotApplicable("No safe entity-grounded terminology mapping applies")
