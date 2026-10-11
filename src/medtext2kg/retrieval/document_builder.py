"""Build deterministic retrieval documents from the Release 1 ontology."""

from medtext2kg.ontology.models import Ontology
from medtext2kg.retrieval.models import (
    OntologyDocument,
    OntologyDocumentSet,
    OntologyRetrievalConfig,
)


class OntologyDocumentBuildError(ValueError):
    """Ontology and retrieval descriptions are inconsistent."""


def _validate_description_names(
    *,
    kind: str,
    ontology_names: list[str],
    configured_names: set[str],
) -> None:
    expected_names = set(ontology_names)
    if configured_names != expected_names:
        missing = sorted(expected_names - configured_names)
        unknown = sorted(configured_names - expected_names)
        raise OntologyDocumentBuildError(
            f"Retrieval {kind} descriptions must exactly match the ontology; "
            f"missing={missing}, unknown={unknown}"
        )


def build_ontology_documents(
    ontology: Ontology,
    config: OntologyRetrievalConfig,
) -> OntologyDocumentSet:
    """Create stable entity and relation documents in ontology declaration order."""
    entity_names = [definition.name for definition in ontology.entity_types]
    relation_names = [definition.name for definition in ontology.relation_types]
    _validate_description_names(
        kind="entity",
        ontology_names=entity_names,
        configured_names=set(config.entities),
    )
    _validate_description_names(
        kind="relation",
        ontology_names=relation_names,
        configured_names=set(config.relations),
    )
    unknown_fallbacks = sorted(set(config.fallback.include_core_entities) - set(entity_names))
    if unknown_fallbacks:
        raise OntologyDocumentBuildError(
            f"Retrieval fallback entities are not in the ontology: {unknown_fallbacks}"
        )

    entities = []
    for definition in ontology.entity_types:
        description = config.entities[definition.name].description
        entities.append(
            OntologyDocument(
                kind="entity",
                name=definition.name,
                description=description,
                embedding_text=f"Entity: {definition.name}. {description}",
            )
        )

    relations = []
    for definition in ontology.relation_types:
        description = config.relations[definition.name].description
        relations.append(
            OntologyDocument(
                kind="relation",
                name=definition.name,
                domain=definition.domain,
                range=definition.range,
                description=description,
                embedding_text=(
                    f"Relation: {definition.name}. Domain: {definition.domain}. "
                    f"Range: {definition.range}. {description}"
                ),
            )
        )

    return OntologyDocumentSet(entities=entities, relations=relations)
