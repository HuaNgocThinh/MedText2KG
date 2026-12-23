"""R6 full-schema validation helpers for deterministic GraphIR evaluation.

The production Release 1 ontology intentionally remains the default ontology
for application code.  R6 evaluation uses the explicit, versioned R3 ontology
instead so that the evaluator can cover the five entity types and six directed
relations without changing production semantics.
"""

from __future__ import annotations

from medtext2kg.ontology.r3_schema import (
    R3_ENTITY_TYPES,
    R3_RELATION_ENDPOINTS,
    R3Ontology,
    load_r3_ontology,
)
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.validation.models import ValidationResult
from medtext2kg.validation.ontology_validator import OntologyValidator

FULL_SCHEMA_ENTITY_TYPES: tuple[str, ...] = tuple(R3_ENTITY_TYPES)
FULL_SCHEMA_RELATION_ENDPOINTS: tuple[tuple[str, str, str], ...] = tuple(
    (str(relation), str(domain), str(target))
    for relation, domain, target in R3_RELATION_ENDPOINTS
)
FULL_SCHEMA_RELATION_TYPES: tuple[str, ...] = tuple(
    relation for relation, _, _ in FULL_SCHEMA_RELATION_ENDPOINTS
)


def validate_full_schema_graph(
    graph: GraphIR,
    *,
    ontology: R3Ontology | None = None,
) -> ValidationResult:
    """Validate one GraphIR against the frozen R3 full-schema ontology.

    The ontology is loaded explicitly on each call when not supplied.  This
    keeps the helper deterministic and avoids process-global mutable ontology
    state in long-running evaluation workers.
    """

    selected_ontology = ontology or load_r3_ontology()
    return OntologyValidator(selected_ontology).validate(graph)


def validation_summary(result: ValidationResult) -> str:
    """Return a compact, context-rich diagnostic suitable for a run log."""

    if result.is_valid:
        return "valid"
    return "; ".join(f"{error.code}: {error.message}" for error in result.errors)
