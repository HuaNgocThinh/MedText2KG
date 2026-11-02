"""Safe deterministic renderers for R3-04 clinical domain styles."""

from medtext2kg.benchmark.ood_models import DOMAIN_SHIFT_VERSION, DomainStyle
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation


class UnsafeDomainRendering(ValueError):
    pass


DOMAIN_OPERATOR_VERSIONS = {style: f"{DOMAIN_SHIFT_VERSION}:{style.value}" for style in DomainStyle}


def _display(entity: MedicalEntity) -> str:
    name = entity.surface_form or entity.canonical_name or entity.properties.get("name")
    if not isinstance(name, str) or not name.strip():
        if entity.type == "Patient":
            return "the patient"
        raise UnsafeDomainRendering(f"Entity {entity.id!r} has no safely renderable name")
    return name.strip()


def _taking_detail(relation: MedicalRelation) -> str:
    values = [relation.properties.get(key) for key in ("dose", "unit", "frequency")]
    rendered = " ".join(str(value) for value in values if value is not None)
    return f" {rendered}" if rendered else ""


def _temporal_suffix(relation: MedicalRelation) -> str:
    if relation.temporal is None:
        return ""
    value = relation.temporal.strip()
    if not value:
        raise UnsafeDomainRendering("Blank temporal context cannot be rendered safely")
    return f" [temporal context: {value}]"


def _relation_clause(
    relation: MedicalRelation,
    entities: dict[str, MedicalEntity],
    style: DomainStyle,
) -> str:
    try:
        source = _display(entities[relation.source])
        target = _display(entities[relation.target])
    except KeyError as exc:
        raise UnsafeDomainRendering("Relation endpoint is absent from the graph") from exc
    negated = relation.negated
    relation_type = relation.relation

    if relation_type == "HAS_SYMPTOM":
        templates = {
            DomainStyle.PATIENT_NARRATIVE: f"I {'deny' if negated else 'report'} {target}",
            DomainStyle.CLINICAL_NOTE: f"Pt {'denies' if negated else 'reports'} {target}",
            DomainStyle.TRIAGE_NOTE: f"Symptom: {'denies ' if negated else ''}{target}",
            DomainStyle.TELEGRAPHIC_NOTE: f"{target}: {'absent' if negated else 'present'}",
            DomainStyle.FORMAL_MEDICAL_STATEMENT: (
                f"The patient {'denies' if negated else 'reports'} {target}"
            ),
        }
    elif relation_type == "HAS_DISEASE":
        templates = {
            DomainStyle.PATIENT_NARRATIVE: f"I {'do not have' if negated else 'have'} {target}",
            DomainStyle.CLINICAL_NOTE: f"Pt {'does not have' if negated else 'has'} {target}",
            DomainStyle.TRIAGE_NOTE: f"Diagnosis: {'absent ' if negated else ''}{target}",
            DomainStyle.TELEGRAPHIC_NOTE: f"{target}: {'absent' if negated else 'present'}",
            DomainStyle.FORMAL_MEDICAL_STATEMENT: (
                f"The patient {'does not have' if negated else 'has'} {target}"
            ),
        }
    elif relation_type == "TAKES":
        detail = _taking_detail(relation)
        patient_takes = "do not take" if negated else "take"
        note_takes = "not taking" if negated else "takes"
        triage_takes = "not taking " if negated else ""
        taking_state = "not taking" if negated else "taking"
        templates = {
            DomainStyle.PATIENT_NARRATIVE: f"I {patient_takes} {target}{detail}",
            DomainStyle.CLINICAL_NOTE: f"Pt {note_takes} {target}{detail}",
            DomainStyle.TRIAGE_NOTE: f"Medication: {triage_takes}{target}{detail}",
            DomainStyle.TELEGRAPHIC_NOTE: f"Med: {target}{detail} ({taking_state})",
            DomainStyle.FORMAL_MEDICAL_STATEMENT: (
                f"The patient {'does not take' if negated else 'takes'} {target}{detail}"
            ),
        }
    elif relation_type == "TREATS":
        templates = {
            style_: f"{source} {'does not treat' if negated else 'treats'} {target}"
            for style_ in DomainStyle
        }
    elif relation_type == "UNDERWENT_TEST":
        underwent = "did not undergo" if negated else "underwent"
        performed = "not performed" if negated else "performed"
        templates = {
            DomainStyle.PATIENT_NARRATIVE: f"I {underwent} {target}",
            DomainStyle.CLINICAL_NOTE: f"Pt {underwent} {target}",
            DomainStyle.TRIAGE_NOTE: f"Test: {target} ({performed})",
            DomainStyle.TELEGRAPHIC_NOTE: f"{target}: {'not done' if negated else 'done'}",
            DomainStyle.FORMAL_MEDICAL_STATEMENT: (
                f"The patient {'did not undergo' if negated else 'underwent'} {target}"
            ),
        }
    elif relation_type == "INDICATES":
        templates = {
            style_: f"{source} {'does not indicate' if negated else 'indicates'} {target}"
            for style_ in DomainStyle
        }
    else:
        raise UnsafeDomainRendering(f"Unsupported ontology relation: {relation_type}")
    return templates[style] + _temporal_suffix(relation)


def render_domain_style(graph: GraphIR, style: DomainStyle) -> str:
    """Render every relation without changing endpoints, polarity, or facts."""
    if not graph.relations:
        raise UnsafeDomainRendering("A graph without relations cannot be safely rendered")
    entities = {entity.id: entity for entity in graph.entities}
    clauses = [_relation_clause(relation, entities, style) for relation in graph.relations]
    if style == DomainStyle.TRIAGE_NOTE:
        return "CC/triage. " + "; ".join(clauses) + "."
    if style == DomainStyle.TELEGRAPHIC_NOTE:
        return "; ".join(clauses) + "."
    return ". ".join(clauses) + "."
