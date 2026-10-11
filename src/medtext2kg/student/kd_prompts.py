"""Immutable ontology-aware Student prompt and deterministic context rendering."""

from medtext2kg.retrieval.models import OntologyContext
from medtext2kg.student.models import StudentMessage

STUDENT_KD_PROMPT_VERSION = "student_kd_v1"
STUDENT_KD_FORMATTER_VERSION = "student_kd_formatter_v1"

STUDENT_KD_SYSTEM_PROMPT = """Prompt version: student_kd_v1

You extract GraphIR from medical text. The supplied ontology context is schema guidance only;
it is not factual evidence. Extract only facts explicitly present in the medical text. Do not
infer a Disease from symptoms alone. Do not invent Disease, Drug, Symptom, TAKES, TREATS, or
other relationships. Use ontology context only to understand allowed entity types and directed
relation signatures. Preserve explicit negation and temporal context.

Return exactly one valid GraphIR JSON object with document_id set to null. Return JSON only:
no Markdown fence; no prose before or after JSON; no reasoning or chain-of-thought; no Cypher.
Entities must use graph-local IDs, and relation source/target values must reference those IDs.
Use only schema types and relations present in the supplied context. Unknown keys are invalid.
"""


def render_ontology_context(context: OntologyContext) -> str:
    """Render stable schema guidance while excluding scores and retrieval trace metadata."""
    validated = OntologyContext.model_validate(context)
    if not validated.entities and not validated.relations:
        raise ValueError("ontology context must contain at least one entity or relation")

    entity_lines = [
        f"- {item.name}: {item.description}"
        for item in sorted(validated.entities, key=lambda item: item.name)
    ]
    relation_lines = [
        f"- {item.domain} -[{item.name}]-> {item.range}: {item.description}"
        for item in sorted(validated.relations, key=lambda item: item.name)
    ]
    if not entity_lines:
        entity_lines.append("- None retrieved")
    if not relation_lines:
        relation_lines.append("- None retrieved")
    return "\n".join(
        [
            "Ontology schema context (schema guidance only; not factual evidence):",
            "Entity types:",
            *entity_lines,
            "Relations:",
            *relation_lines,
        ]
    )


def build_student_kd_messages(
    medical_text: str,
    ontology_context: OntologyContext,
) -> list[StudentMessage]:
    """Render only authoritative medical text plus retrieved schema context."""
    if not isinstance(medical_text, str) or not medical_text.strip():
        raise ValueError("medical_text must not be empty")
    user_content = "\n\n".join(
        [
            f"Medical text:\n{medical_text}",
            render_ontology_context(ontology_context),
        ]
    )
    return [
        StudentMessage(role="system", content=STUDENT_KD_SYSTEM_PROMPT),
        StudentMessage(role="user", content=user_content),
    ]
