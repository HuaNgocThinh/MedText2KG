"""Pure deterministic formatting for ontology-aware R2-07 Student KD records."""

from medtext2kg.retrieval.models import OntologyContext
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.student.io import stable_json
from medtext2kg.student.kd_prompts import (
    STUDENT_KD_PROMPT_VERSION,
    build_student_kd_messages,
)
from medtext2kg.student.models import StudentMessage, StudentSFTRecord
from medtext2kg.student.parser import parse_student_graph


class StudentKDFormatError(ValueError):
    """An R2-07 record cannot be rendered without violating its fixed contract."""


def sanitize_kd_teacher_target(teacher_graph: GraphIR) -> str:
    """Set only document_id to null and preserve every other Teacher field."""
    try:
        original = GraphIR.model_validate(teacher_graph)
    except (TypeError, ValueError) as exc:
        raise StudentKDFormatError(f"Accepted Teacher target is malformed: {exc}") from exc
    sanitized = original.model_copy(deep=True, update={"document_id": None})
    if (
        sanitized.entities != original.entities
        or sanitized.relations != original.relations
        or sanitized.metadata != original.metadata
    ):
        raise StudentKDFormatError("Teacher target changed beyond document_id sanitization")
    rendered = stable_json(sanitized)
    parsed = parse_student_graph(rendered)
    if parsed != sanitized:
        raise StudentKDFormatError("Rendered Teacher target does not round-trip through GraphIR")
    return rendered


def format_student_kd_record(
    *,
    sample_id: str,
    medical_text: str,
    ontology_context: OntologyContext,
    teacher_graph: GraphIR,
    prompt_version: str = STUDENT_KD_PROMPT_VERSION,
) -> StudentSFTRecord:
    """Build system/user input and the accepted Teacher GraphIR target."""
    if prompt_version != STUDENT_KD_PROMPT_VERSION:
        raise StudentKDFormatError(f"Unsupported Student KD prompt version: {prompt_version!r}")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise StudentKDFormatError("sample_id must not be empty")
    try:
        messages = build_student_kd_messages(medical_text, ontology_context)
        target = sanitize_kd_teacher_target(teacher_graph)
    except ValueError as exc:
        if isinstance(exc, StudentKDFormatError):
            raise
        raise StudentKDFormatError(str(exc)) from exc
    messages.append(StudentMessage(role="assistant", content=target))
    return StudentSFTRecord(
        sample_id=sample_id,
        prompt_version=STUDENT_KD_PROMPT_VERSION,
        messages=messages,
    )
