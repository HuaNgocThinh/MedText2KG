"""Immutable text-only response-level KD ablation prompt."""

from medtext2kg.student.models import StudentMessage

STUDENT_KD_TEXT_ONLY_PROMPT_VERSION = "student_kd_text_only_v1"
STUDENT_KD_TEXT_ONLY_FORMATTER_VERSION = "student_kd_text_only_formatter_v1"

STUDENT_KD_TEXT_ONLY_SYSTEM_PROMPT = """Prompt version: student_kd_text_only_v1

You extract GraphIR from medical text. Extract only facts explicitly present in the medical
text. Do not infer a Disease from symptoms alone. Do not invent Disease, Drug, Symptom, TAKES,
TREATS, or other relationships. Preserve explicit negation and temporal context.

Return exactly one valid GraphIR JSON object with document_id set to null. Return JSON only:
no Markdown fence; no prose before or after JSON; no reasoning or chain-of-thought; no Cypher.
Entities must use graph-local IDs, and relation source/target values must reference those IDs.
Unknown keys are invalid.
"""


def build_student_kd_text_only_messages(medical_text: str) -> list[StudentMessage]:
    """Render only medical text; no ontology or hidden trace fields are accepted."""
    if not isinstance(medical_text, str) or not medical_text.strip():
        raise ValueError("medical_text must not be empty")
    return [
        StudentMessage(role="system", content=STUDENT_KD_TEXT_ONLY_SYSTEM_PROMPT),
        StudentMessage(role="user", content=medical_text),
    ]
