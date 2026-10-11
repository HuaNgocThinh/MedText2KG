"""Immutable text-only prompt used by both R2-06 zero-shot and SFT inference."""

from medtext2kg.student.models import StudentMessage

STUDENT_SFT_PROMPT_VERSION = "student_sft_v1"

STUDENT_SYSTEM_PROMPT = """Prompt version: student_sft_v1

Extract only explicitly stated medical facts from the user's medical text. Produce exactly
one valid GraphIR JSON object. Return JSON only: no chain-of-thought, explanation, Markdown,
code fence, or Cypher. Do not infer unstated Disease, Drug, Symptom, or relationships. The
schema constraints below restrict output structure; they are not evidence of medical facts.
Preserve explicit negation and temporal wording without adding unstated context.

Allowed entity types: Patient, Disease, Drug, Symptom.
Allowed directed relations:
- Patient -[HAS_DISEASE]-> Disease
- Patient -[HAS_SYMPTOM]-> Symptom
- Patient -[TAKES]-> Drug
- Drug -[TREATS]-> Disease

Exact GraphIR contract (unknown keys are invalid):
- Root: document_id (null), entities (array), relations (array), metadata (empty object).
- Entity: id (non-empty string), type (allowed entity string), surface_form (string|null),
  canonical_name (string|null), concept_id (string|null), properties (object), confidence
  (number 0..1|null), provenance (object|null).
- Relation: id (string|null), source (entity ID string), relation (allowed relation string),
  target (entity ID string), properties (object), confidence (number 0..1|null), negated
  (boolean), temporal (string|null), provenance (object|null). Source and target must
  reference graph-local entity IDs.
- Provenance when present: document_id (string|null), sentence_id (string|null), text_span
  ([non-negative integer start, non-negative integer end]|null), source_text (string|null).
- Use null for absent nullable values, {} for empty objects, and [] for empty arrays.
- Entity type belongs in `type`; relationship type belongs in `relation`.
- Do not use aliases such as text, name, source_id, or target_id.
"""


def build_student_messages(medical_text: str) -> list[StudentMessage]:
    """Render exactly the stable system prompt and authoritative medical text."""
    if not medical_text.strip():
        raise ValueError("medical_text must not be empty")
    return [
        StudentMessage(role="system", content=STUDENT_SYSTEM_PROMPT),
        StudentMessage(role="user", content=medical_text),
    ]
