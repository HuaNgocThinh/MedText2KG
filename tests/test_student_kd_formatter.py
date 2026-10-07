"""R2-07 prompt, deterministic context, target, and leakage contract tests."""

import hashlib
import json

import pytest

from medtext2kg.student.kd_formatter import (
    StudentKDFormatError,
    format_student_kd_record,
)
from medtext2kg.student.kd_prompts import (
    STUDENT_KD_PROMPT_VERSION,
    STUDENT_KD_SYSTEM_PROMPT,
    render_ontology_context,
)
from medtext2kg.student.parser import parse_student_graph
from tests.distillation_fakes import fake_ontology_context
from tests.filtering_fakes import medical_graph


def test_student_kd_v1_prompt_is_immutable_and_explicitly_schema_only():
    assert STUDENT_KD_PROMPT_VERSION == "student_kd_v1"
    assert hashlib.sha256(STUDENT_KD_SYSTEM_PROMPT.encode()).hexdigest() == (
        "1068d29250adb5934521a159efc86ac1bf0f29f840755711e7d299486701e32e"
    )
    prompt = " ".join(STUDENT_KD_SYSTEM_PROMPT.casefold().split())
    for required in (
        "schema guidance only",
        "not factual evidence",
        "do not infer a disease from symptoms alone",
        "do not invent",
        "exactly one valid graphir json object",
        "no markdown fence",
        "no cypher",
        "document_id set to null",
    ):
        assert required in prompt


def test_context_rendering_is_deterministic_sorted_and_excludes_scores():
    context = fake_ontology_context()
    reversed_context = context.model_copy(
        update={
            "entities": list(reversed(context.entities)),
            "relations": list(reversed(context.relations)),
        }
    )

    first = render_ontology_context(context)
    second = render_ontology_context(reversed_context)

    assert first == second
    assert first.index("- Disease:") < first.index("- Drug:") < first.index("- Patient:")
    assert first.index("-[HAS_DISEASE]->") < first.index("-[HAS_SYMPTOM]->")
    for excluded in (
        "similarity_score",
        "rank",
        "0.9",
        "retrieval_metadata",
        "OntologyContext(",
        "RetrievedOntologyItem(",
        "0x",
    ):
        assert excluded not in first


def test_formatter_is_byte_deterministic_and_preserves_message_order():
    kwargs = {
        "sample_id": "trace-only-id",
        "medical_text": "The patient reports cough.",
        "ontology_context": fake_ontology_context(),
        "teacher_graph": medical_graph(document_id="source-id"),
    }

    first = format_student_kd_record(**kwargs)
    second = format_student_kd_record(**kwargs)

    assert first.model_dump_json() == second.model_dump_json()
    assert [message.role for message in first.messages] == ["system", "user", "assistant"]
    assert first.prompt_version == "student_kd_v1"
    assert "The patient reports cough." in first.messages[1].content
    assert "Ontology schema context" in first.messages[1].content
    assert "trace-only-id" not in "\n".join(message.content for message in first.messages[:2])


def test_target_is_one_json_object_document_id_null_and_source_is_not_mutated():
    teacher = medical_graph(document_id="source-document")
    teacher = teacher.model_copy(update={"metadata": {"teacher_graph_field": "preserved"}})
    before = teacher.model_dump(mode="json")

    row = format_student_kd_record(
        sample_id="sample-1",
        medical_text="The patient has flu.",
        ontology_context=fake_ontology_context(),
        teacher_graph=teacher,
    )
    payload = json.loads(row.messages[2].content)
    target = parse_student_graph(row.messages[2].content)

    assert isinstance(payload, dict)
    assert target.document_id is None
    assert target.entities == teacher.entities
    assert target.relations == teacher.relations
    assert target.metadata == teacher.metadata
    assert teacher.model_dump(mode="json") == before
    assert not row.messages[2].content.startswith("```")


def test_target_is_not_rendered_into_system_or_user_input():
    teacher_only = "TEACHER_TARGET_SENTINEL"
    teacher = medical_graph(target_name=teacher_only)

    row = format_student_kd_record(
        sample_id="sample-1",
        medical_text="The patient has a condition.",
        ontology_context=fake_ontology_context(),
        teacher_graph=teacher,
    )
    rendered_input = "\n".join(message.content for message in row.messages[:2])

    assert teacher_only not in rendered_input
    assert teacher_only in row.messages[2].content


def test_unsupported_prompt_version_and_empty_context_fail_closed():
    context = fake_ontology_context()
    empty_context = context.model_copy(update={"entities": [], "relations": []})
    kwargs = {
        "sample_id": "sample-1",
        "medical_text": "The patient reports cough.",
        "ontology_context": context,
        "teacher_graph": medical_graph(),
    }

    with pytest.raises(StudentKDFormatError, match="Unsupported"):
        format_student_kd_record(**kwargs, prompt_version="student_sft_v1")
    with pytest.raises(StudentKDFormatError, match="at least one"):
        format_student_kd_record(**{**kwargs, "ontology_context": empty_context})
