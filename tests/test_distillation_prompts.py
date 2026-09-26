"""The R2-04 prompt treats retrieval as schema and excludes gold labels."""

import json

from medtext2kg.distillation.prompts import (
    TEACHER_DISTILLATION_PROMPT_V1,
    TEACHER_DISTILLATION_PROMPT_V2,
    TEACHER_DISTILLATION_PROMPT_VERSION,
    build_distillation_system_prompt,
    build_distillation_system_prompt_v1,
    build_distillation_user_prompt,
)
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from medtext2kg.validation.ontology_validator import OntologyValidator
from tests.distillation_fakes import fake_ontology_context


def test_v1_is_preserved_while_v2_is_the_active_prompt():
    context = fake_ontology_context()

    assert TEACHER_DISTILLATION_PROMPT_V1 == "teacher_distillation_v1"
    assert TEACHER_DISTILLATION_PROMPT_V1 in build_distillation_system_prompt_v1(context)
    assert TEACHER_DISTILLATION_PROMPT_V2 == "teacher_distillation_v2"
    assert TEACHER_DISTILLATION_PROMPT_VERSION == TEACHER_DISTILLATION_PROMPT_V2
    assert TEACHER_DISTILLATION_PROMPT_V2 in build_distillation_system_prompt(context)


def test_v2_contains_conservative_extraction_rules():
    prompt = build_distillation_system_prompt(fake_ontology_context())

    assert "allowed schema candidates" in prompt
    assert "never evidence of facts" in prompt
    assert "Do not infer disease from symptoms or medication" in prompt
    assert "TAKES or\nTREATS only when explicit" in prompt
    assert "Preserve explicit negation and temporal wording" in prompt
    assert "no Markdown,\nCypher, explanation, or reasoning" in prompt


def test_v2_specifies_every_actual_graph_ir_field_and_exact_types():
    prompt = build_distillation_system_prompt(fake_ontology_context())

    for field_name in GraphIR.model_fields:
        assert field_name in prompt
    for field_name in MedicalEntity.model_fields:
        assert field_name in prompt
    for field_name in MedicalRelation.model_fields:
        assert field_name in prompt
    assert "confidence (number 0..1|null)" in prompt
    assert "negated (boolean)" in prompt
    assert "properties\n  (object; use {} when empty)" in prompt
    assert "document_id (string|null; return null)" in prompt


def test_v2_forbids_real_gemini_alias_failures_and_distinguishes_type_from_relation():
    prompt = build_distillation_system_prompt(fake_ontology_context())

    assert "Entity `type` is the entity category" in prompt
    assert "Relation `relation` is the\nrelationship category" in prompt
    assert "Never use entity aliases `text` or `name`" in prompt
    assert "Never use relation aliases\n`type`, `source_id`, or `target_id`" in prompt
    assert "no alias is converted by the application" in prompt


def test_v2_contains_one_compact_example_that_parses_as_the_actual_graph_ir():
    prompt = build_distillation_system_prompt(fake_ontology_context())
    marker = (
        'Exact example for "The patient reports fever. The patient has been diagnosed with flu.":\n'
    )
    example_text = prompt.split(marker, maxsplit=1)[1].split(
        "\n\nRetrieved ontology schema context:", maxsplit=1
    )[0]
    payload = json.loads(example_text)
    graph = GraphIR.model_validate(payload)

    assert prompt.count("Exact example for") == 1
    assert set(payload) == set(GraphIR.model_fields)
    assert all(set(entity) == set(MedicalEntity.model_fields) for entity in payload["entities"])
    assert all(
        set(relation) == set(MedicalRelation.model_fields) for relation in payload["relations"]
    )
    assert {entity.type for entity in graph.entities} == {"Patient", "Symptom", "Disease"}
    assert {relation.relation for relation in graph.relations} == {
        "HAS_SYMPTOM",
        "HAS_DISEASE",
    }
    assert OntologyValidator(load_ontology()).validate(graph).is_valid
    assert all("type" not in relation for relation in payload["relations"])
    assert all("source_id" not in relation for relation in payload["relations"])
    assert all("target_id" not in relation for relation in payload["relations"])


def test_prompt_contains_only_the_structured_retrieval_context_and_text_payload():
    context = fake_ontology_context()
    system_prompt = build_distillation_system_prompt(context)
    medical_text = "The patient explicitly has flu."
    user_prompt = build_distillation_user_prompt(medical_text)

    assert "HAS_DISEASE" in system_prompt
    assert '"domain": "Patient"' in system_prompt
    assert '"range": "Disease"' in system_prompt
    payload = json.loads(user_prompt.splitlines()[-1])
    assert payload == {"medical_text": medical_text}
    assert set(payload) == {"medical_text"}


def test_retrieved_medication_schema_is_not_presented_as_a_medical_fact():
    prompt = build_distillation_system_prompt(fake_ontology_context())

    assert "never evidence of facts" in prompt
    assert "TAKES or\nTREATS only when explicit" in prompt
