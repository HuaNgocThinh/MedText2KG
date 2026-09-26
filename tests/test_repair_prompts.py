"""Leakage-safe teacher_repair_v1 prompt contract tests."""

import inspect
import json

from medtext2kg.distillation.repair_prompts import (
    TEACHER_REPAIR_PROMPT_VERSION,
    build_repair_system_prompt,
    build_repair_user_prompt,
)
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from tests.distillation_fakes import fake_ontology_context


def test_teacher_repair_v1_reuses_the_exact_graph_ir_contract():
    prompt = build_repair_system_prompt(fake_ontology_context())

    assert TEACHER_REPAIR_PROMPT_VERSION == "teacher_repair_v1"
    assert TEACHER_REPAIR_PROMPT_VERSION in prompt
    for field_name in GraphIR.model_fields:
        assert field_name in prompt
    for field_name in MedicalEntity.model_fields:
        assert field_name in prompt
    for field_name in MedicalRelation.model_fields:
        assert field_name in prompt
    assert "Never use relation aliases" in prompt
    assert "Do not return Markdown, Cypher, explanation, reasoning, or chain-of-thought" in prompt


def test_repair_prompt_enforces_medical_and_ontology_constraints():
    prompt = build_repair_system_prompt(fake_ontology_context())

    assert "facts\nexplicitly supported" in prompt
    assert "schema,\nnot evidence" in prompt
    assert "Respect relation domain and range" in prompt
    assert "Do not infer unstated diseases" in prompt
    assert "disease from symptoms" in prompt
    assert "disease from medication" in prompt
    assert "Do not invent Drug, TAKES, or TREATS" in prompt


def test_repair_user_payload_has_no_gold_or_semantic_diff_parameter_or_field():
    signature = inspect.signature(build_repair_user_prompt)
    assert set(signature.parameters) == {
        "medical_text",
        "previous_teacher_output",
        "validation_errors",
    }

    prompt = build_repair_user_prompt(
        medical_text="The patient has flu.",
        previous_teacher_output="not-json",
        validation_errors=[{"code": "PARSE", "message": "Invalid JSON"}],
    )
    payload = json.loads(prompt.splitlines()[-1])

    assert set(payload) == {
        "medical_text",
        "previous_teacher_output",
        "deterministic_validation_errors",
    }
    assert "gold" not in prompt.casefold()
    assert "missing_entities" not in prompt
    assert "extra_relations" not in prompt
