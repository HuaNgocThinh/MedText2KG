"""Deterministic semantic GraphIR normalization tests."""

from medtext2kg.distillation.semantic import (
    PATIENT_PLACEHOLDER,
    compare_graphs,
    normalize_entity,
)
from medtext2kg.schemas.entity import MedicalEntity
from tests.filtering_fakes import medical_graph


def test_patient_identity_is_always_normalized_to_one_placeholder():
    first = MedicalEntity(
        id="patient",
        type="Patient",
        canonical_name="Patient A",
        properties={"patient_id": "123"},
    )
    second = MedicalEntity(id="patient:123", type="Patient")

    assert normalize_entity(first).name == PATIENT_PLACEHOLDER
    assert normalize_entity(first) == normalize_entity(second)


def test_teacher_local_patient_id_and_gold_source_patient_id_compare_equal():
    teacher = medical_graph(patient_id="patient_1", target_id="disease_1")
    gold = medical_graph(patient_id="patient:123", target_id="disease:flu")

    comparison = compare_graphs(teacher, gold)

    assert comparison.entity_exact_match
    assert comparison.relation_exact_match
    assert comparison.semantic_exact_match


def test_symptom_and_disease_names_use_strip_whitespace_and_casefold():
    symptom_teacher = medical_graph(
        target_type="Symptom",
        target_name="  Sore   Throat ",
        relation="HAS_SYMPTOM",
    )
    symptom_gold = medical_graph(
        patient_id="patient:9",
        target_id="symptom:sore_throat",
        target_type="Symptom",
        target_name="sore throat",
        relation="HAS_SYMPTOM",
    )
    disease_teacher = medical_graph(target_name=" HYPERTENSION ")
    disease_gold = medical_graph(
        patient_id="patient:10",
        target_id="disease:hypertension",
        target_name="hypertension",
    )

    assert compare_graphs(symptom_teacher, symptom_gold).semantic_exact_match
    assert compare_graphs(disease_teacher, disease_gold).semantic_exact_match


def test_relation_semantics_include_source_type_relation_and_target_type_name():
    teacher = medical_graph(
        target_type="Symptom",
        target_name="Fever",
        relation="HAS_SYMPTOM",
    )
    gold = medical_graph(target_type="Disease", target_name="Fever", relation="HAS_DISEASE")

    comparison = compare_graphs(teacher, gold)

    assert not comparison.entity_exact_match
    assert not comparison.relation_exact_match
    assert comparison.missing_relations[0].relation == "HAS_DISEASE"
    assert comparison.extra_relations[0].relation == "HAS_SYMPTOM"


def test_entity_and_relation_order_and_all_local_ids_are_ignored():
    teacher = medical_graph(patient_id="local_patient", target_id="local_disease")
    gold = medical_graph(patient_id="source:patient:1", target_id="source:disease:flu")
    gold = gold.model_copy(
        update={
            "entities": list(reversed(gold.entities)),
            "relations": list(reversed(gold.relations)),
        }
    )

    assert compare_graphs(teacher, gold).semantic_exact_match


def test_semantic_differences_are_deterministic_and_serializable():
    teacher = medical_graph(target_name="Cold")
    gold = medical_graph(patient_id="patient:7", target_id="disease:flu", target_name="Flu")

    comparison = compare_graphs(teacher, gold)

    assert not comparison.semantic_exact_match
    assert comparison.missing_entities[0].name == "flu"
    assert comparison.extra_entities[0].name == "cold"
    assert comparison.model_dump(mode="json")["missing_relations"]
