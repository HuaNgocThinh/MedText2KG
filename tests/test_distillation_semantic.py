"""Deterministic semantic GraphIR normalization tests."""

from medtext2kg.distillation.semantic import (
    PATIENT_PLACEHOLDER,
    compare_graphs,
    normalize_entity,
)
from medtext2kg.schemas.entity import MedicalEntity
from tests.filtering_fakes import graph_with_target_identity, medical_graph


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


def test_surface_form_prevents_flu_influenza_false_negative_for_entity_and_relation():
    teacher = graph_with_target_identity(surface_form="flu", canonical_name="Influenza")
    gold = graph_with_target_identity(
        surface_form="Flu",
        canonical_name="Flu",
        patient_id="patient:244",
        target_id="disease:flu",
    )

    comparison = compare_graphs(teacher, gold)

    assert comparison.entity_exact_match
    assert comparison.relation_exact_match
    assert comparison.semantic_exact_match


def test_surface_form_normalization_handles_case_and_surrounding_whitespace():
    teacher = graph_with_target_identity(surface_form="FLU", canonical_name="Influenza")
    gold = graph_with_target_identity(surface_form=" flu ", canonical_name="Flu")

    assert compare_graphs(teacher, gold).semantic_exact_match


def test_canonical_name_is_used_when_surface_form_is_missing():
    teacher = graph_with_target_identity(surface_form=None, canonical_name="Flu")
    gold = graph_with_target_identity(surface_form=None, canonical_name="flu")

    assert compare_graphs(teacher, gold).semantic_exact_match


def test_properties_name_and_concept_id_remain_deterministic_fallbacks():
    property_teacher = graph_with_target_identity(
        surface_form=None,
        canonical_name=None,
        properties={"name": " Sore   Throat "},
        target_type="Symptom",
        relation="HAS_SYMPTOM",
    )
    property_gold = graph_with_target_identity(
        surface_form=None,
        canonical_name=None,
        properties={"name": "sore throat"},
        target_type="Symptom",
        relation="HAS_SYMPTOM",
    )
    concept_teacher = graph_with_target_identity(
        surface_form=None,
        canonical_name=None,
        concept_id=" RX-123 ",
    )
    concept_gold = graph_with_target_identity(
        surface_form=None,
        canonical_name=None,
        concept_id="rx-123",
    )

    assert compare_graphs(property_teacher, property_gold).semantic_exact_match
    assert compare_graphs(concept_teacher, concept_gold).semantic_exact_match


def test_different_surface_forms_remain_semantic_mismatches():
    teacher = graph_with_target_identity(
        surface_form="pneumonia",
        canonical_name="Pneumonia",
    )
    gold = graph_with_target_identity(surface_form="flu", canonical_name="Flu")

    comparison = compare_graphs(teacher, gold)

    assert not comparison.entity_exact_match
    assert not comparison.relation_exact_match
    assert not comparison.semantic_exact_match


def test_surface_form_has_priority_even_when_canonical_names_match():
    teacher = graph_with_target_identity(surface_form="cough", canonical_name="Symptom")
    gold = graph_with_target_identity(surface_form="fever", canonical_name="Symptom")

    assert not compare_graphs(teacher, gold).semantic_exact_match


def test_symptom_surface_form_keeps_existing_whitespace_normalization():
    teacher = graph_with_target_identity(
        surface_form=" sore   throat ",
        canonical_name=None,
        target_type="Symptom",
        relation="HAS_SYMPTOM",
    )
    gold = graph_with_target_identity(
        surface_form="Sore throat",
        canonical_name=None,
        target_type="Symptom",
        relation="HAS_SYMPTOM",
    )

    assert compare_graphs(teacher, gold).semantic_exact_match


def test_surface_grounding_is_generic_and_requires_no_synonym_dictionary():
    teacher = graph_with_target_identity(
        surface_form="text grounded phrase",
        canonical_name="Different Canonical Label",
    )
    gold = graph_with_target_identity(
        surface_form="Text Grounded Phrase",
        canonical_name="Gold Label",
    )

    assert compare_graphs(teacher, gold).semantic_exact_match


def test_extra_or_missing_entities_remain_semantic_mismatches():
    gold = medical_graph(patient_id="patient:1", target_id="disease:flu")
    extra_disease = MedicalEntity(
        id="disease:pneumonia",
        type="Disease",
        surface_form="pneumonia",
        canonical_name="Pneumonia",
    )
    teacher_with_extra = medical_graph().model_copy(
        update={"entities": [*medical_graph().entities, extra_disease]}
    )
    teacher_missing_disease = medical_graph().model_copy(
        update={"entities": [medical_graph().entities[0]], "relations": []}
    )

    assert not compare_graphs(teacher_with_extra, gold).semantic_exact_match
    assert not compare_graphs(teacher_missing_disease, gold).semantic_exact_match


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
