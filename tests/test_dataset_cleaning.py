"""Comparison normalization and exact semantic grouping tests."""

from medtext2kg.datasets.cleaner import (
    clean_dataset_sample,
    collapse_whitespace,
    normalize_comparison_value,
)
from medtext2kg.datasets.deduplication import (
    group_by_semantic_signature,
    semantic_signature,
)
from tests.dataset_sample_factory import make_dataset_sample


def test_whitespace_normalization_is_deterministic_and_preserves_punctuation():
    value = "  The   patient\nreports fever,   cough.  "

    assert collapse_whitespace(value) == "The patient reports fever, cough."
    assert collapse_whitespace(value) == collapse_whitespace(value)
    assert normalize_comparison_value(" Sore   Throat ") == "sore_throat"


def test_cleaning_changes_only_text_whitespace_and_keeps_graph_facts():
    sample = make_dataset_sample("one", text="  The  patient reports fever.  ")
    original_graph = sample.gold_graph.model_dump(mode="json")

    cleaned = clean_dataset_sample(sample)

    assert cleaned.text == "The patient reports fever."
    assert sample.text == "  The  patient reports fever.  "
    assert cleaned.gold_graph.model_dump(mode="json") == original_graph


def test_semantic_signature_is_deterministic_and_order_independent():
    first = make_dataset_sample(
        "one",
        diagnosis="Flu",
        symptoms=("Fever", "Cough", "Fatigue"),
    )
    reordered = make_dataset_sample(
        "two",
        diagnosis="  fLU ",
        symptoms=(" fatigue ", "FEVER", "Cough"),
    )

    assert semantic_signature(first) == "flu|cough|fatigue|fever"
    assert semantic_signature(reordered) == semantic_signature(first)
    assert semantic_signature(first) == semantic_signature(first)


def test_different_diagnosis_or_symptoms_produce_different_signatures():
    baseline = make_dataset_sample("one", diagnosis="Flu")
    other_diagnosis = make_dataset_sample("two", diagnosis="Cold")
    other_symptoms = make_dataset_sample(
        "three",
        diagnosis="Flu",
        symptoms=("Fever", "Cough", "Headache"),
    )

    assert semantic_signature(other_diagnosis) != semantic_signature(baseline)
    assert semantic_signature(other_symptoms) != semantic_signature(baseline)


def test_healthy_signature_is_valid_and_graph_remains_disease_free():
    sample = make_dataset_sample(
        "healthy-one",
        diagnosis=" Healthy ",
        symptoms=("Cough", "Fatigue", "Sore   throat"),
    )
    graph_before = sample.gold_graph.model_dump(mode="json")

    signature = semantic_signature(sample)
    grouped = group_by_semantic_signature([sample])

    assert signature == "healthy|cough|fatigue|sore_throat"
    assert grouped[0].samples == (sample,)
    assert sample.gold_graph.model_dump(mode="json") == graph_before
    assert all(entity.type != "Disease" for entity in sample.gold_graph.entities)
    assert all(relation.relation != "HAS_DISEASE" for relation in sample.gold_graph.relations)


def test_grouping_keeps_all_semantically_equivalent_patients():
    samples = [
        make_dataset_sample("one", symptoms=("Fever", "Cough", "Fatigue")),
        make_dataset_sample("two", symptoms=("Fatigue", "Fever", "Cough")),
        make_dataset_sample("three", symptoms=("Cough", "Headache", "Fatigue")),
    ]

    groups = group_by_semantic_signature(samples)

    assert sorted(group.size for group in groups) == [1, 2]
    assert sum(group.size for group in groups) == len(samples)
