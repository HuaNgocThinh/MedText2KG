"""Deterministic Disease Diagnosis dataset adapter tests."""

import csv
from pathlib import Path

import pytest

from medtext2kg.datasets.adapters.base import DatasetRowError
from medtext2kg.datasets.adapters.disease_diagnosis import DiseaseDiagnosisAdapter
from medtext2kg.datasets.registry import DatasetAdapterNotFoundError, registry
from medtext2kg.validation.ontology_validator import OntologyValidator

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "disease_diagnosis_tiny.csv"


@pytest.fixture
def samples():
    return list(DiseaseDiagnosisAdapter().load(FIXTURE_PATH))


def test_normal_row_preserves_patient_and_generates_expected_text(samples):
    sample = samples[0]

    assert sample.id == "disease_diagnosis:P001"
    assert sample.source == "disease_diagnosis"
    assert sample.text == (
        "The patient reports fever, cough, and fatigue. The patient has been diagnosed with flu."
    )
    patient = next(entity for entity in sample.gold_graph.entities if entity.type == "Patient")
    assert patient.id == "patient:p001"
    assert patient.properties["patient_id"] == "P001"
    assert sample.source_metadata["original_patient_id"] == "P001"


def test_normal_row_has_three_symptoms_and_explicit_disease(samples):
    graph = samples[0].gold_graph
    symptom_entities = [entity for entity in graph.entities if entity.type == "Symptom"]
    disease_entities = [entity for entity in graph.entities if entity.type == "Disease"]
    symptom_relations = [
        relation for relation in graph.relations if relation.relation == "HAS_SYMPTOM"
    ]
    disease_relations = [
        relation for relation in graph.relations if relation.relation == "HAS_DISEASE"
    ]

    assert [entity.canonical_name for entity in symptom_entities] == ["Fever", "Cough", "Fatigue"]
    assert len(symptom_relations) == 3
    assert [entity.canonical_name for entity in disease_entities] == ["Flu"]
    assert len(disease_relations) == 1
    assert OntologyValidator().validate(graph).is_valid is True


def test_healthy_row_has_symptoms_but_no_disease(samples):
    sample = samples[1]
    graph = sample.gold_graph

    assert sample.text == "The patient reports headache, nausea, and sore throat."
    assert "healthy" not in sample.text.casefold()
    assert len([entity for entity in graph.entities if entity.type == "Symptom"]) == 3
    assert all(entity.type != "Disease" for entity in graph.entities)
    assert all(relation.relation != "HAS_DISEASE" for relation in graph.relations)
    assert OntologyValidator().validate(graph).is_valid is True


def test_treatment_plan_never_creates_drug_or_medication_relations(samples):
    for sample in samples:
        graph = sample.gold_graph
        assert all(entity.type != "Drug" for entity in graph.entities)
        assert all(relation.relation not in {"TAKES", "TREATS"} for relation in graph.relations)
        assert sample.source_metadata["treatment_plan"] in {
            "Medication and rest",
            "Rest and fluids",
        }


def test_vital_signs_and_other_unsupported_fields_remain_metadata(samples):
    metadata = samples[0].source_metadata

    assert metadata == {
        "original_patient_id": "P001",
        "age": 42,
        "gender": "Female",
        "heart_rate_bpm": 88,
        "body_temperature_c": 38.5,
        "blood_pressure_mmhg": "120/80",
        "oxygen_saturation_percent": 97,
        "diagnosis_label": "Flu",
        "severity": "Moderate",
        "treatment_plan": "Medication and rest",
        "source_file": "disease_diagnosis_tiny.csv",
        "source_row_number": 2,
    }
    patient = next(entity for entity in samples[0].gold_graph.entities if entity.type == "Patient")
    assert patient.properties == {"patient_id": "P001"}


def test_repeated_symptom_is_not_duplicated_in_graph(tmp_path):
    path = tmp_path / "repeated.csv"
    header, first_row = FIXTURE_PATH.read_text(encoding="utf-8").splitlines()[:2]
    values = next(csv.reader([first_row]))
    values[4] = values[3]
    path.write_text(header + "\n" + ",".join(values) + "\n", encoding="utf-8")

    sample = next(iter(DiseaseDiagnosisAdapter().load(path)))

    symptoms = [entity for entity in sample.gold_graph.entities if entity.type == "Symptom"]
    relations = [
        relation for relation in sample.gold_graph.relations if relation.relation == "HAS_SYMPTOM"
    ]
    assert len(symptoms) == 2
    assert len(relations) == 2


def test_empty_required_value_has_clear_error(tmp_path):
    path = tmp_path / "invalid.csv"
    rows = list(csv.reader(FIXTURE_PATH.open(encoding="utf-8", newline="")))
    rows[1][3] = ""
    with path.open("w", encoding="utf-8", newline="") as output:
        csv.writer(output).writerows(rows[:2])

    with pytest.raises(DatasetRowError, match="field 'Symptom_1'.*required"):
        list(DiseaseDiagnosisAdapter().load(path))


def test_registry_resolves_disease_diagnosis_and_rejects_unknown_adapter():
    assert isinstance(registry.get("disease_diagnosis"), DiseaseDiagnosisAdapter)
    assert registry.available == ("disease_diagnosis",)

    with pytest.raises(DatasetAdapterNotFoundError, match="Unknown dataset adapter"):
        registry.get("missing")


def test_adapter_only_reads_source_file():
    before = FIXTURE_PATH.read_bytes()

    list(DiseaseDiagnosisAdapter().load(FIXTURE_PATH))

    assert FIXTURE_PATH.read_bytes() == before
