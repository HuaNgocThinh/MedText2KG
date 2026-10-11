"""Synthetic tests for the explicit R3 ontology and unchanged R2 validation."""

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from medtext2kg.ontology.loader import load_ontology
from medtext2kg.ontology.r3_schema import (
    R3_ENTITY_TYPES,
    R3_ONTOLOGY_ID,
    R3_ONTOLOGY_SCHEMA_VERSION,
    R3_RELATION_ENDPOINTS,
    R3Ontology,
    R3OntologyLoadError,
    load_r3_ontology,
)
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.validation.ontology_validator import (
    DUPLICATE_ENTITY_ID,
    ENTITY_TYPE_NOT_ALLOWED,
    INVALID_RELATION_DOMAIN,
    INVALID_RELATION_RANGE,
    RELATION_TYPE_NOT_ALLOWED,
    OntologyValidator,
)

CONFIG_PATH = Path("configs/ontology/r3_ontology_v1.yaml")
DOC_PATH = Path("docs/r3/ontology_v1.md")


def entity(entity_id, entity_type):
    properties = (
        {"patient_id": "P001"} if entity_type == "Patient" else {"name": f"Synthetic {entity_type}"}
    )
    return {"id": entity_id, "type": entity_type, "properties": properties}


def relation_graph(source_type, relation_type, target_type):
    return GraphIR(
        document_id="synthetic-r3-fixture",
        entities=[entity("source-1", source_type), entity("target-1", target_type)],
        relations=[
            {
                "id": "relation-1",
                "source": "source-1",
                "relation": relation_type,
                "target": "target-1",
            }
        ],
    )


def error_codes(result):
    return [error.code for error in result.errors]


@pytest.fixture
def r3_ontology():
    return load_r3_ontology(CONFIG_PATH)


@pytest.fixture
def r3_validator(r3_ontology):
    return OntologyValidator(r3_ontology)


def test_r3_ontology_identity(r3_ontology):
    assert r3_ontology.ontology_id == R3_ONTOLOGY_ID == "r3_ontology_v1"


def test_r3_schema_version(r3_ontology):
    assert r3_ontology.schema_version == R3_ONTOLOGY_SCHEMA_VERSION == 1


def test_all_required_entity_types_exist(r3_ontology):
    assert tuple(item.name for item in r3_ontology.entity_types) == R3_ENTITY_TYPES
    assert set(R3_ENTITY_TYPES) == {"Patient", "Disease", "Drug", "Symptom", "Test"}


def test_all_required_relations_and_endpoints_exist(r3_ontology):
    observed = tuple((item.name, item.domain, item.range) for item in r3_ontology.relation_types)
    expected = tuple(
        (str(name), str(domain), str(target)) for name, domain, target in R3_RELATION_ENDPOINTS
    )
    assert observed == expected


def test_unknown_entity_type_is_rejected(r3_validator):
    graph = GraphIR(entities=[entity("unknown-1", "UnknownClinicalType")])
    result = r3_validator.validate(graph)

    assert error_codes(result) == [ENTITY_TYPE_NOT_ALLOWED]
    assert "UnknownClinicalType" in result.errors[0].message


def test_unknown_relation_is_rejected(r3_validator):
    graph = relation_graph("Patient", "DIAGNOSED_BY", "Test")
    result = r3_validator.validate(graph)

    assert error_codes(result) == [RELATION_TYPE_NOT_ALLOWED]
    assert "DIAGNOSED_BY" in result.errors[0].message


@pytest.mark.parametrize(
    ("source_type", "relation_type", "target_type"),
    [
        ("Patient", "HAS_DISEASE", "Disease"),
        ("Patient", "HAS_SYMPTOM", "Symptom"),
        ("Patient", "TAKES", "Drug"),
        ("Drug", "TREATS", "Disease"),
        ("Patient", "UNDERWENT_TEST", "Test"),
        ("Test", "INDICATES", "Disease"),
    ],
)
def test_valid_r3_relation_is_accepted(r3_validator, source_type, relation_type, target_type):
    result = r3_validator.validate(relation_graph(source_type, relation_type, target_type))
    assert result.is_valid is True
    assert result.errors == []


@pytest.mark.parametrize(
    ("source_type", "relation_type", "target_type", "expected_codes"),
    [
        (
            "Disease",
            "HAS_SYMPTOM",
            "Patient",
            [INVALID_RELATION_DOMAIN, INVALID_RELATION_RANGE],
        ),
        ("Drug", "HAS_DISEASE", "Disease", [INVALID_RELATION_DOMAIN]),
        (
            "Test",
            "TAKES",
            "Drug",
            [INVALID_RELATION_DOMAIN],
        ),
        ("Patient", "INDICATES", "Disease", [INVALID_RELATION_DOMAIN]),
    ],
)
def test_invalid_endpoint_combinations_fail_closed(
    r3_validator,
    source_type,
    relation_type,
    target_type,
    expected_codes,
):
    result = r3_validator.validate(relation_graph(source_type, relation_type, target_type))
    assert error_codes(result) == expected_codes
    assert result.is_valid is False


def test_relation_direction_matters(r3_validator):
    result = r3_validator.validate(relation_graph("Disease", "INDICATES", "Test"))
    assert error_codes(result) == [INVALID_RELATION_DOMAIN, INVALID_RELATION_RANGE]
    assert result.errors[0].details["expected_type"] == "Test"
    assert result.errors[1].details["expected_type"] == "Disease"


def test_duplicate_graph_entity_ids_follow_existing_validation_rule(r3_validator):
    graph = GraphIR(entities=[entity("duplicate", "Patient"), entity("duplicate", "Patient")])
    result = r3_validator.validate(graph)

    assert error_codes(result) == [DUPLICATE_ENTITY_ID]


def test_r3_serialization_round_trip_is_deterministic(r3_ontology):
    encoded = r3_ontology.model_dump_json()
    decoded = R3Ontology.model_validate_json(encoded)

    assert decoded == r3_ontology
    assert decoded.model_dump_json() == encoded


def test_duplicate_ontology_definitions_are_rejected(tmp_path):
    payload = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    payload["relation_types"].append(deepcopy(payload["relation_types"][0]))
    invalid_path = tmp_path / "duplicate-r3-ontology.yaml"
    invalid_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(R3OntologyLoadError, match="Duplicate names in relation_types"):
        load_r3_ontology(invalid_path)


@pytest.mark.parametrize(
    ("source_type", "relation_type", "target_type"),
    [
        ("Patient", "HAS_DISEASE", "Disease"),
        ("Patient", "HAS_SYMPTOM", "Symptom"),
        ("Patient", "TAKES", "Drug"),
        ("Drug", "TREATS", "Disease"),
    ],
)
def test_r2_regression_relations_still_pass(source_type, relation_type, target_type):
    validator = OntologyValidator(load_ontology())
    result = validator.validate(relation_graph(source_type, relation_type, target_type))
    assert result.is_valid is True


@pytest.mark.parametrize(
    ("source_type", "relation_type", "target_type"),
    [
        ("Disease", "HAS_DISEASE", "Disease"),
        ("Drug", "HAS_SYMPTOM", "Symptom"),
        ("Test", "TAKES", "Drug"),
        ("Patient", "TREATS", "Disease"),
    ],
)
def test_r2_invalid_combinations_remain_invalid(source_type, relation_type, target_type):
    validator = OntologyValidator(load_ontology())
    result = validator.validate(relation_graph(source_type, relation_type, target_type))
    assert result.is_valid is False


def test_r3_selection_is_explicit_and_r2_default_is_unchanged():
    r2 = load_ontology()
    r3 = load_r3_ontology()

    assert not hasattr(r2, "ontology_id")
    assert "Test" not in {item.name for item in r2.entity_types}
    assert r3.ontology_id == R3_ONTOLOGY_ID
    assert "Test" in {item.name for item in r3.entity_types}


def test_missing_r3_config_never_falls_back_to_r2(tmp_path):
    missing = tmp_path / "missing-r3-ontology.yaml"
    with pytest.raises(R3OntologyLoadError, match="missing-r3-ontology.yaml"):
        load_r3_ontology(missing)


def test_wrong_r3_identity_never_falls_back(tmp_path):
    payload = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    payload["ontology_id"] = "unknown_ontology"
    invalid_path = tmp_path / "wrong-identity.yaml"
    invalid_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(R3OntologyLoadError, match="r3_ontology_v1"):
        load_r3_ontology(invalid_path)


def test_config_loads_deterministically():
    first = load_r3_ontology(CONFIG_PATH)
    second = load_r3_ontology(CONFIG_PATH)
    assert first == second
    assert first.model_dump_json() == second.model_dump_json()


def test_gold_graph_ir_policy_fails_closed(r3_ontology):
    policy = r3_ontology.gold_graph_ir_policy
    assert policy.text_supported_facts_only is True
    assert policy.external_clinical_inference_allowed is False
    assert policy.infer_test_indication_allowed is False
    assert policy.infer_drug_treatment_allowed is False
    assert policy.negated_findings_are_positive is False
    assert policy.historical_diagnoses_are_current is False
    assert policy.uncertain_diagnoses_are_confirmed is False
    assert policy.conflicting_information_requires_adjudication is True
    assert policy.meaning_altering_requires_own_gold is True


def test_backward_compatibility_metadata_is_explicit(r3_ontology):
    compatibility = r3_ontology.backward_compatibility
    assert compatibility.r2_default_ontology_unchanged is True
    assert compatibility.r2_entity_types_preserved is True
    assert compatibility.r2_relation_types_preserved is True


def test_docs_config_and_code_identities_match(r3_ontology):
    documentation = DOC_PATH.read_text(encoding="utf-8")
    assert r3_ontology.ontology_id == R3_ONTOLOGY_ID
    assert r3_ontology.schema_version == R3_ONTOLOGY_SCHEMA_VERSION
    assert f"`{R3_ONTOLOGY_ID}`" in documentation
    assert f"`{R3_ONTOLOGY_SCHEMA_VERSION}`" in documentation
