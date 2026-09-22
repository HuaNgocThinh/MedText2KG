"""Unit tests for every deterministic ontology validation rule."""

import pytest

from medtext2kg.ontology.loader import load_ontology
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.validation.models import (
    ValidationError,
    ValidationResult,
    ValidationSeverity,
)
from medtext2kg.validation.ontology_validator import (
    DUPLICATE_ENTITY_ID,
    ENTITY_TYPE_NOT_ALLOWED,
    INVALID_PROPERTY_TYPE,
    INVALID_RELATION_DOMAIN,
    INVALID_RELATION_RANGE,
    RELATION_TYPE_NOT_ALLOWED,
    SOURCE_ENTITY_NOT_FOUND,
    TARGET_ENTITY_NOT_FOUND,
    UNKNOWN_ENTITY_PROPERTY,
    UNKNOWN_RELATION_PROPERTY,
    OntologyValidator,
    validate_graph_ir,
)


def entity(entity_id, entity_type, properties=None):
    return {
        "id": entity_id,
        "type": entity_type,
        "properties": properties or {},
    }


def relation(source, relation_type, target, **values):
    return {
        "source": source,
        "relation": relation_type,
        "target": target,
        **values,
    }


@pytest.fixture
def validator():
    return OntologyValidator(load_ontology())


def validate(validator, entities, relations=()):
    return validator.validate(GraphIR(entities=entities, relations=relations))


def error_codes(result):
    return [error.code for error in result.errors]


def test_validation_models_and_valid_graph(validator):
    graph = GraphIR(
        entities=[
            entity("p1", "Patient", {"patient_id": "P001"}),
            entity("d1", "Disease", {"name": "Hypertension"}),
        ],
        relations=[relation("p1", "HAS_DISEASE", "d1")],
    )

    result = validator.validate(graph)

    assert isinstance(result, ValidationResult)
    assert result.is_valid is True
    assert result.valid is True
    assert result.errors == []
    assert ValidationSeverity.ERROR.value == "error"
    assert validate_graph_ir(graph).is_valid is True


def test_entity_type_not_allowed(validator):
    result = validate(validator, [entity("x1", "Procedure")])

    assert error_codes(result) == [ENTITY_TYPE_NOT_ALLOWED]
    assert result.errors[0].entity_id == "x1"
    assert "Procedure" in result.errors[0].message
    assert result.errors[0].severity is ValidationSeverity.ERROR


def test_relation_type_not_allowed(validator):
    result = validate(
        validator,
        [entity("p1", "Patient"), entity("d1", "Disease")],
        [relation("p1", "DIAGNOSED_WITH", "d1")],
    )

    assert error_codes(result) == [RELATION_TYPE_NOT_ALLOWED]
    assert result.errors[0].relation_index == 0
    assert "DIAGNOSED_WITH" in result.errors[0].message


def test_duplicate_entity_id(validator):
    result = validate(
        validator,
        [entity("p1", "Patient"), entity("p1", "Patient")],
    )

    assert error_codes(result) == [DUPLICATE_ENTITY_ID]
    assert result.errors[0].entity_id == "p1"
    assert result.errors[0].entity_index == 1
    assert result.errors[0].details["first_entity_index"] == 0


def test_missing_source_and_target_are_both_reported(validator):
    result = validate(
        validator,
        [],
        [relation("missing-source", "HAS_DISEASE", "missing-target", id="r1")],
    )

    assert error_codes(result) == [SOURCE_ENTITY_NOT_FOUND, TARGET_ENTITY_NOT_FOUND]
    assert all(error.relation_id == "r1" for error in result.errors)
    assert "missing-source" in result.errors[0].message
    assert "missing-target" in result.errors[1].message


def test_invalid_relation_domain(validator):
    result = validate(
        validator,
        [entity("drug1", "Drug"), entity("d1", "Disease")],
        [relation("drug1", "HAS_DISEASE", "d1")],
    )

    assert error_codes(result) == [INVALID_RELATION_DOMAIN]
    assert result.errors[0].details == {
        "source": "drug1",
        "expected_type": "Patient",
        "actual_type": "Drug",
    }


def test_invalid_relation_range(validator):
    result = validate(
        validator,
        [entity("p1", "Patient"), entity("drug1", "Drug")],
        [relation("p1", "HAS_DISEASE", "drug1")],
    )

    assert error_codes(result) == [INVALID_RELATION_RANGE]
    assert result.errors[0].details == {
        "target": "drug1",
        "expected_type": "Disease",
        "actual_type": "Drug",
    }


def test_unknown_entity_property(validator):
    result = validate(
        validator,
        [entity("p1", "Patient", {"patient_id": "P001", "age": 42})],
    )

    assert error_codes(result) == [UNKNOWN_ENTITY_PROPERTY]
    assert result.errors[0].property_name == "age"
    assert "Patient" in result.errors[0].message


def test_unknown_relation_property(validator):
    result = validate(
        validator,
        [entity("p1", "Patient"), entity("drug1", "Drug")],
        [relation("p1", "TAKES", "drug1", properties={"route": "oral"})],
    )

    assert error_codes(result) == [UNKNOWN_RELATION_PROPERTY]
    assert result.errors[0].property_name == "route"
    assert "TAKES" in result.errors[0].message


@pytest.mark.parametrize(
    ("owner", "property_name", "value", "expected_type"),
    [
        ("entity", "patient_id", 123, "string"),
        ("relation", "dose", "5", "number"),
        ("relation", "dose", True, "number"),
        ("relation", "unit", 5, "string"),
        ("relation", "negated", "false", "boolean"),
        ("relation", "provenance", [], "object"),
    ],
)
def test_invalid_property_type(validator, owner, property_name, value, expected_type):
    entities = [
        entity("p1", "Patient", {"patient_id": 123} if owner == "entity" else {}),
        entity("drug1", "Drug"),
    ]
    properties = {} if owner == "entity" else {property_name: value}

    result = validate(
        validator,
        entities,
        [relation("p1", "TAKES", "drug1", properties=properties)],
    )

    assert error_codes(result) == [INVALID_PROPERTY_TYPE]
    assert result.errors[0].property_name == property_name
    assert result.errors[0].details["expected_type"] == expected_type


def test_negated_true_keeps_valid_relation_valid(validator):
    result = validate(
        validator,
        [entity("p1", "Patient"), entity("s1", "Symptom")],
        [relation("p1", "HAS_SYMPTOM", "s1", negated=True)],
    )

    assert result.is_valid is True
    assert result.errors == []


def test_collects_multiple_errors_in_deterministic_order(validator):
    graph = GraphIR(
        entities=[
            entity("duplicate", "Procedure", {"z_unknown": True, "a_unknown": True}),
            entity("duplicate", "Patient", {"patient_id": 123}),
            entity("drug1", "Drug"),
        ],
        relations=[
            relation(
                "missing",
                "TAKES",
                "duplicate",
                properties={"route": "oral", "dose": "five"},
            ),
            relation("drug1", "TREATS", "missing-target"),
        ],
    )

    first = validator.validate(graph)
    second = validator.validate(graph)

    assert first == second
    assert first.is_valid is False
    assert error_codes(first) == [
        ENTITY_TYPE_NOT_ALLOWED,
        DUPLICATE_ENTITY_ID,
        INVALID_PROPERTY_TYPE,
        INVALID_PROPERTY_TYPE,
        UNKNOWN_RELATION_PROPERTY,
        SOURCE_ENTITY_NOT_FOUND,
        INVALID_RELATION_RANGE,
        TARGET_ENTITY_NOT_FOUND,
    ]
    assert all(isinstance(error, ValidationError) for error in first.errors)
    assert all(error.message for error in first.errors)
