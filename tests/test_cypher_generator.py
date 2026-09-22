"""Tests for deterministic and injection-safe Cypher generation."""

import pytest

from medtext2kg.cypher.generator import (
    NODE_IDENTITY_STRATEGIES,
    CypherGenerationError,
    CypherGenerator,
    CypherStatement,
    generate_cypher,
)
from medtext2kg.schemas.graph import GraphIR


@pytest.fixture
def generator():
    return CypherGenerator()


def make_graph(entities, relations=()):
    return GraphIR(entities=entities, relations=relations)


def patient(entity_id="p1", patient_id="P001"):
    return {"id": entity_id, "type": "Patient", "properties": {"patient_id": patient_id}}


def clinical_entity(entity_id, entity_type, *, concept_id=None, canonical_name=None):
    return {
        "id": entity_id,
        "type": entity_type,
        "concept_id": concept_id,
        "canonical_name": canonical_name,
    }


def relationship(source, relation_type, target, **values):
    return {"source": source, "relation": relation_type, "target": target, **values}


def test_patient_merge_uses_patient_id_parameter(generator):
    statement = generator.generate(make_graph([patient()]))[0]

    assert isinstance(statement, CypherStatement)
    assert statement.query == (
        "MERGE (node:Patient {patient_id: $identity_value})\nSET node += $properties"
    )
    assert statement.cypher == statement.query
    assert statement.parameters == {
        "identity_value": "P001",
        "properties": {"patient_id": "P001"},
    }
    assert "P001" not in statement.query


@pytest.mark.parametrize("entity_type", ["Disease", "Drug", "Symptom"])
def test_concept_id_is_preferred_over_canonical_name(generator, entity_type):
    graph = make_graph(
        [
            clinical_entity(
                "e1",
                entity_type,
                concept_id="C001",
                canonical_name="Display name",
            )
        ]
    )

    statement = generator.generate(graph)[0]

    assert f"MERGE (node:{entity_type} {{concept_id: $identity_value}})" in statement.query
    assert statement.parameters["identity_value"] == "C001"
    assert statement.parameters["properties"] == {
        "concept_id": "C001",
        "canonical_name": "Display name",
    }


@pytest.mark.parametrize("entity_type", ["Disease", "Drug", "Symptom"])
def test_canonical_name_is_fallback_identity(generator, entity_type):
    statement = generator.generate(
        make_graph([clinical_entity("e1", entity_type, canonical_name="Fallback name")])
    )[0]

    assert f"MERGE (node:{entity_type} {{canonical_name: $identity_value}})" in statement.query
    assert statement.parameters["identity_value"] == "Fallback name"
    assert NODE_IDENTITY_STRATEGIES[entity_type] == ("concept_id", "canonical_name")


def test_ontology_property_form_can_supply_identity(generator):
    graph = make_graph(
        [
            {
                "id": "d1",
                "type": "Disease",
                "properties": {"concept_id": "D001", "name": "Hypertension"},
            }
        ]
    )

    statement = generator.generate(graph)[0]

    assert statement.parameters == {
        "identity_value": "D001",
        "properties": {"concept_id": "D001", "canonical_name": "Hypertension"},
    }


@pytest.mark.parametrize(
    ("relation_type", "source", "target", "expected_fragment"),
    [
        (
            "HAS_DISEASE",
            patient(),
            clinical_entity("d1", "Disease", canonical_name="Hypertension"),
            "(source)-[relationship:HAS_DISEASE]->(target)",
        ),
        (
            "HAS_SYMPTOM",
            patient(),
            clinical_entity("s1", "Symptom", canonical_name="Headache"),
            "(source)-[relationship:HAS_SYMPTOM]->(target)",
        ),
        (
            "TAKES",
            patient(),
            clinical_entity("m1", "Drug", canonical_name="Amlodipine"),
            "(source)-[relationship:TAKES]->(target)",
        ),
        (
            "TREATS",
            clinical_entity("m1", "Drug", canonical_name="Amlodipine"),
            clinical_entity("d1", "Disease", canonical_name="Hypertension"),
            "(source)-[relationship:TREATS]->(target)",
        ),
    ],
)
def test_all_supported_relationships(generator, relation_type, source, target, expected_fragment):
    graph = make_graph(
        [source, target],
        [relationship(source["id"], relation_type, target["id"])],
    )

    statements = generator.generate(graph)
    relation_statement = statements[-1]

    assert len(statements) == 3
    assert expected_fragment in relation_statement.query
    assert relation_statement.parameters["source_identity"]
    assert relation_statement.parameters["target_identity"]
    assert relation_statement.parameters["properties"] == {"negated": False}


def test_relationship_metadata_uses_parameters(generator):
    graph = make_graph(
        [patient(), clinical_entity("d1", "Disease", canonical_name="Hypertension")],
        [
            relationship(
                "p1",
                "HAS_DISEASE",
                "d1",
                confidence=0.91,
                negated=True,
                temporal="historical",
            )
        ],
    )

    statement = generator.generate(graph)[-1]

    assert statement.parameters["properties"] == {
        "confidence": 0.91,
        "negated": True,
        "temporal": "historical",
    }
    assert "0.91" not in statement.query
    assert "historical" not in statement.query


def test_relationship_metadata_in_properties_is_supported(generator):
    graph = make_graph(
        [patient(), clinical_entity("s1", "Symptom", canonical_name="Headache")],
        [
            relationship(
                "p1",
                "HAS_SYMPTOM",
                "s1",
                properties={"confidence": 0.75, "negated": True, "temporal": "current"},
            )
        ],
    )

    statement = generator.generate(graph)[-1]

    assert statement.parameters["properties"] == {
        "confidence": 0.75,
        "negated": True,
        "temporal": "current",
    }


def test_takes_supports_dose_unit_and_frequency(generator):
    graph = make_graph(
        [patient(), clinical_entity("m1", "Drug", concept_id="RX001")],
        [
            relationship(
                "p1",
                "TAKES",
                "m1",
                confidence=0.88,
                properties={"dose": 5, "unit": "mg", "frequency": "daily"},
            )
        ],
    )

    statement = generator.generate(graph)[-1]

    assert statement.parameters == {
        "source_identity": "P001",
        "target_identity": "RX001",
        "properties": {
            "confidence": 0.88,
            "negated": False,
            "dose": 5,
            "unit": "mg",
            "frequency": "daily",
        },
    }
    assert all(str(value) not in statement.query for value in (0.88, 5, "mg", "daily"))


def test_generation_is_deterministic_and_nodes_precede_relationships(generator):
    graph = make_graph(
        [patient(), clinical_entity("m1", "Drug", canonical_name="Amlodipine")],
        [relationship("p1", "TAKES", "m1")],
    )

    first = generator.generate(graph)
    second = generator.generate(graph)

    assert first == second
    assert first[0].query.startswith("MERGE (node:Patient")
    assert first[1].query.startswith("MERGE (node:Drug")
    assert first[2].query.startswith("MATCH (source:Patient")
    assert generate_cypher(graph) == first


def test_values_that_look_like_cypher_are_never_interpolated(generator):
    malicious_value = "P001'}) MATCH (n) DETACH DELETE n //"
    graph = make_graph(
        [
            patient(patient_id=malicious_value),
            clinical_entity("d1", "Disease", canonical_name="Hypertension"),
        ],
        [relationship("p1", "HAS_DISEASE", "d1", temporal=malicious_value)],
    )

    statements = generator.generate(graph)

    assert all(malicious_value not in statement.query for statement in statements)
    assert statements[0].parameters["identity_value"] == malicious_value
    assert statements[-1].parameters["properties"]["temporal"] == malicious_value


def test_arbitrary_relationship_type_is_rejected(generator):
    graph = make_graph(
        [patient(), clinical_entity("d1", "Disease", canonical_name="Hypertension")],
        [relationship("p1", "HAS_DISEASE]->(x) DETACH DELETE x //", "d1")],
    )

    with pytest.raises(CypherGenerationError, match="RELATION_TYPE_NOT_ALLOWED") as exc_info:
        generator.generate(graph)

    assert exc_info.value.validation_result is not None
    assert exc_info.value.validation_result.is_valid is False


@pytest.mark.parametrize(
    "entity",
    [
        {"id": "p1", "type": "Patient"},
        {"id": "d1", "type": "Disease"},
        {"id": "m1", "type": "Drug", "canonical_name": "   "},
    ],
)
def test_missing_usable_node_identity_is_rejected(generator, entity):
    with pytest.raises(CypherGenerationError, match="no usable identity"):
        generator.generate(make_graph([entity]))
