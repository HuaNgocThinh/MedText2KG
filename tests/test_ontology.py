"""Ontology loading and malformed configuration regression tests."""

import pytest
import yaml

from medtext2kg.ontology.loader import OntologyLoadError, load_ontology
from medtext2kg.ontology.models import Ontology, PropertyDefinition


def test_load_ontology():
    ontology = load_ontology()
    assert isinstance(ontology, Ontology)
    assert {entity.name for entity in ontology.entity_types} == {
        "Patient",
        "Disease",
        "Drug",
        "Symptom",
    }
    assert {rel.name: (rel.domain, rel.range) for rel in ontology.relation_types} == {
        "HAS_DISEASE": ("Patient", "Disease"),
        "HAS_SYMPTOM": ("Patient", "Symptom"),
        "TAKES": ("Patient", "Drug"),
        "TREATS": ("Drug", "Disease"),
    }
    for entity in ontology.entity_types:
        expected = (
            {"patient_id"}
            if entity.name == "Patient"
            else {
                "concept_id",
                "name",
                "surface_form",
            }
        )
        assert {prop.name for prop in entity.properties} == expected
        assert all(isinstance(prop, PropertyDefinition) for prop in entity.properties)
        assert {p.name for p in entity.properties if p.required} == (
            {"patient_id"} if entity.name == "Patient" else {"name"}
        )
    for relation in ontology.relation_types:
        props = {prop.name: prop for prop in relation.properties}
        expected = {"confidence", "negated", "temporal", "provenance"}
        if relation.name == "TAKES":
            expected |= {"dose", "unit", "frequency"}
            assert props["dose"].type == "number"
        assert set(props) == expected
        assert props["negated"].default is False
        assert props["confidence"].type == "float"
        assert props["provenance"].type == "object"


@pytest.mark.parametrize("content", ["", "[", "[]", "null", "version: 1", "unknown: true"])
def test_malformed_yaml(tmp_path, content):
    path = tmp_path / "ontology.yaml"
    path.write_text(content)
    with pytest.raises(OntologyLoadError, match="Unable to load ontology"):
        load_ontology(path)


@pytest.mark.parametrize("defect", ["domain", "duplicate", "property", "extra", "default"])
def test_invalid_definitions(tmp_path, defect):
    data = load_ontology().model_dump()
    if defect == "domain":
        data["relation_types"][0]["domain"] = "Missing"
    elif defect == "duplicate":
        data["entity_types"].append(data["entity_types"][0])
    elif defect == "property":
        data["entity_types"][0]["properties"][0]["type"] = "unsupported"
    elif defect == "extra":
        data["relation_types"][0]["typo"] = True
    else:
        data["entity_types"][0]["properties"][0]["default"] = False
    path = tmp_path / "ontology.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(OntologyLoadError):
        load_ontology(path)


def test_missing_file(tmp_path):
    with pytest.raises(OntologyLoadError, match="missing.yaml"):
        load_ontology(tmp_path / "missing.yaml")
