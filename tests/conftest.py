"""Small synthetic examples for the Release 1 graph contracts."""

import pytest


@pytest.fixture(params=["HAS_DISEASE", "TAKES", "TREATS"])
def graph_example(request):
    patient = {"id": "patient_1", "type": "Patient", "properties": {"patient_id": "P001"}}
    disease = {
        "id": "disease_1",
        "type": "Disease",
        "canonical_name": "Hypertension",
        "surface_form": "high blood pressure",
    }
    drug = {"id": "drug_1", "type": "Drug", "canonical_name": "Amlodipine"}
    source, target = {
        "HAS_DISEASE": (patient, disease),
        "TAKES": (patient, drug),
        "TREATS": (drug, disease),
    }[request.param]
    return {
        "document_id": "doc_1",
        "entities": [source, target],
        "relations": [{"source": source["id"], "relation": request.param, "target": target["id"]}],
        "metadata": {},
    }
