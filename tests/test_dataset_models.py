"""Tests for canonical Release 2 dataset and manifest models."""

import pytest
from pydantic import ValidationError

from medtext2kg.datasets.loader import DatasetManifestLoadError, load_dataset_manifest
from medtext2kg.datasets.models import DatasetSample


@pytest.mark.parametrize("field", ["id", "source", "text"])
def test_dataset_sample_rejects_blank_required_strings(field):
    values = {"id": "sample-1", "source": "fixture", "text": "Medical text."}
    values[field] = "   "

    with pytest.raises(ValidationError, match="whitespace-only"):
        DatasetSample(**values)


def test_dataset_sample_mutable_metadata_is_independent():
    first = DatasetSample(id="one", source="fixture", text="First.")
    second = DatasetSample(id="two", source="fixture", text="Second.")

    first.source_metadata["age"] = 42

    assert second.source_metadata == {}


def test_curated_manifest_loads_without_being_modified():
    manifest = load_dataset_manifest("data/manifests/disease_diagnosis_dataset.yaml")

    assert manifest.name == "disease_diagnosis_dataset"
    assert manifest.files[0].records == 2000
    assert manifest.schema_definition.id_column == "Patient_ID"
    assert manifest.ontology_mapping["diagnosis"]["excluded_values"] == ["Healthy"]


def test_malformed_manifest_fails_clearly(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("name: incomplete\n", encoding="utf-8")

    with pytest.raises(DatasetManifestLoadError, match="Unable to load dataset manifest"):
        load_dataset_manifest(path)
