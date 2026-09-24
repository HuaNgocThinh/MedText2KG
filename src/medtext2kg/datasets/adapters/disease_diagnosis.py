"""Deterministic adapter for the synthetic Disease Diagnosis CSV."""

import csv
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from pydantic import ValidationError

from medtext2kg.datasets.adapters.base import DatasetErrorHandler, DatasetRowError
from medtext2kg.datasets.models import DatasetSample
from medtext2kg.datasets.text_generator import (
    canonicalize_medical_label,
    generate_disease_diagnosis_text,
    normalize_source_text,
)
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation

EXPECTED_COLUMNS = (
    "Patient_ID",
    "Age",
    "Gender",
    "Symptom_1",
    "Symptom_2",
    "Symptom_3",
    "Heart_Rate_bpm",
    "Body_Temperature_C",
    "Blood_Pressure_mmHg",
    "Oxygen_Saturation_%",
    "Diagnosis",
    "Severity",
    "Treatment_Plan",
)


class DatasetSchemaError(ValueError):
    """The CSV header does not match the supported source schema."""


def _id_component(value: str) -> str:
    component = re.sub(r"[^\w]+", "_", normalize_source_text(value).casefold()).strip("_")
    if not component:
        raise ValueError("cannot derive a deterministic entity ID from an empty label")
    return component


def _required(row: Mapping[str, str | None], field: str, row_number: int) -> str:
    value = row.get(field)
    if value is None or not value.strip():
        raise DatasetRowError(row_number, "value is required", field=field)
    return value.strip()


def _integer(row: Mapping[str, str | None], field: str, row_number: int) -> int:
    value = _required(row, field, row_number)
    try:
        return int(value)
    except ValueError as exc:
        raise DatasetRowError(row_number, "expected an integer", field=field) from exc


def _number(row: Mapping[str, str | None], field: str, row_number: int) -> float:
    value = _required(row, field, row_number)
    try:
        return float(value)
    except ValueError as exc:
        raise DatasetRowError(row_number, "expected a number", field=field) from exc


class DiseaseDiagnosisAdapter:
    """Map each CSV row to deterministic text and ontology-valid Gold GraphIR."""

    name = "disease_diagnosis"

    def load(
        self,
        path: Path,
        *,
        limit: int | None = None,
        on_error: DatasetErrorHandler | None = None,
    ) -> Iterable[DatasetSample]:
        path = Path(path)
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")

        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            actual_columns = tuple(reader.fieldnames or ())
            if actual_columns != EXPECTED_COLUMNS:
                raise DatasetSchemaError(
                    "Disease Diagnosis CSV columns do not match the required schema; "
                    f"expected {list(EXPECTED_COLUMNS)!r}, received {list(actual_columns)!r}"
                )

            for source_index, row in enumerate(reader):
                if limit is not None and source_index >= limit:
                    break
                row_number = source_index + 2
                try:
                    yield self._convert_row(row, row_number=row_number, source_file=path.name)
                except DatasetRowError as exc:
                    if on_error is None:
                        raise
                    on_error(exc)
                except (ValidationError, ValueError) as exc:
                    row_error = DatasetRowError(row_number, str(exc))
                    if on_error is None:
                        raise row_error from exc
                    on_error(row_error)

    def _convert_row(
        self,
        row: Mapping[str, str | None],
        *,
        row_number: int,
        source_file: str,
    ) -> DatasetSample:
        values = {field: _required(row, field, row_number) for field in EXPECTED_COLUMNS}
        patient_id = values["Patient_ID"]
        symptoms = [values[f"Symptom_{index}"] for index in range(1, 4)]
        diagnosis = values["Diagnosis"]
        sample_id = f"{self.name}:{patient_id}"
        patient_entity_id = f"patient:{_id_component(patient_id)}"

        entities = [
            MedicalEntity(
                id=patient_entity_id,
                type="Patient",
                properties={"patient_id": patient_id},
            )
        ]
        relations: list[MedicalRelation] = []
        symptom_entities: dict[str, MedicalEntity] = {}

        for source_symptom in symptoms:
            canonical_name = canonicalize_medical_label(source_symptom)
            symptom_key = canonical_name.casefold()
            symptom_entity = symptom_entities.get(symptom_key)
            if symptom_entity is None:
                symptom_id = f"symptom:{_id_component(canonical_name)}"
                symptom_entity = MedicalEntity(
                    id=symptom_id,
                    type="Symptom",
                    surface_form=source_symptom,
                    canonical_name=canonical_name,
                    properties={"name": canonical_name},
                )
                symptom_entities[symptom_key] = symptom_entity
                entities.append(symptom_entity)
                relations.append(
                    MedicalRelation(
                        id=f"has_symptom:{_id_component(patient_id)}:{_id_component(canonical_name)}",
                        source=patient_entity_id,
                        relation="HAS_SYMPTOM",
                        target=symptom_id,
                    )
                )

        if normalize_source_text(diagnosis).casefold() != "healthy":
            canonical_diagnosis = canonicalize_medical_label(diagnosis)
            disease_id = f"disease:{_id_component(canonical_diagnosis)}"
            entities.append(
                MedicalEntity(
                    id=disease_id,
                    type="Disease",
                    surface_form=diagnosis,
                    canonical_name=canonical_diagnosis,
                    properties={"name": canonical_diagnosis},
                )
            )
            relations.append(
                MedicalRelation(
                    id=f"has_disease:{_id_component(patient_id)}:{_id_component(canonical_diagnosis)}",
                    source=patient_entity_id,
                    relation="HAS_DISEASE",
                    target=disease_id,
                )
            )

        source_metadata = {
            "original_patient_id": patient_id,
            "age": _integer(row, "Age", row_number),
            "gender": values["Gender"],
            "heart_rate_bpm": _integer(row, "Heart_Rate_bpm", row_number),
            "body_temperature_c": _number(row, "Body_Temperature_C", row_number),
            "blood_pressure_mmhg": values["Blood_Pressure_mmHg"],
            "oxygen_saturation_percent": _integer(row, "Oxygen_Saturation_%", row_number),
            "diagnosis_label": diagnosis,
            "severity": values["Severity"],
            "treatment_plan": values["Treatment_Plan"],
            "source_file": source_file,
            "source_row_number": row_number,
        }
        gold_graph = GraphIR(
            document_id=sample_id,
            entities=entities,
            relations=relations,
            metadata={"dataset": self.name, "source_row_number": row_number},
        )
        return DatasetSample(
            id=sample_id,
            source=self.name,
            text=generate_disease_diagnosis_text(symptoms, diagnosis),
            source_metadata=source_metadata,
            gold_graph=gold_graph,
        )
