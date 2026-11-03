"""Clinical dataset loader and narrative note generator for Milestone R4-05.

Reads disease_diagnosis.csv and generates natural clinical narrative notes
for system profiling and high-throughput benchmarking.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Generator
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_CANDIDATE_PATHS = [
    Path("disease_diagnosis.csv"),
    Path("data/raw/disease_diagnosis/disease_diagnosis.csv"),
]


class ClinicalDatasetLoader:
    """Loads disease_diagnosis.csv and generates natural clinical narrative notes."""

    def __init__(self, file_path: Path | str | None = None) -> None:
        self.file_path = self._resolve_path(file_path)

    @classmethod
    def _resolve_path(cls, path: Path | str | None) -> Path:
        """Resolve valid path to disease_diagnosis.csv across common candidate paths."""
        if path is not None:
            p = Path(path)
            if p.exists():
                return p
            raise FileNotFoundError(f"Specified clinical dataset not found at: {p}")

        # Check candidate locations
        for candidate in DEFAULT_CANDIDATE_PATHS:
            if candidate.exists():
                return candidate
            # Check relative to project root
            root_candidate = Path(__file__).resolve().parents[3] / candidate
            if root_candidate.exists():
                return root_candidate

        raise FileNotFoundError(
            f"Could not locate disease_diagnosis.csv in candidate paths: "
            f"{[str(c) for c in DEFAULT_CANDIDATE_PATHS]}"
        )

    @classmethod
    def generate_narrative(cls, row: dict[str, Any]) -> str:
        """Convert a tabular CSV row into a natural clinical narrative note."""
        patient_id = row.get("Patient_ID", "")
        age = row.get("Age", "")
        gender = row.get("Gender", "")
        s1 = row.get("Symptom_1", "")
        s2 = row.get("Symptom_2", "")
        s3 = row.get("Symptom_3", "")
        hr = row.get("Heart_Rate_bpm", "")
        temp = row.get("Body_Temperature_C", "")
        bp = row.get("Blood_Pressure_mmHg", "")
        spo2 = row.get("Oxygen_Saturation_%", "")
        diagnosis = row.get("Diagnosis", "")
        severity = row.get("Severity", "")
        plan = row.get("Treatment_Plan", "")

        return (
            f"Patient {patient_id} is a {age}-year-old {gender} presenting with "
            f"{s1}, {s2}, and {s3}. Vital signs: Heart Rate {hr} bpm, "
            f"Temperature {temp} C, BP {bp} mmHg, SpO2 {spo2}%. "
            f"Diagnosed with {diagnosis} ({severity}). Prescribed plan: {plan}."
        )

    def iter_records(self) -> Generator[dict[str, Any], None, None]:
        """Stream parsed clinical records row by row as a generator."""
        with open(self.file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                narrative = self.generate_narrative(row)
                pid = str(row.get("Patient_ID", "")).strip()

                # Safely parse numeric fields
                raw_age = row.get("Age", "")
                age_val: int | str = int(raw_age) if str(raw_age).isdigit() else str(raw_age)

                symptoms = [
                    s
                    for s in [row.get("Symptom_1"), row.get("Symptom_2"), row.get("Symptom_3")]
                    if s
                ]

                def _safe_float(val: Any) -> float | None:
                    try:
                        return float(val) if val is not None and str(val).strip() else None
                    except (ValueError, TypeError):
                        return None

                record: dict[str, Any] = {
                    "document_id": f"doc-patient-{pid}",
                    "patient_id": pid,
                    "text": narrative,
                    "raw_text": narrative,
                    "metadata": {
                        "age": age_val,
                        "gender": row.get("Gender", ""),
                        "symptoms": symptoms,
                        "heart_rate_bpm": _safe_float(row.get("Heart_Rate_bpm")),
                        "body_temperature_c": _safe_float(row.get("Body_Temperature_C")),
                        "blood_pressure_mmhg": row.get("Blood_Pressure_mmHg", ""),
                        "oxygen_saturation_pct": _safe_float(row.get("Oxygen_Saturation_%")),
                        "diagnosis": row.get("Diagnosis", ""),
                        "severity": row.get("Severity", ""),
                        "treatment_plan": row.get("Treatment_Plan", ""),
                    },
                }
                yield record

    def load_all(self) -> list[dict[str, Any]]:
        """Load all records from dataset into a list of dictionaries."""
        return list(self.iter_records())
