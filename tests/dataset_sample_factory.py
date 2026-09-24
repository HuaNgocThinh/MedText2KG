"""Small synthetic canonical samples used by R2-02 unit tests."""

from collections.abc import Sequence

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation


def make_dataset_sample(
    sample_id: str,
    *,
    diagnosis: str = "Flu",
    symptoms: Sequence[str] = ("Fever", "Cough", "Fatigue"),
    text: str | None = None,
) -> DatasetSample:
    patient_id = f"patient:{sample_id}"
    entities = [
        MedicalEntity(
            id=patient_id,
            type="Patient",
            properties={"patient_id": sample_id},
        )
    ]
    relations: list[MedicalRelation] = []
    for index, symptom in enumerate(symptoms):
        symptom_id = f"symptom:{sample_id}:{index}"
        entities.append(
            MedicalEntity(
                id=symptom_id,
                type="Symptom",
                surface_form=symptom,
                canonical_name=symptom,
                properties={"name": symptom},
            )
        )
        relations.append(
            MedicalRelation(
                id=f"has_symptom:{sample_id}:{index}",
                source=patient_id,
                relation="HAS_SYMPTOM",
                target=symptom_id,
            )
        )

    if diagnosis.strip().casefold() != "healthy":
        disease_id = f"disease:{sample_id}"
        entities.append(
            MedicalEntity(
                id=disease_id,
                type="Disease",
                surface_form=diagnosis,
                canonical_name=diagnosis,
                properties={"name": diagnosis},
            )
        )
        relations.append(
            MedicalRelation(
                id=f"has_disease:{sample_id}",
                source=patient_id,
                relation="HAS_DISEASE",
                target=disease_id,
            )
        )

    return DatasetSample(
        id=sample_id,
        source="synthetic_test",
        text=text or f"Patient {sample_id} has recorded symptoms.",
        source_metadata={"diagnosis_label": diagnosis},
        gold_graph=GraphIR(
            document_id=sample_id,
            entities=entities,
            relations=relations,
            metadata={"fixture": True},
        ),
    )


def make_balanced_group_samples() -> list[DatasetSample]:
    """Forty samples: ten two-patient groups for each of two diagnoses."""
    samples: list[DatasetSample] = []
    for diagnosis in ("Healthy", "Flu"):
        for group_index in range(10):
            symptoms = (
                f"Symptom {group_index} A",
                f"Symptom {group_index} B",
                f"Symptom {group_index} C",
            )
            for patient_index in range(2):
                samples.append(
                    make_dataset_sample(
                        f"{diagnosis.casefold()}-{group_index}-{patient_index}",
                        diagnosis=diagnosis,
                        symptoms=symptoms if patient_index == 0 else tuple(reversed(symptoms)),
                    )
                )
    return samples
