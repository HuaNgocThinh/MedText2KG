"""Deterministic source-to-text templates for dataset preparation."""

import unicodedata
from collections.abc import Sequence


def normalize_source_text(value: str) -> str:
    """Normalize Unicode and whitespace while retaining the source wording."""
    return " ".join(unicodedata.normalize("NFKC", value).split())


def canonicalize_medical_label(value: str) -> str:
    """Return a stable display form used by deterministic Gold GraphIR."""
    normalized = normalize_source_text(value)
    if not normalized:
        raise ValueError("medical label must not be empty")
    return normalized.casefold().capitalize()


def generate_disease_diagnosis_text(symptoms: Sequence[str], diagnosis: str) -> str:
    """Generate Text Generation V1 without an LLM or medical inference."""
    if len(symptoms) != 3:
        raise ValueError("exactly three symptoms are required")

    normalized_symptoms = [normalize_source_text(value).casefold() for value in symptoms]
    if any(not value for value in normalized_symptoms):
        raise ValueError("symptoms must not be empty")

    normalized_diagnosis = normalize_source_text(diagnosis).casefold()
    if not normalized_diagnosis:
        raise ValueError("diagnosis must not be empty")

    text = (
        "The patient reports "
        f"{normalized_symptoms[0]}, {normalized_symptoms[1]}, "
        f"and {normalized_symptoms[2]}."
    )
    if normalized_diagnosis != "healthy":
        text += f" The patient has been diagnosed with {normalized_diagnosis}."
    return text
