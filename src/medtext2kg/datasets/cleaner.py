"""Minimal deterministic cleaning for canonical dataset samples."""

import unicodedata
from collections.abc import Iterable

from medtext2kg.datasets.models import DatasetSample


def collapse_whitespace(value: str) -> str:
    """Trim and collapse whitespace without removing words or punctuation."""
    return " ".join(value.split())


def normalize_comparison_value(value: str) -> str:
    """Normalize a value only for deterministic comparison and signatures."""
    normalized = unicodedata.normalize("NFKC", collapse_whitespace(value)).casefold()
    return normalized.replace(" ", "_")


def clean_dataset_sample(sample: DatasetSample) -> DatasetSample:
    """Return a copy with minimally cleaned text and unchanged graph facts."""
    return sample.model_copy(
        deep=True,
        update={"text": collapse_whitespace(sample.text)},
    )


def clean_dataset_samples(samples: Iterable[DatasetSample]) -> list[DatasetSample]:
    return [clean_dataset_sample(sample) for sample in samples]
