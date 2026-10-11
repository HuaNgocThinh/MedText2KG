"""Exact semantic signatures and grouping without removing patient records."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from medtext2kg.datasets.cleaner import normalize_comparison_value
from medtext2kg.datasets.models import DatasetSample


class SemanticSignatureError(ValueError):
    """A canonical sample lacks data required for an exact semantic signature."""


@dataclass(frozen=True, slots=True)
class SemanticGroup:
    signature: str
    diagnosis: str
    samples: tuple[DatasetSample, ...]

    @property
    def size(self) -> int:
        return len(self.samples)


def get_diagnosis_label(sample: DatasetSample) -> str:
    diagnosis = sample.source_metadata.get("diagnosis_label")
    if not isinstance(diagnosis, str) or not diagnosis.strip():
        raise SemanticSignatureError(
            f"Sample {sample.id!r} requires a non-empty source_metadata.diagnosis_label"
        )
    return diagnosis


def get_symptom_names(sample: DatasetSample) -> list[str]:
    if sample.gold_graph is None:
        raise SemanticSignatureError(f"Sample {sample.id!r} requires gold_graph")

    symptoms: list[str] = []
    for entity in sample.gold_graph.entities:
        if entity.type != "Symptom":
            continue
        candidate = entity.canonical_name or entity.properties.get("name") or entity.surface_form
        if not isinstance(candidate, str) or not candidate.strip():
            raise SemanticSignatureError(
                f"Sample {sample.id!r} has a Symptom entity without a usable name"
            )
        symptoms.append(candidate)

    if not symptoms:
        raise SemanticSignatureError(f"Sample {sample.id!r} requires at least one Symptom")
    return symptoms


def semantic_signature(sample: DatasetSample) -> str:
    """Build diagnosis|sorted_symptoms using comparison-only normalization."""
    diagnosis = normalize_comparison_value(get_diagnosis_label(sample))
    symptoms = sorted(normalize_comparison_value(name) for name in get_symptom_names(sample))
    return "|".join([diagnosis, *symptoms])


def group_by_semantic_signature(samples: Iterable[DatasetSample]) -> tuple[SemanticGroup, ...]:
    grouped: dict[str, list[DatasetSample]] = defaultdict(list)
    for sample in samples:
        grouped[semantic_signature(sample)].append(sample)

    return tuple(
        SemanticGroup(
            signature=signature,
            diagnosis=signature.split("|", maxsplit=1)[0],
            samples=tuple(grouped[signature]),
        )
        for signature in sorted(grouped)
    )
