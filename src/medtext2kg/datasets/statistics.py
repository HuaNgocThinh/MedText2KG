"""Typed statistics for leakage-safe dataset splits."""

import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from medtext2kg.datasets.cleaner import collapse_whitespace
from medtext2kg.datasets.deduplication import (
    get_diagnosis_label,
    group_by_semantic_signature,
)
from medtext2kg.datasets.models import DatasetSample, DatasetSplit
from medtext2kg.datasets.splitter import (
    SPLIT_NAMES,
    DatasetSplitResult,
    SplitRatios,
    semantic_group_leakage_count,
)


class SplitStatistics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int
    target_ratios: dict[DatasetSplit, float]
    total_samples: int = Field(ge=0)
    unique_semantic_groups: int = Field(ge=0)
    duplicate_semantic_group_count: int = Field(ge=0)
    largest_semantic_group_size: int = Field(ge=0)
    samples_per_split: dict[DatasetSplit, int]
    groups_per_split: dict[DatasetSplit, int]
    actual_split_ratios: dict[DatasetSplit, float]
    diagnosis_distribution_overall: dict[str, int]
    diagnosis_distribution_per_split: dict[DatasetSplit, dict[str, int]]
    semantic_group_leakage_count: int = Field(ge=0)


def _display_diagnosis(sample: DatasetSample) -> str:
    return collapse_whitespace(get_diagnosis_label(sample)).casefold().capitalize()


def build_split_statistics(
    original_samples: list[DatasetSample],
    result: DatasetSplitResult,
    *,
    ratios: SplitRatios,
    seed: int,
) -> SplitStatistics:
    groups = group_by_semantic_signature(original_samples)
    total_samples = len(original_samples)
    samples_per_split = {split: len(result.samples_for(split)) for split in SPLIT_NAMES}
    groups_per_split = dict.fromkeys(SPLIT_NAMES, 0)
    for split in result.signature_assignments.values():
        groups_per_split[split] += 1

    diagnosis_distribution_overall = Counter(
        _display_diagnosis(sample) for sample in original_samples
    )
    diagnosis_names = sorted(diagnosis_distribution_overall)
    diagnosis_distribution_per_split: dict[DatasetSplit, dict[str, int]] = {}
    for split in SPLIT_NAMES:
        counts = Counter(_display_diagnosis(sample) for sample in result.samples_for(split))
        diagnosis_distribution_per_split[split] = {
            diagnosis: counts[diagnosis] for diagnosis in diagnosis_names
        }

    return SplitStatistics(
        seed=seed,
        target_ratios=ratios.as_dict(),
        total_samples=total_samples,
        unique_semantic_groups=len(groups),
        duplicate_semantic_group_count=sum(group.size > 1 for group in groups),
        largest_semantic_group_size=max((group.size for group in groups), default=0),
        samples_per_split=samples_per_split,
        groups_per_split=groups_per_split,
        actual_split_ratios={
            split: samples_per_split[split] / total_samples if total_samples else 0.0
            for split in SPLIT_NAMES
        },
        diagnosis_distribution_overall=dict(sorted(diagnosis_distribution_overall.items())),
        diagnosis_distribution_per_split=diagnosis_distribution_per_split,
        semantic_group_leakage_count=semantic_group_leakage_count(result),
    )


def write_split_statistics(statistics: SplitStatistics, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = statistics.model_dump(mode="json")
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
