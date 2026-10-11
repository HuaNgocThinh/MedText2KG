"""Deterministic group-aware splitting with leakage invariants."""

import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from medtext2kg.datasets.cleaner import clean_dataset_samples
from medtext2kg.datasets.deduplication import (
    SemanticGroup,
    group_by_semantic_signature,
    semantic_signature,
)
from medtext2kg.datasets.models import DatasetSample, DatasetSplit

SPLIT_NAMES: tuple[DatasetSplit, ...] = ("train", "validation", "test")


class DatasetSplitError(ValueError):
    """The requested split cannot satisfy the dataset contract."""


class SplitInvariantError(RuntimeError):
    """A split result lost, duplicated, mutated, or leaked a sample."""


@dataclass(frozen=True, slots=True)
class SplitRatios:
    train: float = 0.8
    validation: float = 0.1
    test: float = 0.1

    def __post_init__(self) -> None:
        values = self.as_dict()
        if any(not math.isfinite(value) or value <= 0 for value in values.values()):
            raise DatasetSplitError("split ratios must be finite and greater than zero")
        if not math.isclose(sum(values.values()), 1.0, rel_tol=0, abs_tol=1e-9):
            raise DatasetSplitError("train, validation, and test ratios must sum to 1")

    def as_dict(self) -> dict[DatasetSplit, float]:
        return {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        }


@dataclass(frozen=True, slots=True)
class DatasetSplitResult:
    splits: Mapping[DatasetSplit, tuple[DatasetSample, ...]]
    signature_assignments: Mapping[str, DatasetSplit]

    def samples_for(self, split: DatasetSplit) -> tuple[DatasetSample, ...]:
        return self.splits[split]


def _seeded_key(seed: int, *parts: str) -> str:
    value = "\0".join([str(seed), *parts]).encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def _assign_groups(
    groups: tuple[SemanticGroup, ...],
    ratios: SplitRatios,
    seed: int,
) -> dict[str, DatasetSplit]:
    groups_by_diagnosis: dict[str, list[SemanticGroup]] = defaultdict(list)
    for group in groups:
        groups_by_diagnosis[group.diagnosis].append(group)

    ratio_values = ratios.as_dict()
    assignments: dict[str, DatasetSplit] = {}
    for diagnosis in sorted(groups_by_diagnosis):
        diagnosis_groups = groups_by_diagnosis[diagnosis]
        diagnosis_total = sum(group.size for group in diagnosis_groups)
        targets = {split: diagnosis_total * ratio_values[split] for split in SPLIT_NAMES}
        counts: dict[DatasetSplit, int] = dict.fromkeys(SPLIT_NAMES, 0)
        ordered_groups = sorted(
            diagnosis_groups,
            key=lambda group: (
                -group.size,
                _seeded_key(seed, group.signature),
                group.signature,
            ),
        )

        for group in ordered_groups:

            def assignment_score(split: DatasetSplit) -> tuple[float, str]:
                projected = dict(counts)
                projected[split] += group.size
                error = sum(
                    ((projected[name] - targets[name]) / diagnosis_total) ** 2
                    for name in SPLIT_NAMES
                )
                return error, _seeded_key(seed, group.signature, split)

            selected = min(SPLIT_NAMES, key=assignment_score)
            assignments[group.signature] = selected
            counts[selected] += group.size

    return assignments


def split_dataset_samples(
    samples: Iterable[DatasetSample],
    *,
    ratios: SplitRatios | None = None,
    seed: int = 42,
) -> DatasetSplitResult:
    """Clean copies, keep exact semantic groups intact, and assign every sample once."""
    if type(seed) is not int:
        raise DatasetSplitError("seed must be an integer")
    ratio_config = ratios or SplitRatios()
    original_samples = list(samples)
    if not original_samples:
        raise DatasetSplitError("at least one DatasetSample is required")

    ids = [sample.id for sample in original_samples]
    duplicate_ids = sorted(sample_id for sample_id, count in Counter(ids).items() if count > 1)
    if duplicate_ids:
        raise DatasetSplitError(f"DatasetSample IDs must be unique; duplicates: {duplicate_ids}")

    cleaned_samples = clean_dataset_samples(original_samples)
    groups = group_by_semantic_signature(cleaned_samples)
    assignments = _assign_groups(groups, ratio_config, seed)
    output: dict[DatasetSplit, list[DatasetSample]] = {split: [] for split in SPLIT_NAMES}
    for sample in cleaned_samples:
        split = assignments[semantic_signature(sample)]
        output[split].append(sample.model_copy(deep=True, update={"split": split}))

    result = DatasetSplitResult(
        splits={split: tuple(output[split]) for split in SPLIT_NAMES},
        signature_assignments=assignments,
    )
    verify_split_invariants(original_samples, result)
    return result


def semantic_group_leakage_count(result: DatasetSplitResult) -> int:
    signature_splits: dict[str, set[DatasetSplit]] = defaultdict(set)
    for split in SPLIT_NAMES:
        for sample in result.samples_for(split):
            signature_splits[semantic_signature(sample)].add(split)
    return sum(len(splits) > 1 for splits in signature_splits.values())


def verify_split_invariants(
    original_samples: Iterable[DatasetSample],
    result: DatasetSplitResult,
) -> None:
    """Verify exclusivity, completeness, leakage safety, and GraphIR immutability."""
    originals = list(original_samples)
    original_by_id = {sample.id: sample for sample in originals}
    if len(original_by_id) != len(originals):
        raise SplitInvariantError("input contains duplicate sample IDs")

    id_sets = {split: {sample.id for sample in result.samples_for(split)} for split in SPLIT_NAMES}
    if id_sets["train"] & id_sets["validation"]:
        raise SplitInvariantError("train and validation sample IDs overlap")
    if id_sets["train"] & id_sets["test"]:
        raise SplitInvariantError("train and test sample IDs overlap")
    if id_sets["validation"] & id_sets["test"]:
        raise SplitInvariantError("validation and test sample IDs overlap")

    output_samples = [sample for split in SPLIT_NAMES for sample in result.samples_for(split)]
    output_counts = Counter(sample.id for sample in output_samples)
    if len(output_samples) != len(originals) or set(output_counts) != set(original_by_id):
        raise SplitInvariantError("split outputs do not contain every input sample exactly once")
    if any(count != 1 for count in output_counts.values()):
        raise SplitInvariantError("a sample ID appears more than once in split outputs")

    for split in SPLIT_NAMES:
        for sample in result.samples_for(split):
            if sample.split != split:
                raise SplitInvariantError(
                    f"sample {sample.id!r} has split {sample.split!r}, expected {split!r}"
                )
            if sample.gold_graph != original_by_id[sample.id].gold_graph:
                raise SplitInvariantError(f"Gold GraphIR changed for sample {sample.id!r}")

    if semantic_group_leakage_count(result) != 0:
        raise SplitInvariantError("a semantic signature appears in multiple splits")
