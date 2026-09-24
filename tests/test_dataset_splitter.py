"""Leakage-safe deterministic split and statistics tests."""

import json

from medtext2kg.datasets.deduplication import semantic_signature
from medtext2kg.datasets.splitter import (
    SPLIT_NAMES,
    SplitRatios,
    semantic_group_leakage_count,
    split_dataset_samples,
)
from medtext2kg.datasets.statistics import (
    SplitStatistics,
    build_split_statistics,
    write_split_statistics,
)
from tests.dataset_sample_factory import make_balanced_group_samples, make_dataset_sample


def _assignment_by_id(result):
    return {sample.id: split for split in SPLIT_NAMES for sample in result.samples_for(split)}


def test_semantic_groups_stay_together_and_no_ids_overlap():
    samples = make_balanced_group_samples()
    result = split_dataset_samples(samples, seed=42)

    signature_splits = {}
    id_sets = {}
    for split in SPLIT_NAMES:
        id_sets[split] = {sample.id for sample in result.samples_for(split)}
        for sample in result.samples_for(split):
            signature_splits.setdefault(semantic_signature(sample), set()).add(split)
            assert sample.split == split

    assert all(len(splits) == 1 for splits in signature_splits.values())
    assert semantic_group_leakage_count(result) == 0
    assert id_sets["train"].isdisjoint(id_sets["validation"])
    assert id_sets["train"].isdisjoint(id_sets["test"])
    assert id_sets["validation"].isdisjoint(id_sets["test"])


def test_every_sample_appears_exactly_once_and_none_are_removed():
    samples = make_balanced_group_samples()
    result = split_dataset_samples(samples)
    output_ids = [sample.id for split in SPLIT_NAMES for sample in result.samples_for(split)]

    assert len(output_ids) == len(samples)
    assert len(set(output_ids)) == len(samples)
    assert set(output_ids) == {sample.id for sample in samples}


def test_same_seed_is_reproducible_and_different_seed_is_supported():
    samples = make_balanced_group_samples()

    first = split_dataset_samples(samples, seed=42)
    second = split_dataset_samples(samples, seed=42)
    other_seed = split_dataset_samples(samples, seed=7)

    assert _assignment_by_id(first) == _assignment_by_id(second)
    assert _assignment_by_id(first) != _assignment_by_id(other_seed)
    assert semantic_group_leakage_count(other_seed) == 0


def test_split_ratios_are_reasonably_close_to_targets():
    samples = make_balanced_group_samples()
    result = split_dataset_samples(samples, ratios=SplitRatios(0.8, 0.1, 0.1))
    actual = {split: len(result.samples_for(split)) / len(samples) for split in SPLIT_NAMES}

    assert actual == {"train": 0.8, "validation": 0.1, "test": 0.1}


def test_input_samples_and_gold_graphs_are_not_mutated():
    samples = make_balanced_group_samples()
    before = [sample.model_dump(mode="json") for sample in samples]
    graph_before = {sample.id: sample.gold_graph.model_dump(mode="json") for sample in samples}

    result = split_dataset_samples(samples)

    assert [sample.model_dump(mode="json") for sample in samples] == before
    assert all(sample.split is None for sample in samples)
    for split in SPLIT_NAMES:
        for sample in result.samples_for(split):
            assert sample.gold_graph.model_dump(mode="json") == graph_before[sample.id]


def test_group_and_diagnosis_statistics_are_correct(tmp_path):
    samples = [
        make_dataset_sample("flu-1", diagnosis="Flu"),
        make_dataset_sample("flu-2", diagnosis="flu"),
        make_dataset_sample("flu-3", diagnosis="Flu"),
        make_dataset_sample("cold-1", diagnosis="Cold", symptoms=("Headache", "Cough", "Fatigue")),
        make_dataset_sample("cold-2", diagnosis="Cold", symptoms=("Fatigue", "Headache", "Cough")),
        make_dataset_sample(
            "healthy-1", diagnosis="Healthy", symptoms=("Nausea", "Cough", "Fatigue")
        ),
    ]
    ratios = SplitRatios()
    result = split_dataset_samples(samples, ratios=ratios, seed=42)
    statistics = build_split_statistics(samples, result, ratios=ratios, seed=42)

    assert statistics.total_samples == 6
    assert statistics.unique_semantic_groups == 3
    assert statistics.duplicate_semantic_group_count == 2
    assert statistics.largest_semantic_group_size == 3
    assert statistics.diagnosis_distribution_overall == {
        "Cold": 2,
        "Flu": 3,
        "Healthy": 1,
    }
    assert sum(statistics.samples_per_split.values()) == 6
    assert sum(statistics.groups_per_split.values()) == 3
    assert statistics.semantic_group_leakage_count == 0
    assert all(
        set(distribution) == {"Cold", "Flu", "Healthy"}
        for distribution in statistics.diagnosis_distribution_per_split.values()
    )

    path = tmp_path / "split_statistics.json"
    write_split_statistics(statistics, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert SplitStatistics.model_validate(payload) == statistics
