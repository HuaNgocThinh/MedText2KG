"""End-to-end tests for the R2-02 split CLI."""

import json

from medtext2kg.datasets.loader import load_dataset_jsonl, write_dataset_jsonl
from medtext2kg.datasets.splitter import SPLIT_NAMES
from medtext2kg.datasets.statistics import SplitStatistics
from scripts.split_dataset import main
from tests.dataset_sample_factory import make_balanced_group_samples


def test_cli_writes_all_splits_statistics_and_preserves_canonical_input(tmp_path, capsys):
    canonical_path = tmp_path / "canonical.jsonl"
    output_dir = tmp_path / "splits"
    input_samples = make_balanced_group_samples()
    write_dataset_jsonl(input_samples, canonical_path)
    canonical_before = canonical_path.read_bytes()
    graph_before = {
        sample.id: sample.gold_graph.model_dump(mode="json") for sample in input_samples
    }

    exit_code = main(
        [
            "--input",
            str(canonical_path),
            "--output-dir",
            str(output_dir),
            "--train-ratio",
            "0.8",
            "--validation-ratio",
            "0.1",
            "--test-ratio",
            "0.1",
            "--seed",
            "42",
        ]
    )

    assert exit_code == 0
    assert canonical_path.read_bytes() == canonical_before
    output_samples = []
    for split in SPLIT_NAMES:
        split_samples = list(load_dataset_jsonl(output_dir / f"{split}.jsonl"))
        assert all(sample.split == split for sample in split_samples)
        output_samples.extend(split_samples)
    assert {sample.id for sample in output_samples} == {sample.id for sample in input_samples}
    assert len(output_samples) == len(input_samples)
    assert all(
        sample.gold_graph.model_dump(mode="json") == graph_before[sample.id]
        for sample in output_samples
    )

    statistics_payload = json.loads(
        (output_dir / "split_statistics.json").read_text(encoding="utf-8")
    )
    statistics = SplitStatistics.model_validate(statistics_payload)
    assert statistics.total_samples == 40
    assert statistics.samples_per_split == {
        "train": 32,
        "validation": 4,
        "test": 4,
    }
    assert statistics.semantic_group_leakage_count == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["output_files"]["statistics"].endswith("split_statistics.json")


def test_cli_rejects_ratios_that_do_not_sum_to_one(tmp_path, capsys):
    canonical_path = tmp_path / "canonical.jsonl"
    write_dataset_jsonl(make_balanced_group_samples(), canonical_path)

    exit_code = main(
        [
            "--input",
            str(canonical_path),
            "--output-dir",
            str(tmp_path / "splits"),
            "--train-ratio",
            "0.7",
            "--validation-ratio",
            "0.1",
            "--test-ratio",
            "0.1",
        ]
    )

    assert exit_code == 1
    assert "must sum to 1" in capsys.readouterr().err
