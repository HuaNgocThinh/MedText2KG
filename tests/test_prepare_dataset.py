"""Tests for canonical JSONL output and the dataset preparation CLI."""

import json
from pathlib import Path

from medtext2kg.datasets.loader import load_dataset_jsonl
from scripts.prepare_dataset import main

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "disease_diagnosis_tiny.csv"


def test_cli_writes_valid_jsonl_with_null_teacher_fields_and_statistics(tmp_path, capsys):
    output_path = tmp_path / "nested" / "canonical.jsonl"
    source_before = FIXTURE_PATH.read_bytes()

    result = main(
        [
            "--adapter",
            "disease_diagnosis",
            "--input",
            str(FIXTURE_PATH),
            "--output",
            str(output_path),
        ]
    )

    assert result == 0
    records = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert all(record["teacher_output"] is None for record in records)
    assert all(record["ontology_context"] is None for record in records)
    assert all(record["validation"] is None for record in records)
    assert len(list(load_dataset_jsonl(output_path))) == 2
    assert FIXTURE_PATH.read_bytes() == source_before

    statistics = json.loads(capsys.readouterr().out)
    assert statistics == {
        "disease_rows": 1,
        "healthy_rows": 1,
        "invalid_rows": 0,
        "output_path": str(output_path),
        "total_rows": 2,
        "valid_rows": 2,
    }


def test_cli_limit_processes_only_requested_source_rows(tmp_path, capsys):
    output_path = tmp_path / "limited.jsonl"

    result = main(
        [
            "--adapter",
            "disease_diagnosis",
            "--input",
            str(FIXTURE_PATH),
            "--output",
            str(output_path),
            "--limit",
            "1",
        ]
    )

    assert result == 0
    samples = list(load_dataset_jsonl(output_path))
    assert [sample.id for sample in samples] == ["disease_diagnosis:P001"]
    statistics = json.loads(capsys.readouterr().out)
    assert statistics["total_rows"] == 1
    assert statistics["valid_rows"] == 1
    assert statistics["healthy_rows"] == 0
    assert statistics["disease_rows"] == 1


def test_cli_skips_and_reports_invalid_rows(tmp_path, capsys):
    source_path = tmp_path / "mixed.csv"
    contents = FIXTURE_PATH.read_text(encoding="utf-8").splitlines()
    invalid = contents[1].replace(",Fever,", ",,")
    source_path.write_text("\n".join([contents[0], invalid, contents[2]]) + "\n", encoding="utf-8")
    output_path = tmp_path / "canonical.jsonl"

    result = main(
        [
            "--adapter",
            "disease_diagnosis",
            "--input",
            str(source_path),
            "--output",
            str(output_path),
        ]
    )

    captured = capsys.readouterr()
    statistics = json.loads(captured.out)
    assert result == 0
    assert statistics["total_rows"] == 2
    assert statistics["valid_rows"] == 1
    assert statistics["invalid_rows"] == 1
    assert "Symptom_1" in captured.err
    assert len(list(load_dataset_jsonl(output_path))) == 1


def test_cli_refuses_to_overwrite_input_file(capsys):
    source_before = FIXTURE_PATH.read_bytes()

    result = main(
        [
            "--adapter",
            "disease_diagnosis",
            "--input",
            str(FIXTURE_PATH),
            "--output",
            str(FIXTURE_PATH),
        ]
    )

    assert result == 2
    assert "raw dataset is immutable" in capsys.readouterr().err
    assert FIXTURE_PATH.read_bytes() == source_before
