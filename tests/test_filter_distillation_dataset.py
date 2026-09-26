"""CLI tests for deterministic filtering and explicit repair opt-in."""

import json

from medtext2kg.distillation.filtering_models import AcceptedRecord, RejectedRecord
from medtext2kg.distillation.models import DistillationStatus
from medtext2kg.distillation.storage import DistillationRecordStore
from medtext2kg.llm.models import CompletionResponse
from medtext2kg.llm.teacher import TeacherLLM
from scripts.filter_distillation_dataset import main, parse_args
from tests.distillation_fakes import SequencedProvider
from tests.filtering_fakes import distillation_record, repair_json


def output_args(tmp_path, input_path):
    return [
        "--input",
        str(input_path),
        "--accepted-output",
        str(tmp_path / "accepted.jsonl"),
        "--rejected-output",
        str(tmp_path / "rejected.jsonl"),
        "--statistics-output",
        str(tmp_path / "filtering_statistics.json"),
    ]


def test_cli_defaults_to_repair_disabled():
    args = parse_args([])

    assert args.enable_repair is False
    assert args.max_repair_attempts == 2


def test_cli_filters_valid_records_without_loading_teacher_credentials(
    tmp_path,
    monkeypatch,
    capsys,
):
    input_path = tmp_path / "teacher_records.jsonl"
    store = DistillationRecordStore(input_path)
    store.upsert(distillation_record(sample_id="sample-1"))
    store.upsert(distillation_record(sample_id="sample-2"))
    before = input_path.read_bytes()

    def fail_if_called():
        raise AssertionError("Teacher must not be created when repair is disabled")

    monkeypatch.setattr("scripts.filter_distillation_dataset.create_teacher", fail_if_called)

    result = main(output_args(tmp_path, input_path))

    assert result == 0
    assert input_path.read_bytes() == before
    accepted_lines = (tmp_path / "accepted.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(accepted_lines) == 2
    assert all(AcceptedRecord.model_validate_json(line) for line in accepted_lines)
    assert (tmp_path / "rejected.jsonl").read_text(encoding="utf-8") == ""
    statistics = json.loads((tmp_path / "filtering_statistics.json").read_text())
    assert statistics["accepted_count"] == 2
    assert statistics["repair_attempted_count"] == 0
    assert json.loads(capsys.readouterr().out)["total_records"] == 2


def test_cli_repair_disabled_rejects_parse_error_without_teacher_creation(
    tmp_path,
    monkeypatch,
):
    input_path = tmp_path / "teacher_records.jsonl"
    DistillationRecordStore(input_path).upsert(
        distillation_record(status=DistillationStatus.PARSE_ERROR)
    )

    def fail_if_called():
        raise AssertionError("Teacher must not be created without --enable-repair")

    monkeypatch.setattr("scripts.filter_distillation_dataset.create_teacher", fail_if_called)

    result = main(output_args(tmp_path, input_path))

    assert result == 0
    line = (tmp_path / "rejected.jsonl").read_text(encoding="utf-8").strip()
    assert RejectedRecord.model_validate_json(line).rejection_reason.value == (
        "parse_error_unrepaired"
    )


def test_cli_enable_repair_does_not_load_teacher_when_no_candidate_exists(
    tmp_path,
    monkeypatch,
):
    input_path = tmp_path / "teacher_records.jsonl"
    DistillationRecordStore(input_path).upsert(distillation_record())

    def fail_if_called():
        raise AssertionError("Teacher credentials are unnecessary without repair candidates")

    monkeypatch.setattr("scripts.filter_distillation_dataset.create_teacher", fail_if_called)

    result = main([*output_args(tmp_path, input_path), "--enable-repair"])

    assert result == 0
    assert (tmp_path / "accepted.jsonl").read_text(encoding="utf-8").strip()


def test_cli_enable_repair_uses_fake_teacher_only_for_eligible_records(
    tmp_path,
    monkeypatch,
):
    input_path = tmp_path / "teacher_records.jsonl"
    DistillationRecordStore(input_path).upsert(
        distillation_record(status=DistillationStatus.PARSE_ERROR)
    )
    provider = SequencedProvider(
        [CompletionResponse(content=repair_json(), model="fake-repair-model")]
    )
    teacher = TeacherLLM(provider)
    monkeypatch.setattr("scripts.filter_distillation_dataset.create_teacher", lambda: teacher)

    result = main([*output_args(tmp_path, input_path), "--enable-repair"])

    assert result == 0
    accepted_line = (tmp_path / "accepted.jsonl").read_text(encoding="utf-8").strip()
    accepted = AcceptedRecord.model_validate_json(accepted_line)
    assert accepted.repair_attempts[0].prompt_version == "teacher_repair_v1"
    assert len(provider.requests) == 1
    assert provider.closed is True


def test_cli_rejects_overlapping_input_and_output_paths(tmp_path, capsys):
    input_path = tmp_path / "teacher_records.jsonl"
    DistillationRecordStore(input_path).upsert(distillation_record())

    result = main(
        [
            "--input",
            str(input_path),
            "--accepted-output",
            str(input_path),
            "--rejected-output",
            str(tmp_path / "rejected.jsonl"),
            "--statistics-output",
            str(tmp_path / "statistics.json"),
        ]
    )

    assert result == 1
    assert "must all be distinct" in capsys.readouterr().err
