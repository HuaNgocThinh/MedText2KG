"""CLI behavior for bounded, train-only distillation generation."""

import json

from medtext2kg.datasets.loader import load_dataset_jsonl, write_dataset_jsonl
from medtext2kg.distillation.generator import DEFAULT_CONSECUTIVE_429_THRESHOLD
from medtext2kg.llm.teacher import TeacherLLM
from scripts.generate_distillation_dataset import DEFAULT_INPUT, main, parse_args
from tests.dataset_sample_factory import make_dataset_sample
from tests.distillation_fakes import RecordingRetriever, SequencedProvider, completion


def train_samples(count: int):
    samples = []
    for index in range(count):
        sample = make_dataset_sample(
            f"sample-{index}",
            text=f"The patient explicitly has condition {index}.",
        )
        samples.append(sample.model_copy(update={"split": "train"}))
    return samples


def test_default_input_is_only_the_training_split():
    args = parse_args([])

    assert args.input == DEFAULT_INPUT
    assert args.input.name == "train.jsonl"
    assert args.input.name not in {"validation.jsonl", "test.jsonl"}
    assert args.request_interval_seconds == 0.0
    assert args.consecutive_429_threshold == DEFAULT_CONSECUTIVE_429_THRESHOLD
    assert args.max_provider_attempts is None


def test_cli_accepts_provider_pacing_and_circuit_breaker_configuration():
    args = parse_args(
        [
            "--request-interval-seconds",
            "6",
            "--consecutive-429-threshold",
            "4",
            "--max-provider-attempts",
            "450",
        ]
    )

    assert args.request_interval_seconds == 6.0
    assert args.consecutive_429_threshold == 4
    assert args.max_provider_attempts == 450


def test_train_dataset_sample_can_be_loaded_without_mutation(tmp_path):
    path = tmp_path / "train.jsonl"
    expected = train_samples(1)[0]
    write_dataset_jsonl([expected], path)
    before = path.read_bytes()

    loaded = list(load_dataset_jsonl(path))

    assert loaded == [expected]
    assert path.read_bytes() == before


def test_cli_limit_uses_fake_teacher_and_writes_records_and_statistics(
    tmp_path,
    monkeypatch,
    capsys,
):
    input_path = tmp_path / "train.jsonl"
    output_path = tmp_path / "distillation" / "teacher_records.jsonl"
    write_dataset_jsonl(train_samples(3), input_path)
    input_before = input_path.read_bytes()
    provider = SequencedProvider([completion(), completion()])
    teacher = TeacherLLM(provider)
    retriever = RecordingRetriever()
    monkeypatch.setattr(
        "scripts.generate_distillation_dataset.OntologyRetriever.load",
        lambda _: retriever,
    )
    monkeypatch.setattr(
        "scripts.generate_distillation_dataset.create_teacher",
        lambda: teacher,
    )

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--retrieval-index",
            str(tmp_path / "unused-index"),
            "--limit",
            "2",
            "--provider-retries",
            "0",
        ]
    )

    assert exit_code == 0
    assert input_path.read_bytes() == input_before
    lines = output_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert {json.loads(line)["sample_id"] for line in lines} == {
        "sample-0",
        "sample-1",
    }
    statistics = json.loads(
        (output_path.parent / "generation_statistics.json").read_text(encoding="utf-8")
    )
    assert statistics["total_input_samples"] == 2
    assert statistics["valid_count"] == 2
    assert json.loads(capsys.readouterr().out)["processed_samples"] == 2
    assert retriever.received_texts == [sample.text for sample in train_samples(2)]
    assert provider.closed is True


def test_cli_rejects_validation_and_test_inputs_before_teacher_creation(
    tmp_path,
    monkeypatch,
    capsys,
):
    def fail_if_called():
        raise AssertionError("Teacher must not be created for held-out splits")

    monkeypatch.setattr(
        "scripts.generate_distillation_dataset.create_teacher",
        fail_if_called,
    )
    for name in ("validation.jsonl", "test.jsonl"):
        input_path = tmp_path / name
        write_dataset_jsonl(train_samples(1), input_path)
        result = main(
            [
                "--input",
                str(input_path),
                "--output",
                str(tmp_path / f"{name}.records"),
            ]
        )
        assert result == 1

    assert "only the training split" in capsys.readouterr().err


def test_cli_requires_resume_for_retry_failed(capsys):
    result = main(["--retry-failed"])

    assert result == 1
    assert "requires --resume" in capsys.readouterr().err
