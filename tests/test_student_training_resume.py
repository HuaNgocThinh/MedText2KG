"""Network-free tests for crash-safe, fail-closed R2-06 SFT resume."""

import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from medtext2kg.student.models import StudentMessage, StudentSFTRecord
from medtext2kg.training.checkpoints import (
    RUN_MANIFEST_FILENAME,
    TrainingCheckpoint,
    TrainingCheckpointError,
    discover_training_checkpoints,
    prepare_training_resume,
    validate_training_run_compatibility,
    write_training_run_manifest,
)
from medtext2kg.training.config import StudentSFTExperimentConfig, load_student_sft_config
from medtext2kg.training.dataset import TokenizedStudentExample
from medtext2kg.training.lora import DTypeSelection
from medtext2kg.training.sft import (
    _run_trainer,
    build_training_manifest,
    build_training_run_manifest,
)
from scripts.train_student_sft import parse_args

CONFIG_PATH = Path("configs/experiments/student_sft_qwen3_1_7b_v1.yaml")
FIXED_TIME = datetime(2026, 10, 6, tzinfo=timezone.utc)


def write_checkpoint(
    output_dir: Path,
    step: int,
    *,
    complete: bool = True,
    fp16: bool = False,
) -> Path:
    checkpoint = output_dir / "checkpoints" / f"checkpoint-{step}"
    checkpoint.mkdir(parents=True)
    _write_safetensors(checkpoint / "adapter_model.safetensors")
    (checkpoint / "adapter_config.json").write_text('{"peft_type":"LORA"}', encoding="utf-8")
    (checkpoint / "trainer_state.json").write_text(
        json.dumps({"global_step": step}), encoding="utf-8"
    )
    torch_states = ["training_args.bin", "scheduler.pt", "rng_state.pth"]
    if complete:
        torch_states.append("optimizer.pt")
    if fp16:
        torch_states.append("scaler.pt")
    for filename in torch_states:
        _write_torch_archive(checkpoint / filename)
    return checkpoint


def _write_torch_archive(path: Path) -> None:
    with zipfile.ZipFile(path, mode="w") as archive:
        archive.writestr("archive/data.pkl", b"fixture")


def _write_safetensors(path: Path) -> None:
    header = json.dumps(
        {"fixture": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
        separators=(",", ":"),
    ).encode()
    path.write_bytes(len(header).to_bytes(8, byteorder="little") + header + b"\x00\x00\x00\x00")


def run_manifest(
    tmp_path: Path,
    *,
    dtype: str = "float32",
    max_train_samples: int | None = 2,
):
    dataset_path = tmp_path / "train.jsonl"
    dataset_path.write_text("fixed dataset identity\n", encoding="utf-8")
    config = load_student_sft_config(CONFIG_PATH)
    return build_training_run_manifest(
        config=config,
        config_path=CONFIG_PATH,
        dataset_path=dataset_path,
        sample_ids=["sample-1", "sample-2"],
        max_train_samples=max_train_samples,
        dtype=DTypeSelection(
            device="cuda" if dtype != "float32" else "cpu",
            dtype_name=dtype,
            use_bf16=dtype == "bfloat16",
            use_fp16=dtype == "float16",
        ),
        output_dir=tmp_path,
        resolved_model_revision="model-revision",
        tokenizer_revision="tokenizer-revision",
        created_at=FIXED_TIME,
    )


def test_checkpoint_discovery_selects_largest_numeric_step(tmp_path):
    for step in (10, 20, 30):
        write_checkpoint(tmp_path, step)

    discovery = discover_training_checkpoints(tmp_path, require_scaler=False)

    assert discovery.latest_complete is not None
    assert discovery.latest_complete.step == 30


def test_checkpoint_discovery_uses_numeric_not_lexicographic_order(tmp_path):
    write_checkpoint(tmp_path, 9)
    write_checkpoint(tmp_path, 10)

    discovery = discover_training_checkpoints(tmp_path, require_scaler=False)

    assert discovery.latest_complete is not None
    assert discovery.latest_complete.path.name == "checkpoint-10"


def test_partial_latest_checkpoint_is_ignored(tmp_path):
    write_checkpoint(tmp_path, 10)
    write_checkpoint(tmp_path, 20)
    write_checkpoint(tmp_path, 30, complete=False)

    discovery = discover_training_checkpoints(tmp_path, require_scaler=False)

    assert discovery.latest_complete is not None
    assert discovery.latest_complete.step == 20
    assert [checkpoint.step for checkpoint in discovery.incomplete] == [30]
    assert "missing or empty optimizer.pt" in discovery.incomplete[0].problems


def test_fp16_checkpoint_requires_saved_grad_scaler_state(tmp_path):
    write_checkpoint(tmp_path, 10)

    discovery = discover_training_checkpoints(tmp_path, require_scaler=True)

    assert discovery.latest_complete is None
    assert "missing or empty scaler.pt for FP16 training" in discovery.incomplete[0].problems


def test_nonempty_truncated_torch_state_is_not_complete(tmp_path):
    checkpoint = write_checkpoint(tmp_path, 10)
    (checkpoint / "optimizer.pt").write_bytes(b"partial archive from interrupted save")

    discovery = discover_training_checkpoints(tmp_path, require_scaler=False)

    assert discovery.latest_complete is None
    assert any(
        "incomplete torch archive" in problem for problem in discovery.incomplete[0].problems
    )


def test_all_incomplete_checkpoints_fail_closed(tmp_path):
    write_training_run_manifest(tmp_path / RUN_MANIFEST_FILENAME, run_manifest(tmp_path))
    write_checkpoint(tmp_path, 10, complete=False)
    write_checkpoint(tmp_path, 20, complete=False)

    with pytest.raises(TrainingCheckpointError, match="All discovered.*incomplete"):
        prepare_training_resume(tmp_path, resume=True)


def test_resume_without_prior_run_starts_fresh_and_reports_it(tmp_path):
    messages: list[str] = []

    state = prepare_training_resume(tmp_path / "new-output", resume=True, progress=messages.append)

    assert state is None
    assert messages == ["Resume requested: no existing checkpoint found; starting fresh."]


def test_resume_selects_latest_complete_checkpoint_and_logs_partial(tmp_path):
    write_training_run_manifest(tmp_path / RUN_MANIFEST_FILENAME, run_manifest(tmp_path))
    write_checkpoint(tmp_path, 10)
    selected_path = write_checkpoint(tmp_path, 20)
    write_checkpoint(tmp_path, 30, complete=False)
    messages: list[str] = []

    state = prepare_training_resume(tmp_path, resume=True, progress=messages.append)

    assert state is not None
    assert state.checkpoint.path == selected_path
    assert messages == [
        "Resume requested",
        "Found checkpoints: 3",
        "Ignoring incomplete checkpoint: checkpoint-30",
        "Latest valid checkpoint: checkpoint-20",
    ]


def test_nonempty_resume_without_manifest_fails_closed(tmp_path):
    write_checkpoint(tmp_path, 10)

    with pytest.raises(TrainingCheckpointError, match="missing training_run_manifest.json"):
        prepare_training_resume(tmp_path, resume=True)


def test_fresh_run_refuses_to_overwrite_prior_training_state(tmp_path):
    (tmp_path / "adapter").mkdir()

    with pytest.raises(TrainingCheckpointError, match="Use --resume"):
        prepare_training_resume(tmp_path, resume=False)


class FakeTrainer:
    def __init__(self):
        self.calls = []

    def train(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return SimpleNamespace(metrics={"train_loss": 0.1})


def test_native_trainer_receives_resolved_resume_checkpoint(tmp_path):
    checkpoint_path = write_checkpoint(tmp_path, 20)
    checkpoint = TrainingCheckpoint(path=checkpoint_path, step=20, complete=True)
    trainer = FakeTrainer()

    _run_trainer(trainer, checkpoint)

    assert trainer.calls == [((), {"resume_from_checkpoint": str(checkpoint_path)})]


def test_fresh_trainer_call_passes_no_resume_checkpoint():
    trainer = FakeTrainer()

    _run_trainer(trainer, None)

    assert trainer.calls == [((), {})]


@pytest.mark.parametrize("resume", [False, True])
def test_training_pipeline_uses_native_trainer_resume_argument(tmp_path, monkeypatch, resume):
    import medtext2kg.training.sft as sft_module

    dataset_path = tmp_path / "train.jsonl"
    dataset_path.write_text("fixed dataset identity\n", encoding="utf-8")
    config = load_student_sft_config(CONFIG_PATH)
    config = config.model_copy(
        update={
            "dataset": config.dataset.model_copy(
                update={
                    "path": str(dataset_path),
                    "manifest_path": str(tmp_path / "dataset_manifest.json"),
                }
            )
        }
    )
    records = [
        StudentSFTRecord(
            sample_id=f"sample-{index}",
            prompt_version="student_sft_v1",
            messages=[
                StudentMessage(role="system", content="system"),
                StudentMessage(role="user", content="medical text"),
                StudentMessage(role="assistant", content="{}"),
            ],
        )
        for index in (1, 2)
    ]
    output_dir = tmp_path / "output"
    if resume:
        manifest = build_training_run_manifest(
            config=config,
            config_path=CONFIG_PATH,
            dataset_path=dataset_path,
            sample_ids=[record.sample_id for record in records],
            max_train_samples=2,
            dtype=DTypeSelection("cpu", "float32", False, False),
            output_dir=output_dir,
            resolved_model_revision="model-revision",
            tokenizer_revision="tokenizer-revision",
            created_at=FIXED_TIME,
        )
        write_training_run_manifest(output_dir / RUN_MANIFEST_FILENAME, manifest)
        checkpoint_path = write_checkpoint(output_dir, 20)
    else:
        checkpoint_path = None

    class FakeModel:
        config = SimpleNamespace(use_cache=True)

        def get_base_model(self):
            return SimpleNamespace(config=SimpleNamespace(_commit_hash="model-revision"))

        def save_pretrained(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)

    class FakeTokenizer:
        pad_token_id = 0
        init_kwargs = {"_commit_hash": "tokenizer-revision"}

        def save_pretrained(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)

    class FakeTrainingArguments:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    trainers = []

    class PipelineTrainer(FakeTrainer):
        def __init__(self, **kwargs):
            super().__init__()
            self.kwargs = kwargs
            trainers.append(self)

    example = TokenizedStudentExample(
        sample_id="sample-1",
        input_ids=[1, 2],
        attention_mask=[1, 1],
        labels=[-100, 2],
        prompt_token_count=1,
        assistant_token_count=1,
    )
    monkeypatch.setattr(
        sft_module,
        "verify_prepared_dataset",
        lambda *_args: (
            records,
            SimpleNamespace(dataset_count=1588, prompt_version="student_sft_v1"),
        ),
    )
    monkeypatch.setattr(
        sft_module,
        "load_lora_model",
        lambda _config: (
            FakeModel(),
            FakeTokenizer(),
            DTypeSelection("cpu", "float32", False, False),
            {"q_proj": 1},
        ),
    )
    monkeypatch.setattr(
        sft_module,
        "tokenize_training_records",
        lambda *_args, **_kwargs: [example],
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(Trainer=PipelineTrainer, TrainingArguments=FakeTrainingArguments),
    )

    _metrics, manifest = sft_module.train_student_sft(
        config=config,
        config_path=CONFIG_PATH,
        output_dir=output_dir,
        max_train_samples=2,
        resume=resume,
        progress=None,
    )

    expected_call = ((), {"resume_from_checkpoint": str(checkpoint_path)}) if resume else ((), {})
    assert trainers[0].calls == [expected_call]
    assert trainers[0].kwargs["args"].kwargs["save_strategy"] == "steps"
    assert trainers[0].kwargs["args"].kwargs["save_steps"] == 10
    assert trainers[0].kwargs["args"].kwargs["save_total_limit"] == 3
    assert manifest.resumed is resume


def test_same_training_run_metadata_is_compatible(tmp_path):
    manifest = run_manifest(tmp_path)

    validate_training_run_compatibility(manifest, manifest.model_copy())


@pytest.mark.parametrize(
    ("updates", "expected_field"),
    [
        ({"dataset_sha256": "b" * 64}, "dataset_sha256"),
        ({"model_name": "different-model"}, "model_name"),
        ({"requested_model_revision": "different-revision"}, "requested_model_revision"),
        ({"resolved_model_revision": "different-resolved-revision"}, "resolved_model_revision"),
        ({"prompt_version": "different-prompt"}, "prompt_version"),
        ({"seed": 7}, "seed"),
        ({"max_seq_length": 1024}, "max_seq_length"),
        ({"lora_r": 8}, "lora_r"),
        ({"lora_target_modules": ["q_proj"]}, "lora_target_modules"),
        ({"quantization_enabled": False}, "quantization_enabled"),
        ({"double_quant": False}, "double_quant"),
        ({"compute_dtype_policy": "fp16"}, "compute_dtype_policy"),
        ({"max_train_samples": 3}, "max_train_samples"),
        ({"sample_count": 3}, "sample_count"),
        ({"learning_rate": 1e-4}, "learning_rate"),
    ],
)
def test_incompatible_training_run_metadata_is_rejected(tmp_path, updates, expected_field):
    existing = run_manifest(tmp_path)
    requested = existing.model_copy(update=updates)

    with pytest.raises(TrainingCheckpointError, match=expected_field):
        validate_training_run_compatibility(existing, requested)


def test_malformed_training_run_manifest_is_rejected(tmp_path):
    (tmp_path / RUN_MANIFEST_FILENAME).write_text("not-json", encoding="utf-8")
    write_checkpoint(tmp_path, 10)

    with pytest.raises(TrainingCheckpointError, match="Unable to load training run manifest"):
        prepare_training_resume(tmp_path, resume=True)


def test_atomic_run_manifest_failure_preserves_previous_valid_metadata(tmp_path, monkeypatch):
    import medtext2kg.student.io as io_module

    path = tmp_path / RUN_MANIFEST_FILENAME
    previous = run_manifest(tmp_path)
    write_training_run_manifest(path, previous)
    previous_bytes = path.read_bytes()

    def fail_replace(_source, _destination):
        raise OSError("simulated interruption")

    monkeypatch.setattr(io_module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated interruption"):
        write_training_run_manifest(path, previous.model_copy(update={"seed": 7}))

    assert path.read_bytes() == previous_bytes


def test_final_manifest_records_resume_provenance(tmp_path):
    dataset_path = tmp_path / "train.jsonl"
    dataset_path.write_text("fixture\n", encoding="utf-8")
    checkpoint_path = write_checkpoint(tmp_path, 20)
    checkpoint = TrainingCheckpoint(path=checkpoint_path, step=20, complete=True)
    config = load_student_sft_config(CONFIG_PATH)

    manifest = build_training_manifest(
        config=config,
        config_path=CONFIG_PATH,
        dataset_path=dataset_path,
        sample_ids=["sample-1", "sample-2"],
        dtype=DTypeSelection("cpu", "float32", False, False),
        lora_module_matches={"q_proj": 12},
        adapter_path=tmp_path / "adapter",
        resumed_from=checkpoint,
        created_at=FIXED_TIME,
    )

    assert manifest.resumed is True
    assert manifest.resumed_from_checkpoint == str(checkpoint_path.resolve())
    assert manifest.resumed_from_global_step == 20
    assert manifest.checkpoint_save_steps == 10
    assert manifest.checkpoint_save_total_limit == 3


def test_cli_parses_resume_flag():
    args = parse_args(["--resume", "--output-dir", "training-output"])

    assert args.resume is True
    assert args.output_dir == Path("training-output")


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"save_steps": 0}, "greater than 0"),
        ({"save_total_limit": 1}, "greater than or equal to 2"),
    ],
)
def test_checkpoint_policy_config_validation(updates, message):
    config = load_student_sft_config(CONFIG_PATH)
    payload = config.model_dump(mode="python")
    payload["training"].update(updates)

    with pytest.raises(ValidationError, match=message):
        StudentSFTExperimentConfig.model_validate(payload)
