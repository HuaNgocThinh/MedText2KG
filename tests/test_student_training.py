"""CPU-only unit tests for R2-06 masking, LoRA config, dtype, and manifests."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from medtext2kg.student.models import StudentMessage, StudentSFTRecord
from medtext2kg.training.config import load_student_sft_config
from medtext2kg.training.dataset import (
    StudentTokenizationError,
    analyze_token_lengths,
    select_training_records,
    tokenize_student_record,
    tokenize_training_records,
)
from medtext2kg.training.lora import (
    StudentTrainingEnvironmentError,
    resolve_training_dtype,
    select_training_dtype,
    validate_lora_target_modules,
)
from medtext2kg.training.sft import build_training_manifest


class PrefixTokenizer:
    def apply_chat_template(self, messages, *, add_generation_prompt, **_kwargs):
        if len(messages) == 2 and add_generation_prompt:
            return [1, 2, 3]
        if len(messages) == 3 and not add_generation_prompt:
            return [1, 2, 3, 7, 8]
        raise AssertionError("unexpected chat template call")


def sft_record(index=0):
    return StudentSFTRecord(
        sample_id=f"sample-{index}",
        prompt_version="student_sft_v1",
        messages=[
            StudentMessage(role="system", content="system"),
            StudentMessage(role="user", content="medical text"),
            StudentMessage(role="assistant", content="{}"),
        ],
    )


def test_label_masking_trains_only_on_assistant_suffix():
    example = tokenize_student_record(sft_record(), PrefixTokenizer())

    assert example.input_ids == [1, 2, 3, 7, 8]
    assert example.labels == [-100, -100, -100, 7, 8]
    assert example.prompt_token_count == 3
    assert example.assistant_token_count == 2


def test_tokenization_never_silently_truncates_targets():
    with pytest.raises(StudentTokenizationError, match="never silently truncated"):
        tokenize_training_records([sft_record()], PrefixTokenizer(), max_seq_length=4)


def test_token_length_analysis_and_deterministic_first_n_selection():
    records = [sft_record(index) for index in range(20)]

    selected = select_training_records(records, 10)
    analysis = analyze_token_lengths(records, PrefixTokenizer(), model_name="fake-qwen")

    assert [record.sample_id for record in selected] == [f"sample-{index}" for index in range(10)]
    assert analysis.sample_count == 20
    assert analysis.full_sequence.maximum == 5
    assert analysis.assistant_target.mean == 2
    assert analysis.full_sequence.exceeding[1024] == 0


class FakeModel:
    def named_modules(self):
        return iter(
            [
                ("model.layers.0.self_attn.q_proj", object()),
                ("model.layers.0.self_attn.k_proj", object()),
                ("model.layers.0.mlp.gate_proj", object()),
            ]
        )


class FakeCuda:
    def __init__(self, *, available, native_bf16):
        self.available = available
        self.native_bf16 = native_bf16

    def is_available(self):
        return self.available

    def is_bf16_supported(self, including_emulation=True):
        return True if including_emulation else self.native_bf16


def test_configured_lora_modules_must_exist():
    matches = validate_lora_target_modules(FakeModel(), ["q_proj", "k_proj", "gate_proj"])
    assert matches == {"q_proj": 1, "k_proj": 1, "gate_proj": 1}

    with pytest.raises(StudentTrainingEnvironmentError, match="do not exist"):
        validate_lora_target_modules(FakeModel(), ["q_proj", "missing_proj"])


@pytest.mark.parametrize(
    ("cuda_available", "native_bf16", "expected"),
    [
        (True, True, ("cuda", "bfloat16", True, False)),
        (True, False, ("cuda", "float16", False, True)),
        (False, False, ("cpu", "float32", False, False)),
    ],
)
def test_dtype_selection(cuda_available, native_bf16, expected):
    cuda = FakeCuda(available=cuda_available, native_bf16=native_bf16)

    selected = select_training_dtype(SimpleNamespace(cuda=cuda))

    assert (
        selected.device,
        selected.dtype_name,
        selected.use_bf16,
        selected.use_fp16,
    ) == expected


def test_explicit_bf16_policy_fails_on_t4_emulation():
    cuda = FakeCuda(available=True, native_bf16=False)

    with pytest.raises(StudentTrainingEnvironmentError, match="lacks native BF16 support"):
        resolve_training_dtype(SimpleNamespace(cuda=cuda), "bf16")


def test_explicit_fp16_policy_is_accepted_on_cuda():
    cuda = FakeCuda(available=True, native_bf16=False)

    selected = resolve_training_dtype(SimpleNamespace(cuda=cuda), "fp16")

    assert selected.dtype_name == "float16"
    assert selected.use_fp16
    assert not selected.use_bf16


def test_training_modules_import_without_bitsandbytes():
    import medtext2kg.training.lora as lora_module
    import medtext2kg.training.sft as sft_module

    assert lora_module.load_lora_model
    assert sft_module.train_student_sft


def test_training_config_and_experiment_manifest_generation(tmp_path):
    config_path = tmp_path / "config.yaml"
    repository_config = "configs/experiments/student_sft_qwen3_1_7b_v1.yaml"
    config_path.write_text(open(repository_config, encoding="utf-8").read(), encoding="utf-8")
    dataset_path = tmp_path / "train.jsonl"
    dataset_path.write_text("fixture\n", encoding="utf-8")
    config = load_student_sft_config(config_path)
    dtype = select_training_dtype(
        SimpleNamespace(cuda=FakeCuda(available=False, native_bf16=False))
    )

    manifest = build_training_manifest(
        config=config,
        config_path=config_path,
        dataset_path=dataset_path,
        sample_ids=["sample-0", "sample-1"],
        dtype=dtype,
        lora_module_matches={"q_proj": 12},
        adapter_path=tmp_path / "adapter",
        created_at=datetime(2026, 10, 2, tzinfo=timezone.utc),
    )

    assert config.model.name_or_path == "Qwen/Qwen3-1.7B"
    assert config.seed == 42
    assert config.training.max_seq_length == 1152
    assert manifest.sample_ids == ["sample-0", "sample-1"]
    assert manifest.prompt_version == "student_sft_v1"
    assert manifest.lora_module_matches == {"q_proj": 12}
