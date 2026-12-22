"""CPU-only proofs for the frozen R2-07 target-only training pathway."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from medtext2kg.student.io import file_sha256
from medtext2kg.student.models import StudentMessage, StudentSFTRecord
from medtext2kg.training.checkpoints import TrainingCheckpointError
from medtext2kg.training.kd_config import (
    StudentKDConfigError,
    StudentKDExperimentConfig,
    load_student_kd_config,
)
from medtext2kg.training.kd_training import (
    EXPECTED_KD_DATASET_SHA256,
    KD_MASKING_POLICY,
    StudentKDTrainingError,
    build_kd_training_run_manifest,
    expected_optimizer_steps,
    parameter_audit,
    preprocess_student_kd_records,
    validate_kd_training_run_compatibility,
)
from medtext2kg.training.lora import DTypeSelection, validate_lora_target_modules
from medtext2kg.training.sft import TargetOnlyDataCollator
from scripts.audit_student_kd_preprocessing import parse_args as parse_audit_args
from scripts.train_student_kd import parse_args as parse_training_args

CONFIG_PATH = Path("configs/experiments/student_kd_qwen3_1_7b_v1.yaml")
DATASET_PATH = Path("data/student/disease_diagnosis/student_kd_v1/train.jsonl")
MANIFEST_PATH = Path("data/student/disease_diagnosis/student_kd_v1/manifest.json")
FIXED_TIME = datetime(2026, 10, 7, tzinfo=timezone.utc)
TARGET = '{"document_id":null,"entities":[],"relations":[],"metadata":{}}'
LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class KDTokenizer:
    pad_token_id = 0
    name_or_path = "Qwen/Qwen3-1.7B"
    chat_template = "fixed fake Qwen template"
    init_kwargs = {"_commit_hash": "tokenizer-revision"}

    def __len__(self):
        return 1000

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        add_generation_prompt,
        enable_thinking,
    ):
        assert tokenize is True
        assert enable_thinking is False
        prompt = [11, 12, 21, 22, 31]
        if len(messages) == 2 and add_generation_prompt:
            assert "Medical text:" in messages[1]["content"]
            assert "Ontology schema context" in messages[1]["content"]
            return prompt
        if len(messages) == 3 and not add_generation_prompt:
            assert messages[2]["content"] == TARGET
            return prompt + [41, 42, 43, 44]
        raise AssertionError("unexpected chat-template call")


class OverlengthTokenizer(KDTokenizer):
    def apply_chat_template(self, messages, **kwargs):
        ids = super().apply_chat_template(messages, **kwargs)
        if len(messages) == 3:
            return ids + [45] * 1144
        return ids


class ZeroTargetTokenizer(KDTokenizer):
    def apply_chat_template(self, messages, **kwargs):
        if len(messages) == 3:
            return [11, 12, 21, 22, 31]
        return super().apply_chat_template(messages, **kwargs)


def kd_record(index: int = 0) -> StudentSFTRecord:
    return StudentSFTRecord(
        sample_id=f"sample-{index}",
        prompt_version="student_kd_v1",
        messages=[
            StudentMessage(role="system", content="Extract GraphIR only."),
            StudentMessage(
                role="user",
                content=(
                    "Medical text:\nThe patient reports cough.\n\n"
                    "Ontology schema context\nEntity types: Patient, Symptom"
                ),
            ),
            StudentMessage(role="assistant", content=TARGET),
        ],
    )


def preprocessing(records=None):
    return preprocess_student_kd_records(
        records or [kd_record()],
        KDTokenizer(),
        model_name="Qwen/Qwen3-1.7B",
    )


def test_target_only_masking_masks_system_user_context_and_assistant_header():
    result = preprocessing()
    example = result.examples[0]

    assert example.input_ids == [11, 12, 21, 22, 31, 41, 42, 43, 44]
    assert example.labels == [-100, -100, -100, -100, -100, 41, 42, 43, 44]
    assert example.labels[:5] == [-100] * 5
    assert example.labels[5:] == example.input_ids[5:]
    assert result.audit.masking_policy == KD_MASKING_POLICY
    assert result.audit.enable_thinking is False
    assert result.audit.assistant_structural_token_policy == "supervise_assistant_suffix"
    assert result.audit.zero_supervision_count == 0
    assert result.audit.truncation_count == 0


def test_masking_is_deterministic_and_audit_contains_no_content():
    first = preprocessing()
    second = preprocessing()

    assert first == second
    rendered = first.audit.model_dump_json()
    assert "The patient reports cough" not in rendered
    assert TARGET not in rendered
    assert first.audit.smoke_samples[0].first_supervised_index == 5
    assert first.audit.smoke_samples[0].supervised_token_count == 4


def test_target_requires_document_id_null_and_never_accepts_sample_id_leak():
    non_null = kd_record().model_copy(deep=True)
    non_null.messages[2].content = TARGET.replace("null", '"other-document"')
    with pytest.raises(StudentKDTrainingError, match="document_id must be null"):
        preprocess_student_kd_records([non_null], KDTokenizer(), model_name="Qwen/Qwen3-1.7B")

    leaked = kd_record().model_copy(deep=True)
    leaked.messages[1].content += " sample-0"
    with pytest.raises(StudentKDTrainingError, match="sample_id leaked"):
        preprocess_student_kd_records([leaked], KDTokenizer(), model_name="Qwen/Qwen3-1.7B")


def test_padding_labels_are_always_ignored():
    torch = pytest.importorskip("torch")
    collator = TargetOnlyDataCollator(KDTokenizer())
    examples = preprocessing([kd_record(0), kd_record(1)]).examples
    features = [
        {
            "input_ids": examples[0].input_ids,
            "attention_mask": examples[0].attention_mask,
            "labels": examples[0].labels,
        },
        {
            "input_ids": examples[1].input_ids[:-2],
            "attention_mask": examples[1].attention_mask[:-2],
            "labels": examples[1].labels[:-2],
        },
    ]

    batch = collator(features)

    assert batch["labels"][1, -2:].tolist() == [-100, -100]
    assert batch["attention_mask"][1, -2:].tolist() == [0, 0]
    assert batch["input_ids"][1, -2:].tolist() == [0, 0]
    assert batch["labels"].dtype == torch.long


def test_overlength_and_zero_supervision_fail_closed_without_truncation():
    with pytest.raises(StudentKDTrainingError, match="No prompt or assistant target was truncated"):
        preprocess_student_kd_records(
            [kd_record()], OverlengthTokenizer(), model_name="Qwen/Qwen3-1.7B"
        )
    with pytest.raises(StudentKDTrainingError, match="no assistant target tokens"):
        preprocess_student_kd_records(
            [kd_record()], ZeroTargetTokenizer(), model_name="Qwen/Qwen3-1.7B"
        )


def test_config_freezes_train_dataset_and_complete_scientific_contract(tmp_path):
    config = load_student_kd_config(CONFIG_PATH)

    assert config.model.name_or_path == "Qwen/Qwen3-1.7B"
    assert config.training.max_seq_length == 1152
    assert config.lora.target_modules == LORA_TARGETS
    assert config.quantization.model_dump() == {
        "enabled": True,
        "bits": 4,
        "quant_type": "nf4",
        "double_quant": True,
        "compute_dtype": "auto",
    }

    invalid = config.model_dump(mode="json")
    invalid["dataset"]["path"] = "data/student/disease_diagnosis/test.jsonl"
    with pytest.raises(ValueError, match="dataset.path"):
        StudentKDExperimentConfig.model_validate(invalid)
    invalid = config.model_dump(mode="json")
    invalid["training"]["max_seq_length"] = 2048
    with pytest.raises(ValueError, match="max_seq_length"):
        StudentKDExperimentConfig.model_validate(invalid)

    bad_config = tmp_path / "bad.yaml"
    bad_config.write_text("experiment_id: incomplete\n", encoding="utf-8")
    with pytest.raises(StudentKDConfigError):
        load_student_kd_config(bad_config)


def test_expected_smoke10_optimizer_steps_match_trainer_batching_semantics():
    assert (
        expected_optimizer_steps(
            sample_count=10,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            num_train_epochs=3,
        )
        == 3
    )
    assert (
        expected_optimizer_steps(
            sample_count=100,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            num_train_epochs=3,
        )
        == 21
    )


class FakeParameter:
    def __init__(self, count, requires_grad):
        self.count = count
        self.requires_grad = requires_grad

    def numel(self):
        return self.count


class FakeLoRAModel:
    def named_modules(self):
        return iter((f"model.layers.0.{target}", object()) for target in LORA_TARGETS)

    def parameters(self):
        return iter([FakeParameter(25, True), FakeParameter(75, False)])


def test_all_seven_lora_targets_and_parameter_counts_are_audited():
    assert validate_lora_target_modules(FakeLoRAModel(), LORA_TARGETS) == {
        target: 1 for target in LORA_TARGETS
    }
    audit = parameter_audit(FakeLoRAModel())
    assert audit.trainable_parameter_count == 25
    assert audit.total_parameter_count == 100
    assert audit.trainable_percentage == 25


def run_manifest(tmp_path, *, max_train_samples=10, records=None):
    config = load_student_kd_config(CONFIG_PATH)
    selected = records or [kd_record(index) for index in range(10)]
    processed = preprocessing(selected)
    return build_kd_training_run_manifest(
        config=config,
        config_path=CONFIG_PATH,
        dataset_path=DATASET_PATH,
        dataset_manifest_path=MANIFEST_PATH,
        sample_ids=[record.sample_id for record in selected],
        max_train_samples=max_train_samples,
        dtype=DTypeSelection("cuda", "float16", False, True),
        tokenizer=KDTokenizer(),
        output_dir=tmp_path,
        resolved_model_revision="model-revision",
        lora_module_matches={target: 28 for target in LORA_TARGETS},
        parameters=parameter_audit(FakeLoRAModel()),
        preprocessing=processed.audit,
        created_at=FIXED_TIME,
    )


@pytest.mark.artifact
def test_manifest_captures_dataset_tokenizer_masking_and_output_identity(tmp_path):
    manifest = run_manifest(tmp_path)

    assert manifest.dataset_sha256 == EXPECTED_KD_DATASET_SHA256
    assert manifest.dataset_version == "student_kd_v1"
    assert manifest.source_split == "train"
    assert manifest.tokenizer.chat_template_sha256 is not None
    assert manifest.tokenizer.enable_thinking is False
    assert manifest.target_only_supervision is True
    assert manifest.max_train_samples == 10
    assert manifest.sample_count == 10
    assert manifest.expected_optimizer_steps == 3
    assert manifest.checkpoint_policy == {
        "save_strategy": "steps",
        "save_steps": 10,
        "save_total_limit": 3,
    }
    assert manifest.output_directory == str(tmp_path.resolve())


@pytest.mark.artifact
def test_resume_compatibility_fails_on_dataset_sample_and_tokenizer_identity(tmp_path):
    existing = run_manifest(tmp_path)
    validate_kd_training_run_compatibility(existing, existing.model_copy())

    for field, value in (
        ("dataset_sha256", "a" * 64),
        ("selected_sample_ids_sha256", "b" * 64),
        ("max_train_samples", 100),
        ("resolved_runtime_dtype", "bfloat16"),
    ):
        with pytest.raises(TrainingCheckpointError, match=field):
            validate_kd_training_run_compatibility(
                existing, existing.model_copy(update={field: value})
            )

    changed_tokenizer = existing.tokenizer.model_copy(update={"chat_template_sha256": "c" * 64})
    with pytest.raises(TrainingCheckpointError, match="tokenizer"):
        validate_kd_training_run_compatibility(
            existing,
            existing.model_copy(update={"tokenizer": changed_tokenizer}),
        )


@pytest.mark.artifact
def test_sample_order_digest_and_max_train_samples_change_run_identity(tmp_path):
    original = run_manifest(tmp_path)
    reordered_records = [kd_record(index) for index in reversed(range(10))]
    reordered = run_manifest(tmp_path, records=reordered_records)
    different_limit = run_manifest(tmp_path, max_train_samples=None)

    assert original.selected_sample_ids_sha256 != reordered.selected_sample_ids_sha256
    assert original.max_train_samples != different_limit.max_train_samples


@pytest.mark.artifact
def test_frozen_dataset_sha_and_canonical_count_are_real():
    assert file_sha256(DATASET_PATH) == EXPECTED_KD_DATASET_SHA256
    with DATASET_PATH.open(encoding="utf-8") as source:
        assert sum(1 for line in source if line.strip()) == 1588
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["source_split"] == "train"
    assert manifest["statistics"]["output_record_count"] == 1588


def test_kd_cli_supports_smoke_resume_and_local_only_audit(tmp_path):
    args = parse_training_args(
        [
            "--config",
            str(CONFIG_PATH),
            "--output-dir",
            str(tmp_path),
            "--max-train-samples",
            "10",
            "--resume",
        ]
    )
    audit_args = parse_audit_args(["--local-files-only"])

    assert args.max_train_samples == 10
    assert args.resume is True
    assert args.output_dir == tmp_path
    assert audit_args.local_files_only is True
