"""CPU-only checks for the R2-08 text-only response-level KD ablation."""

from pathlib import Path

import pytest

from medtext2kg.student.kd_prompts import build_student_kd_messages
from medtext2kg.student.kd_text_only_prompts import (
    STUDENT_KD_TEXT_ONLY_PROMPT_VERSION,
    build_student_kd_text_only_messages,
)
from medtext2kg.student.models import StudentMessage, StudentSFTRecord
from medtext2kg.student.prompts import build_student_messages
from medtext2kg.training.kd_config import load_student_kd_config
from medtext2kg.training.kd_text_only_config import load_student_kd_text_only_config
from medtext2kg.training.kd_text_only_dataset import build_student_kd_text_only_records
from medtext2kg.training.kd_text_only_training import (
    StudentKDTrainingError,
    preprocess_student_kd_text_only_records,
)
from medtext2kg.training.kd_training import expected_optimizer_steps
from tests.distillation_fakes import fake_ontology_context

R2_07_CONFIG = Path("configs/experiments/student_kd_qwen3_1_7b_v1.yaml")
R2_08_CONFIG = Path("configs/experiments/student_kd_text_only_qwen3_1_7b_v1.yaml")
TARGET = '{"document_id":null,"entities":[],"relations":[],"metadata":{}}'


class TextOnlyTokenizer:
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
        prompt = [11, 12, 21, 22]
        if len(messages) == 2 and add_generation_prompt:
            assert messages[1]["content"] == "The patient reports cough."
            assert "ontology" not in messages[1]["content"].casefold()
            return prompt
        if len(messages) == 3 and not add_generation_prompt:
            assert messages[2]["content"] == TARGET
            return prompt + [31, 32, 33]
        raise AssertionError("unexpected chat-template call")


def r2_07_record(sample_id: str, text: str) -> StudentSFTRecord:
    return StudentSFTRecord(
        sample_id=sample_id,
        prompt_version="student_kd_v1",
        messages=[
            StudentMessage(role="system", content="Frozen R2-07 system prompt."),
            StudentMessage(
                role="user",
                content=(
                    f"Medical text:\n{text}\n\n"
                    "Ontology schema context (schema guidance only; not factual evidence):\n"
                    "Entity types:\n- Patient\nRelations:\n- None retrieved"
                ),
            ),
            StudentMessage(role="assistant", content=TARGET),
        ],
    )


def test_text_only_prompt_contains_only_medical_text_in_user_message():
    text = "The patient reports cough."
    messages = build_student_kd_text_only_messages(text)

    assert messages[1].content == text
    rendered = "\n".join(message.content for message in messages)
    assert "OntologyContext" not in rendered
    assert "Ontology schema context" not in rendered
    assert "sample-123" not in rendered
    assert "diagnosis_label" not in rendered
    assert "Gold" not in rendered
    assert STUDENT_KD_TEXT_ONLY_PROMPT_VERSION == "student_kd_text_only_v1"


def test_derived_records_preserve_order_and_exact_teacher_target():
    records = [
        r2_07_record("sample-b", "The patient reports cough."),
        r2_07_record("sample-a", "The patient takes amlodipine."),
    ]

    derived = build_student_kd_text_only_records(records)

    assert [record.sample_id for record in derived] == ["sample-b", "sample-a"]
    assert [record.messages[2].content for record in derived] == [TARGET, TARGET]
    assert [record.messages[2].content for record in derived] == [
        record.messages[2].content for record in records
    ]
    assert derived[0].messages[1].content == "The patient reports cough."
    assert derived[1].messages[1].content == "The patient takes amlodipine."


def test_text_only_target_only_masking_matches_frozen_objective():
    derived = build_student_kd_text_only_records(
        [r2_07_record("sample-1", "The patient reports cough.")]
    )

    result = preprocess_student_kd_text_only_records(
        derived,
        TextOnlyTokenizer(),
        model_name="Qwen/Qwen3-1.7B",
    )

    example = result.examples[0]
    assert example.labels == [-100, -100, -100, -100, 31, 32, 33]
    assert example.labels[: example.prompt_token_count] == [-100] * 4
    assert example.labels[example.prompt_token_count :] == example.input_ids[4:]
    assert result.audit.masking_policy == "assistant_target_only_v1"
    assert result.audit.truncation_count == 0
    assert result.audit.zero_supervision_count == 0
    assert result.audit.malformed_label_count == 0


def test_text_only_preprocessing_rejects_trace_leakage():
    record = build_student_kd_text_only_records(
        [r2_07_record("sample-1", "The patient reports cough.")]
    )[0]
    leaked = record.model_copy(deep=True)
    leaked.messages[1].content += " sample-1"

    with pytest.raises(StudentKDTrainingError, match="sample_id leaked"):
        preprocess_student_kd_text_only_records(
            [leaked],
            TextOnlyTokenizer(),
            model_name="Qwen/Qwen3-1.7B",
        )


def test_text_only_training_config_matches_r2_07_except_ablation_inputs():
    r2_07 = load_student_kd_config(R2_07_CONFIG)
    r2_08 = load_student_kd_text_only_config(R2_08_CONFIG)

    assert r2_08.model == r2_07.model
    assert r2_08.seed == r2_07.seed
    assert r2_08.training == r2_07.training
    assert r2_08.lora == r2_07.lora
    assert r2_08.quantization == r2_07.quantization
    assert r2_08.prompt.version == "student_kd_text_only_v1"
    assert "student_kd_text_only_v1" in r2_08.dataset.path


@pytest.mark.parametrize(("sample_count", "expected"), [(10, 3), (100, 21), (1588, 300)])
def test_text_only_expected_optimizer_steps_match_r2_07(sample_count, expected):
    assert (
        expected_optimizer_steps(
            sample_count=sample_count,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            num_train_epochs=3,
        )
        == expected
    )


def test_r2_06_and_r2_07_prompt_regression_contracts():
    text = "The patient reports cough."
    r2_06 = build_student_messages(text)
    r2_07 = build_student_kd_messages(text, fake_ontology_context())

    assert r2_06[1].content == text
    assert r2_06[0].content.startswith("Prompt version: student_sft_v1")
    assert r2_07[0].content.startswith("Prompt version: student_kd_v1")
    assert r2_07[1].content.startswith(f"Medical text:\n{text}\n\n")
    assert "Ontology schema context" in r2_07[1].content
