"""Chat-template tokenization, target-only labels, and length analysis."""

import math
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from medtext2kg.student.models import (
    StudentSFTRecord,
    TokenLengthAnalysis,
    TokenLengthSummary,
)
from medtext2kg.student.prompts import STUDENT_SFT_PROMPT_VERSION

TOKEN_THRESHOLDS = (512, 768, 1024, 1536, 2048)


class StudentTokenizationError(ValueError):
    """The chat template cannot produce safe target-only training labels."""


@dataclass(frozen=True)
class TokenizedStudentExample:
    sample_id: str
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    prompt_token_count: int
    assistant_token_count: int


def tokenize_student_record(record: StudentSFTRecord, tokenizer: Any) -> TokenizedStudentExample:
    """Mask the full prompt prefix and retain loss only on assistant target tokens."""
    messages = [message.model_dump() for message in record.messages]
    prompt_ids = _as_token_ids(
        tokenizer.apply_chat_template(
            messages[:2],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    full_ids = _as_token_ids(
        tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=False,
        )
    )
    if not prompt_ids or len(full_ids) <= len(prompt_ids):
        raise StudentTokenizationError(
            f"Chat template produced no assistant target tokens for {record.sample_id!r}"
        )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise StudentTokenizationError(
            f"Prompt token IDs are not a prefix of full token IDs for {record.sample_id!r}"
        )
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    return TokenizedStudentExample(
        sample_id=record.sample_id,
        input_ids=full_ids,
        attention_mask=[1] * len(full_ids),
        labels=labels,
        prompt_token_count=len(prompt_ids),
        assistant_token_count=len(full_ids) - len(prompt_ids),
    )


def tokenize_training_records(
    records: Iterable[StudentSFTRecord],
    tokenizer: Any,
    *,
    max_seq_length: int,
) -> list[TokenizedStudentExample]:
    if max_seq_length <= 0:
        raise ValueError("max_seq_length must be positive")
    examples = [tokenize_student_record(record, tokenizer) for record in records]
    oversized = [example for example in examples if len(example.input_ids) > max_seq_length]
    if oversized:
        longest = max(len(example.input_ids) for example in oversized)
        raise StudentTokenizationError(
            f"{len(oversized)}/{len(examples)} sequences exceed max_seq_length={max_seq_length}; "
            f"longest={longest}. Increase max_seq_length after tokenizer analysis. "
            "Targets are never silently truncated."
        )
    return examples


class TokenizedStudentDataset:
    """Minimal Trainer-compatible dataset without importing torch at module import time."""

    def __init__(self, examples: Sequence[TokenizedStudentExample]) -> None:
        self.examples = tuple(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        example = self.examples[index]
        return {
            "input_ids": example.input_ids,
            "attention_mask": example.attention_mask,
            "labels": example.labels,
        }


def select_training_records(
    records: Sequence[StudentSFTRecord],
    max_train_samples: int | None,
) -> list[StudentSFTRecord]:
    if max_train_samples is None:
        return list(records)
    if max_train_samples <= 0:
        raise ValueError("max_train_samples must be positive")
    return list(records[:max_train_samples])


def analyze_token_lengths(
    records: Iterable[StudentSFTRecord],
    tokenizer: Any,
    *,
    model_name: str,
) -> TokenLengthAnalysis:
    examples = [tokenize_student_record(record, tokenizer) for record in records]
    if not examples:
        raise StudentTokenizationError("At least one SFT record is required for analysis")
    full_lengths = [len(example.input_ids) for example in examples]
    prompt_lengths = [example.prompt_token_count for example in examples]
    assistant_lengths = [example.assistant_token_count for example in examples]
    return TokenLengthAnalysis(
        sample_count=len(examples),
        model_name=model_name,
        prompt_version=STUDENT_SFT_PROMPT_VERSION,
        full_sequence=_summarize(full_lengths),
        prompt=_summarize(prompt_lengths),
        assistant_target=_summarize(assistant_lengths),
    )


def _as_token_ids(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise StudentTokenizationError("Expected one tokenized conversation")
        value = value[0]
    if not isinstance(value, list) or any(type(token) is not int for token in value):
        raise StudentTokenizationError("Chat template did not return integer token IDs")
    return value


def _summarize(lengths: list[int]) -> TokenLengthSummary:
    ordered = sorted(lengths)
    exceeding = {
        threshold: sum(length > threshold for length in ordered) for threshold in TOKEN_THRESHOLDS
    }
    return TokenLengthSummary(
        minimum=ordered[0],
        mean=statistics.fmean(ordered),
        median=statistics.median(ordered),
        p90=_percentile(ordered, 0.90),
        p95=_percentile(ordered, 0.95),
        p99=_percentile(ordered, 0.99),
        maximum=ordered[-1],
        exceeding=exceeding,
        exceeding_percent={
            threshold: count / len(ordered) * 100 for threshold, count in exceeding.items()
        },
    )


def _percentile(ordered: list[int], quantile: float) -> float:
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
