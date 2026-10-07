"""Actual-chat-template token length analysis for R2-07 ontology-aware records."""

import math
import statistics
from collections.abc import Iterable
from typing import Any

from medtext2kg.student.kd_models import StudentKDTokenLengthAnalysis
from medtext2kg.student.kd_prompts import STUDENT_KD_PROMPT_VERSION
from medtext2kg.student.models import StudentSFTRecord, TokenLengthSummary

KD_TOKEN_THRESHOLDS = (512, 768, 1024, 1152, 1536, 2048)


class StudentKDTokenAnalysisError(ValueError):
    """KD messages cannot be measured safely with the supplied chat template."""


def analyze_student_kd_token_lengths(
    records: Iterable[StudentSFTRecord],
    tokenizer: Any,
    *,
    model_name: str,
) -> StudentKDTokenLengthAnalysis:
    rows = list(records)
    if not rows:
        raise StudentKDTokenAnalysisError("At least one Student KD record is required")
    system_lengths: list[int] = []
    user_lengths: list[int] = []
    generation_prompt_lengths: list[int] = []
    target_lengths: list[int] = []
    total_lengths: list[int] = []

    for row in rows:
        if row.prompt_version != STUDENT_KD_PROMPT_VERSION:
            raise StudentKDTokenAnalysisError(
                f"Unexpected prompt version for KD record {row.sample_id!r}"
            )
        messages = [message.model_dump() for message in row.messages]
        system_ids = _chat_ids(tokenizer, messages[:1], add_generation_prompt=False)
        system_user_ids = _chat_ids(tokenizer, messages[:2], add_generation_prompt=False)
        prompt_ids = _chat_ids(tokenizer, messages[:2], add_generation_prompt=True)
        full_ids = _chat_ids(tokenizer, messages, add_generation_prompt=False)
        if system_user_ids[: len(system_ids)] != system_ids:
            raise StudentKDTokenAnalysisError("System chat tokens are not a prompt prefix")
        if prompt_ids[: len(system_user_ids)] != system_user_ids:
            raise StudentKDTokenAnalysisError("User chat tokens are not a generation prefix")
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise StudentKDTokenAnalysisError("KD prompt tokens are not a full-sequence prefix")
        system_lengths.append(len(system_ids))
        user_lengths.append(len(system_user_ids) - len(system_ids))
        generation_prompt_lengths.append(len(prompt_ids) - len(system_user_ids))
        target_lengths.append(len(full_ids) - len(prompt_ids))
        total_lengths.append(len(full_ids))

    return StudentKDTokenLengthAnalysis(
        sample_count=len(rows),
        model_name=model_name,
        system=_summarize(system_lengths),
        user=_summarize(user_lengths),
        generation_prompt=_summarize(generation_prompt_lengths),
        assistant_target=_summarize(target_lengths),
        full_sequence=_summarize(total_lengths),
    )


def _chat_ids(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
) -> list[int]:
    value = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
    )
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise StudentKDTokenAnalysisError("Expected one tokenized conversation")
        value = value[0]
    if not isinstance(value, list) or any(type(token) is not int for token in value):
        raise StudentKDTokenAnalysisError("Chat template did not return integer token IDs")
    return value


def _summarize(lengths: list[int]) -> TokenLengthSummary:
    ordered = sorted(lengths)
    exceeding = {
        threshold: sum(length > threshold for length in ordered)
        for threshold in KD_TOKEN_THRESHOLDS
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
