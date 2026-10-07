"""Actual-chat-template token length analysis for R2-07 ontology-aware records."""

import hashlib
import math
import statistics
from collections.abc import Iterable
from typing import Any

from medtext2kg.student.kd_models import (
    StudentKDLongestSequence,
    StudentKDTokenizerIdentity,
    StudentKDTokenLengthAnalysis,
)
from medtext2kg.student.kd_prompts import STUDENT_KD_PROMPT_VERSION
from medtext2kg.student.models import StudentSFTRecord, TokenLengthSummary

KD_TOKEN_THRESHOLDS = (1024, 1152, 1280, 1536, 1792, 2048)
_MEDICAL_TEXT_PREFIX = "Medical text:\n"
_ONTOLOGY_CONTEXT_SEPARATOR = "\n\nOntology schema context"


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
    generation_marker_lengths: list[int] = []
    prompt_lengths: list[int] = []
    target_lengths: list[int] = []
    total_lengths: list[int] = []
    longest_candidates: list[StudentKDLongestSequence] = []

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
        generation_marker_lengths.append(len(prompt_ids) - len(system_user_ids))
        prompt_lengths.append(len(prompt_ids))
        target_length = len(full_ids) - len(prompt_ids)
        target_lengths.append(target_length)
        total_lengths.append(len(full_ids))
        medical_text, ontology_context = _split_user_content(messages[1]["content"])
        component_char_counts = {
            "medical_text": len(medical_text),
            "ontology_context": len(ontology_context),
            "assistant_target": len(messages[2]["content"]),
        }
        dominant_component = max(component_char_counts, key=component_char_counts.get)
        longest_candidates.append(
            StudentKDLongestSequence(
                rank=1,
                sample_id=row.sample_id,
                prompt_token_count=len(prompt_ids),
                target_token_count=target_length,
                total_token_count=len(full_ids),
                medical_text_char_count=component_char_counts["medical_text"],
                ontology_context_char_count=component_char_counts["ontology_context"],
                target_json_char_count=component_char_counts["assistant_target"],
                dominant_content_component=dominant_component,
            )
        )

    longest = sorted(
        longest_candidates,
        key=lambda item: (-item.total_token_count, item.sample_id),
    )[:10]
    ranked_longest = [
        item.model_copy(update={"rank": rank}) for rank, item in enumerate(longest, 1)
    ]

    return StudentKDTokenLengthAnalysis(
        sample_count=len(rows),
        model_name=model_name,
        tokenizer=build_kd_tokenizer_identity(tokenizer, requested_model_name=model_name),
        system=_summarize(system_lengths),
        user=_summarize(user_lengths),
        generation_marker=_summarize(generation_marker_lengths),
        prompt=_summarize(prompt_lengths),
        assistant_target=_summarize(target_lengths),
        full_sequence=_summarize(total_lengths),
        longest_sequences=ranked_longest,
    )


def _split_user_content(content: str) -> tuple[str, str]:
    if not content.startswith(_MEDICAL_TEXT_PREFIX):
        raise StudentKDTokenAnalysisError("KD user content is missing the medical text prefix")
    payload = content[len(_MEDICAL_TEXT_PREFIX) :]
    try:
        medical_text, context_suffix = payload.split(_ONTOLOGY_CONTEXT_SEPARATOR, maxsplit=1)
    except ValueError as exc:
        raise StudentKDTokenAnalysisError(
            "KD user content is missing the ontology context section"
        ) from exc
    ontology_context = f"Ontology schema context{context_suffix}"
    if not medical_text or not ontology_context:
        raise StudentKDTokenAnalysisError("KD user content contains an empty input component")
    return medical_text, ontology_context


def build_kd_tokenizer_identity(
    tokenizer: Any, *, requested_model_name: str
) -> StudentKDTokenizerIdentity:
    """Return a safe tokenizer/chat-template identity without prompt contents."""
    init_kwargs = getattr(tokenizer, "init_kwargs", {})
    if not isinstance(init_kwargs, dict):
        init_kwargs = {}
    revision = init_kwargs.get("_commit_hash")
    if not isinstance(revision, str) or not revision:
        revision = None
    chat_template = getattr(tokenizer, "chat_template", None)
    chat_template_sha256 = None
    if isinstance(chat_template, str) and chat_template:
        chat_template_sha256 = hashlib.sha256(chat_template.encode("utf-8")).hexdigest()
    try:
        vocabulary_size = len(tokenizer)
    except TypeError:
        vocabulary_size = None
    resolved_name = getattr(tokenizer, "name_or_path", requested_model_name)
    if not isinstance(resolved_name, str) or not resolved_name:
        resolved_name = requested_model_name
    return StudentKDTokenizerIdentity(
        requested_model_name=requested_model_name,
        resolved_name_or_path=resolved_name,
        tokenizer_class=type(tokenizer).__name__,
        tokenizer_revision=revision,
        vocabulary_size=vocabulary_size,
        chat_template_sha256=chat_template_sha256,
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
