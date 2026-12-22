"""Opt-in runtime confidence collection for Hugging Face generation.

The collector is deliberately sidecar-only: historical ``StudentPrediction``
JSON remains byte-compatible, while an explicitly enabled run can retain
selected-token evidence emitted by ``generate(output_scores=True)``.
Processed generation scores are not raw logits and neither is a calibrated
correctness probability.
"""

from __future__ import annotations

import json
import math
import re
import zipfile
from collections.abc import Callable, Iterable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from medtext2kg.evaluation.calibration import (
    ConfidenceObservation,
    SignalStatus,
    TokenScoreEvidence,
    sequence_score_observation,
)
from medtext2kg.student.io import atomic_write_bytes, bytes_sha256, jsonl_bytes, stable_json

RUNTIME_CONFIDENCE_CONTRACT_VERSION = "r5_runtime_confidence_v1"
RUNTIME_CONFIDENCE_IMPLEMENTATION_VERSION = "r5_runtime_confidence_v1"
RUNTIME_CONFIDENCE_MANIFEST_VERSION = "r5_runtime_confidence_manifest_v2"
RUNTIME_SCORE_DEFINITION = "selected_token_log_probability_v1"


class RuntimeConfidenceError(ValueError):
    """Raised when supplied generation evidence cannot be verified safely."""


class RuntimeScoreSource(StrEnum):
    PROCESSED_GENERATION_SCORES = "processed_generation_scores"
    RAW_MODEL_LOGITS = "raw_model_logits"


class RuntimeConfidenceConfig(BaseModel):
    """Explicit opt-in controls; disabled mode adds no generation kwargs."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    enabled: bool = False
    include_special_tokens: bool = False
    include_eos: bool = False
    collect_entropy: bool = False
    generation_mode: str = "greedy"
    score_source: RuntimeScoreSource = RuntimeScoreSource.PROCESSED_GENERATION_SCORES

    @model_validator(mode="after")
    def validate_mode(self) -> "RuntimeConfidenceConfig":
        if self.generation_mode != "greedy":
            raise RuntimeConfidenceError(
                "only greedy generation confidence collection is currently supported"
            )
        return self


class RuntimeConfidenceContext(BaseModel):
    """Identity binding supplied by the inference caller, not inferred from text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1)
    condition_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    model_identity: str = Field(min_length=1)
    tokenizer_identity: str = Field(min_length=1)
    adapter_identity: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    retrieval_identity: str | None = None
    prediction_unit_id: str = Field(min_length=1)
    prediction_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    inference_config_identity: str | None = Field(default=None, min_length=1)


class ConfidenceExpectedIdentity(BaseModel):
    """Independently supplied expectations for a downloaded smoke archive."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_commit: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    runtime_source_identity: str | None = None
    conditions: tuple[str, ...] = ()
    sample_ids: tuple[str, ...] = ()
    model_revision: str | None = None
    adapter_identities: dict[str, str] = Field(default_factory=dict)
    retrieval_identity: str | None = None
    generation_config_identity: str | None = None
    require_instrumentation_equivalence: bool = True


class RuntimeTokenScore(BaseModel):
    """One selected generated-token score aligned to one generation step."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    step_index: int = Field(ge=0)
    token_id: int = Field(ge=0)
    log_probability: float
    entropy: float | None = Field(default=None, ge=0)


class RuntimeConfidenceEvidence(BaseModel):
    """Compact prediction-bound confidence sidecar record."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    contract_version: str = RUNTIME_CONFIDENCE_CONTRACT_VERSION
    implementation_version: str = RUNTIME_CONFIDENCE_IMPLEMENTATION_VERSION
    context: RuntimeConfidenceContext
    score_source: RuntimeScoreSource
    score_definition: str = RUNTIME_SCORE_DEFINITION
    raw_logits_available: bool = False
    status: SignalStatus
    unavailable_reason: str | None = None
    generation_outcome: str = "unknown"
    parsing_outcome: str = "not_attempted"
    ontology_outcome: str = "not_attempted"
    prompt_token_count: int = Field(ge=0)
    generated_token_ids: tuple[int, ...] = ()
    generated_token_count: int = Field(ge=0)
    eligible_token_count: int = Field(ge=0)
    generation_step_count: int = Field(ge=0)
    eos_position: int | None = Field(default=None, ge=0)
    include_special_tokens: bool = False
    include_eos: bool = False
    token_scores: tuple[RuntimeTokenScore, ...] = ()
    sequence_log_probability: float | None = None
    mean_token_log_probability: float | None = None
    mean_token_negative_log_likelihood: float | None = None
    minimum_token_log_probability: float | None = None
    lower_quantile_token_log_probability: float | None = None
    mean_entropy: float | None = None
    runtime_ms: float | None = Field(default=None, ge=0)
    baseline_generated_token_ids: tuple[int, ...] | None = None
    instrumentation_equivalence: bool | None = None
    entropy_distribution_complete: bool = False

    @model_validator(mode="after")
    def validate_record(self) -> "RuntimeConfidenceEvidence":
        if self.generated_token_count != len(self.generated_token_ids):
            raise RuntimeConfidenceError("generated token count does not match token IDs")
        if self.baseline_generated_token_ids is not None and any(
            isinstance(token, bool) or token < 0 for token in self.baseline_generated_token_ids
        ):
            raise RuntimeConfidenceError("baseline token IDs must be non-negative integers")
        if self.instrumentation_equivalence is True and (
            self.baseline_generated_token_ids is None
            or tuple(self.baseline_generated_token_ids) != self.generated_token_ids
        ):
            raise RuntimeConfidenceError("instrumentation equivalence requires identical token IDs")
        if self.instrumentation_equivalence is False and self.baseline_generated_token_ids is None:
            raise RuntimeConfidenceError("failed equivalence requires baseline token IDs")
        if self.mean_entropy is not None and not self.entropy_distribution_complete:
            raise RuntimeConfidenceError(
                "entropy requires a complete normalized distribution provenance flag"
            )
        if self.status is SignalStatus.AVAILABLE:
            if self.generation_step_count < self.generated_token_count:
                raise RuntimeConfidenceError(
                    "available generation steps cannot be fewer than generated tokens"
                )
            if self.unavailable_reason is not None:
                raise RuntimeConfidenceError("available evidence cannot have an unavailable reason")
            if self.eligible_token_count != len(self.token_scores) or not self.token_scores:
                raise RuntimeConfidenceError("available evidence requires eligible token scores")
            for value in (
                self.sequence_log_probability,
                self.mean_token_log_probability,
                self.mean_token_negative_log_likelihood,
                self.minimum_token_log_probability,
                self.lower_quantile_token_log_probability,
            ):
                if value is None or not math.isfinite(value):
                    raise RuntimeConfidenceError("available evidence requires finite aggregates")
        elif not self.unavailable_reason:
            raise RuntimeConfidenceError("unavailable evidence requires an explicit reason")
        return self

    def to_token_score_evidence(self) -> TokenScoreEvidence:
        """Convert selected-token evidence to the accepted R5-06 contract."""

        if self.status is not SignalStatus.AVAILABLE:
            return TokenScoreEvidence(
                sample_id=self.context.sample_id,
                prediction_unit_id=self.context.prediction_unit_id,
                condition_id=self.context.condition_id,
                prompt_token_count=self.prompt_token_count,
                generated_token_count=0,
                include_special_tokens=self.include_special_tokens,
                include_eos=self.include_eos,
                decoding_processed_distribution=(
                    self.score_source is RuntimeScoreSource.PROCESSED_GENERATION_SCORES
                ),
                status=SignalStatus.UNAVAILABLE,
                unavailable_reason=self.unavailable_reason,
            )
        return TokenScoreEvidence(
            sample_id=self.context.sample_id,
            prediction_unit_id=self.context.prediction_unit_id,
            condition_id=self.context.condition_id,
            prompt_token_count=self.prompt_token_count,
            generated_token_count=len(self.token_scores),
            token_log_probabilities=tuple(score.log_probability for score in self.token_scores),
            include_special_tokens=self.include_special_tokens,
            include_eos=self.include_eos,
            decoding_processed_distribution=(
                self.score_source is RuntimeScoreSource.PROCESSED_GENERATION_SCORES
            ),
        )

    def to_observation(self) -> ConfidenceObservation:
        return sequence_score_observation(self.to_token_score_evidence())


class ConfidenceArtifactFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = Field(pattern=r"^[A-Za-z0-9._/-]+$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)


class ConfidenceEvidenceManifest(BaseModel):
    """Non-self-referential manifest for a synthetic confidence evidence bundle."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_version: str = RUNTIME_CONFIDENCE_MANIFEST_VERSION
    run_id: str = Field(min_length=1)
    source_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    synthetic_evidence_only: bool = True
    conditions: tuple[str, ...]
    sample_ids: tuple[str, ...]
    files: tuple[ConfidenceArtifactFile, ...]
    archive_status: str = "PENDING_OWNER_GPU_EXECUTION"
    prediction_binding: bool = True


def _to_flat_floats(vector: Any) -> list[float]:
    if hasattr(vector, "detach"):
        vector = vector.detach()
    if hasattr(vector, "float"):
        vector = vector.float()
    if hasattr(vector, "cpu"):
        vector = vector.cpu()
    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    while (
        isinstance(vector, (list, tuple))
        and len(vector) == 1
        and isinstance(vector[0], (list, tuple))
    ):
        vector = vector[0]
    if not isinstance(vector, (list, tuple)):
        raise RuntimeConfidenceError("generation score vector is not a sequence")
    return [float(value) for value in vector]


def _to_token_ids(sequences: Any) -> list[int]:
    if hasattr(sequences, "detach"):
        sequences = sequences.detach()
    if hasattr(sequences, "cpu"):
        sequences = sequences.cpu()
    if hasattr(sequences, "tolist"):
        sequences = sequences.tolist()
    while (
        isinstance(sequences, (list, tuple))
        and len(sequences) == 1
        and isinstance(sequences[0], (list, tuple))
    ):
        sequences = sequences[0]
    if not isinstance(sequences, (list, tuple)):
        raise RuntimeConfidenceError("generation sequences are not token IDs")
    result = []
    for token in sequences:
        if isinstance(token, bool) or not isinstance(token, int) or token < 0:
            raise RuntimeConfidenceError("generated token IDs must be non-negative integers")
        result.append(token)
    return result


def _stable_log_softmax(vector: Sequence[float], selected_id: int) -> tuple[float, float | None]:
    if selected_id >= len(vector):
        raise RuntimeConfidenceError("selected generated token is outside the score vector")
    if any(math.isnan(value) or value == math.inf for value in vector):
        raise RuntimeConfidenceError(
            "generation score vectors cannot contain NaN or positive infinity"
        )
    finite = [value for value in vector if value != -math.inf]
    if not finite:
        raise RuntimeConfidenceError("generation score vector has no finite support")
    selected = vector[selected_id]
    if selected == -math.inf or not math.isfinite(selected):
        raise RuntimeConfidenceError("selected generated token has no finite score")
    maximum = max(finite)
    log_normalizer = maximum + math.log(sum(math.exp(value - maximum) for value in finite))
    log_probability = selected - log_normalizer
    probabilities = [
        (0.0 if value == -math.inf else math.exp(value - log_normalizer)) for value in vector
    ]
    entropy = -sum(p * math.log(p) for p in probabilities if p > 0)
    return log_probability, entropy


def unavailable_confidence_evidence(
    context: RuntimeConfidenceContext,
    *,
    prompt_token_count: int,
    reason: str,
    generation_outcome: str = "unknown",
    parsing_outcome: str = "not_attempted",
    ontology_outcome: str = "not_attempted",
    runtime_ms: float | None = None,
) -> RuntimeConfidenceEvidence:
    return RuntimeConfidenceEvidence(
        context=context,
        score_source=RuntimeScoreSource.PROCESSED_GENERATION_SCORES,
        status=SignalStatus.UNAVAILABLE,
        unavailable_reason=reason,
        generation_outcome=generation_outcome,
        parsing_outcome=parsing_outcome,
        ontology_outcome=ontology_outcome,
        prompt_token_count=prompt_token_count,
        generated_token_count=0,
        eligible_token_count=0,
        generation_step_count=0,
        runtime_ms=runtime_ms,
    )


def collect_generation_confidence(
    *,
    context: RuntimeConfidenceContext,
    prompt_token_count: int,
    generated_token_ids: Any,
    score_vectors: Sequence[Any] | None,
    config: RuntimeConfidenceConfig,
    eos_token_id: int | None = None,
    special_token_ids: Iterable[int] = (),
    runtime_ms: float | None = None,
) -> RuntimeConfidenceEvidence:
    """Collect one selected-token score per generation step.

    ``score_vectors`` may contain negative-infinity masked entries. At least one
    finite support value and a finite selected-token value are required. The
    generation scores are labelled as processed unless the caller explicitly
    supplies raw logits.
    """

    token_ids = _to_token_ids(generated_token_ids)
    if score_vectors is None:
        return unavailable_confidence_evidence(
            context,
            prompt_token_count=prompt_token_count,
            reason="generation_runtime_did_not_emit_score_distributions",
            runtime_ms=runtime_ms,
        ).model_copy(
            update={
                "generated_token_ids": tuple(token_ids),
                "generated_token_count": len(token_ids),
            }
        )
    if len(token_ids) != len(score_vectors):
        return unavailable_confidence_evidence(
            context,
            prompt_token_count=prompt_token_count,
            reason="generated_token_and_score_step_count_mismatch",
            runtime_ms=runtime_ms,
        ).model_copy(
            update={
                "generated_token_ids": tuple(token_ids),
                "generated_token_count": len(token_ids),
                "generation_step_count": len(score_vectors),
            }
        )
    special = set(special_token_ids)
    eos_position = next(
        (index for index, token in enumerate(token_ids) if token == eos_token_id),
        None,
    )
    token_scores: list[RuntimeTokenScore] = []
    for step_index, (token_id, vector) in enumerate(zip(token_ids, score_vectors, strict=True)):
        log_probability, entropy = _stable_log_softmax(_to_flat_floats(vector), token_id)
        is_eos = eos_token_id is not None and token_id == eos_token_id
        if (is_eos and not config.include_eos) or (
            token_id in special and not config.include_special_tokens
        ):
            continue
        token_scores.append(
            RuntimeTokenScore(
                step_index=step_index,
                token_id=token_id,
                log_probability=log_probability,
                entropy=entropy if config.collect_entropy else None,
            )
        )
    if not token_scores:
        return unavailable_confidence_evidence(
            context,
            prompt_token_count=prompt_token_count,
            reason="no_eligible_generated_tokens",
            runtime_ms=runtime_ms,
        ).model_copy(
            update={
                "generated_token_ids": tuple(token_ids),
                "generated_token_count": len(token_ids),
                "generation_step_count": len(score_vectors),
                "eos_position": eos_position,
                "include_special_tokens": config.include_special_tokens,
                "include_eos": config.include_eos,
            }
        )
    values = [score.log_probability for score in token_scores]
    ordered = sorted(values)
    position = 0.1 * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    lower_quantile = (
        ordered[lower]
        if lower == upper
        else ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
    )
    entropy_values = [score.entropy for score in token_scores if score.entropy is not None]
    return RuntimeConfidenceEvidence(
        context=context,
        score_source=config.score_source,
        raw_logits_available=config.score_source is RuntimeScoreSource.RAW_MODEL_LOGITS,
        status=SignalStatus.AVAILABLE,
        generation_outcome="generated",
        parsing_outcome="not_attempted",
        ontology_outcome="not_attempted",
        prompt_token_count=prompt_token_count,
        generated_token_ids=tuple(token_ids),
        generated_token_count=len(token_ids),
        eligible_token_count=len(token_scores),
        generation_step_count=len(score_vectors),
        eos_position=eos_position,
        include_special_tokens=config.include_special_tokens,
        include_eos=config.include_eos,
        token_scores=tuple(token_scores),
        sequence_log_probability=sum(values),
        mean_token_log_probability=sum(values) / len(values),
        mean_token_negative_log_likelihood=-sum(values) / len(values),
        minimum_token_log_probability=min(values),
        lower_quantile_token_log_probability=lower_quantile,
        mean_entropy=(sum(entropy_values) / len(entropy_values) if entropy_values else None),
        entropy_distribution_complete=bool(entropy_values),
        runtime_ms=runtime_ms,
    )


def attach_instrumentation_equivalence(
    evidence: RuntimeConfidenceEvidence,
    baseline_generated_token_ids: Sequence[int] | None,
) -> RuntimeConfidenceEvidence:
    """Bind a separately collected baseline token sequence to sidecar evidence."""

    if baseline_generated_token_ids is None:
        return evidence
    baseline = tuple(int(token) for token in baseline_generated_token_ids)
    if any(token < 0 for token in baseline):
        raise RuntimeConfidenceError("baseline token IDs must be non-negative integers")
    return evidence.model_copy(
        update={
            "baseline_generated_token_ids": baseline,
            "instrumentation_equivalence": baseline == evidence.generated_token_ids,
        }
    )


def generate_with_confidence(
    model: Any,
    *,
    encoded_inputs: dict[str, Any],
    tokenizer: Any,
    max_new_tokens: int,
    config: RuntimeConfidenceConfig | None,
    context: RuntimeConfidenceContext | None,
    runtime_ms: float | None = None,
    generated_token_sink: Callable[[list[int]], None] | None = None,
) -> tuple[list[int], str, RuntimeConfidenceEvidence | None]:
    """Run the same greedy generation, adding score kwargs only when enabled."""

    kwargs: dict[str, Any] = {
        **encoded_inputs,
        "do_sample": False,
        "max_new_tokens": max_new_tokens,
        "pad_token_id": (
            tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        ),
    }
    enabled = config is not None and config.enabled
    if enabled:
        if config.score_source is RuntimeScoreSource.RAW_MODEL_LOGITS:
            raise RuntimeConfidenceError(
                "the standard generate API exposes processed scores only; "
                "raw-logit collection requires an explicit model hook"
            )
        kwargs.update(output_scores=True, return_dict_in_generate=True)
    generation = model.generate(**kwargs)
    input_ids = encoded_inputs["input_ids"]
    prompt_token_count = int(input_ids.shape[-1])
    sequences = generation.sequences if enabled else generation
    sequence_ids = _to_token_ids(sequences)
    output_ids = sequence_ids[prompt_token_count:]
    if generated_token_sink is not None:
        generated_token_sink(list(output_ids))
    raw_response = tokenizer.decode(output_ids, skip_special_tokens=True)
    if not enabled:
        return output_ids, raw_response, None
    if context is None:
        raise RuntimeConfidenceError("confidence-enabled generation requires a context")
    evidence = collect_generation_confidence(
        context=context,
        prompt_token_count=prompt_token_count,
        generated_token_ids=output_ids,
        score_vectors=getattr(generation, "scores", None),
        config=config,
        eos_token_id=getattr(tokenizer, "eos_token_id", None),
        special_token_ids=(
            getattr(tokenizer, "eos_token_id", None),
            getattr(tokenizer, "pad_token_id", None),
        ),
        runtime_ms=runtime_ms,
    )
    return output_ids, raw_response, evidence


def _safe_member(path: str) -> bool:
    candidate = Path(path)
    return (
        path
        and not candidate.is_absolute()
        and ".." not in candidate.parts
        and not any(part == "" for part in candidate.parts)
        and not re.match(r"^[A-Za-z]:", path)
    )


def export_confidence_bundle(
    output_dir: str | Path,
    *,
    run_id: str,
    source_commit: str,
    records: Sequence[RuntimeConfidenceEvidence],
    runtime_manifest: dict[str, Any],
    predictions_bytes: bytes | None = None,
) -> ConfidenceEvidenceManifest:
    """Write deterministic, prediction-bound sidecar evidence and a manifest."""

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if predictions_bytes is None:
        raise RuntimeConfidenceError(
            "prediction-bound confidence bundles require predictions.jsonl"
        )
    if any(record.context.prediction_sha256 is None for record in records):
        raise RuntimeConfidenceError(
            "prediction-bound confidence bundles require prediction_sha256 on every record"
        )
    ordered = tuple(
        sorted(records, key=lambda record: (record.context.condition_id, record.context.sample_id))
    )
    records_bytes = jsonl_bytes(ordered)
    runtime_bytes = (stable_json(runtime_manifest) + "\n").encode("utf-8")
    atomic_write_bytes(root / "confidence_records.jsonl", records_bytes)
    atomic_write_bytes(root / "runtime_manifest.json", runtime_bytes)
    files = [
        ConfidenceArtifactFile(
            path="confidence_records.jsonl",
            sha256=bytes_sha256(records_bytes),
            size_bytes=len(records_bytes),
        ),
        ConfidenceArtifactFile(
            path="runtime_manifest.json",
            sha256=bytes_sha256(runtime_bytes),
            size_bytes=len(runtime_bytes),
        ),
    ]
    atomic_write_bytes(root / "predictions.jsonl", predictions_bytes)
    files.append(
        ConfidenceArtifactFile(
            path="predictions.jsonl",
            sha256=bytes_sha256(predictions_bytes),
            size_bytes=len(predictions_bytes),
        )
    )
    manifest = ConfidenceEvidenceManifest(
        run_id=run_id,
        source_commit=source_commit,
        conditions=tuple(sorted({record.context.condition_id for record in ordered})),
        sample_ids=tuple(sorted({record.context.sample_id for record in ordered})),
        files=tuple(files),
        prediction_binding=True,
    )
    atomic_write_bytes(root / "confidence_manifest.json", (stable_json(manifest) + "\n").encode())
    return manifest


def _is_finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def _expected_quantile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _assert_close(actual: float | None, expected: float, label: str) -> None:
    if actual is None or not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-7):
        raise RuntimeConfidenceError(f"confidence aggregate mismatch: {label}")


def _verify_record_numerics(record: RuntimeConfidenceEvidence) -> None:
    if record.status is not SignalStatus.AVAILABLE:
        return
    if record.eligible_token_count != len(record.token_scores):
        raise RuntimeConfidenceError("eligible token count mismatch")
    values: list[float] = []
    seen_steps: set[int] = set()
    for score in record.token_scores:
        if score.step_index in seen_steps or score.step_index >= record.generation_step_count:
            raise RuntimeConfidenceError("invalid or duplicate token score step")
        if record.generated_token_ids[score.step_index] != score.token_id:
            raise RuntimeConfidenceError("token score is not aligned to generated token IDs")
        if not math.isfinite(score.log_probability):
            raise RuntimeConfidenceError("selected token log probability is not finite")
        seen_steps.add(score.step_index)
        values.append(score.log_probability)
    if len(values) != record.eligible_token_count:
        raise RuntimeConfidenceError("eligible token score evidence is incomplete")
    total = sum(values)
    _assert_close(record.sequence_log_probability, total, "sequence_log_probability")
    _assert_close(
        record.mean_token_log_probability,
        total / len(values),
        "mean_token_log_probability",
    )
    _assert_close(
        record.mean_token_negative_log_likelihood,
        -total / len(values),
        "mean_token_negative_log_likelihood",
    )
    _assert_close(
        record.minimum_token_log_probability,
        min(values),
        "minimum_token_log_probability",
    )
    _assert_close(
        record.lower_quantile_token_log_probability,
        _expected_quantile(values, 0.1),
        "lower_quantile_token_log_probability",
    )
    if record.mean_entropy is not None:
        entropy_values = [score.entropy for score in record.token_scores]
        if not record.entropy_distribution_complete or any(
            value is None or not math.isfinite(value) for value in entropy_values
        ):
            raise RuntimeConfidenceError("entropy evidence is incomplete")
        _assert_close(
            record.mean_entropy,
            sum(entropy_values) / len(entropy_values),
            "mean_entropy",
        )


def _prediction_rows(predictions_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for line in predictions_path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeConfidenceError("predictions.jsonl contains invalid JSON") from exc
        if not isinstance(row, dict):
            raise RuntimeConfidenceError("prediction evidence rows must be objects")
        required = {
            "condition_id",
            "sample_id",
            "run_id",
            "prediction_sha256",
            "prediction",
            "model_identity",
            "tokenizer_identity",
            "adapter_identity",
            "prompt_version",
            "inference_config_identity",
            "score_source",
            "score_definition",
            "instrumented_generated_token_ids",
            "baseline_generated_token_ids",
            "instrumentation_equivalence",
        }
        if not required.issubset(row):
            raise RuntimeConfidenceError("prediction evidence row is incomplete")
        key = (str(row["condition_id"]), str(row["sample_id"]))
        if key in rows:
            raise RuntimeConfidenceError("duplicate prediction sample identities")
        expected_hash = bytes_sha256((stable_json(row["prediction"]) + "\n").encode("utf-8"))
        if row["prediction_sha256"] != expected_hash:
            raise RuntimeConfidenceError("prediction content identity mismatch")
        rows[key] = row
    return rows


def verify_confidence_bundle(
    output_dir: str | Path,
    *,
    expected: ConfidenceExpectedIdentity | None = None,
    require_prediction_binding: bool = True,
) -> ConfidenceEvidenceManifest:
    root = Path(output_dir)
    manifest = ConfidenceEvidenceManifest.model_validate_json(
        (root / "confidence_manifest.json").read_text(encoding="utf-8")
    )
    for item in manifest.files:
        if not _safe_member(item.path):
            raise RuntimeConfidenceError("manifest contains an unsafe artifact path")
        path = root / item.path
        if (
            path.is_symlink()
            or not path.is_file()
            or bytes_sha256(path.read_bytes()) != item.sha256
        ):
            raise RuntimeConfidenceError(f"confidence artifact checksum mismatch: {item.path}")
        if path.stat().st_size != item.size_bytes:
            raise RuntimeConfidenceError(f"confidence artifact size mismatch: {item.path}")
    records_path = root / "confidence_records.jsonl"
    records = tuple(
        RuntimeConfidenceEvidence.model_validate_json(line)
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line
    )
    if tuple(sorted({record.context.condition_id for record in records})) != manifest.conditions:
        raise RuntimeConfidenceError("confidence condition coverage mismatch")
    if tuple(sorted({record.context.sample_id for record in records})) != manifest.sample_ids:
        raise RuntimeConfidenceError("confidence sample coverage mismatch")
    keys = [(record.context.condition_id, record.context.sample_id) for record in records]
    if len(keys) != len(set(keys)):
        raise RuntimeConfidenceError("duplicate confidence sample identities")
    run_ids = {record.context.run_id for record in records}
    if run_ids != {manifest.run_id}:
        raise RuntimeConfidenceError("confidence run identity mismatch")
    if manifest.prediction_binding and require_prediction_binding:
        if "predictions.jsonl" not in {item.path for item in manifest.files}:
            raise RuntimeConfidenceError("prediction-bound manifest is missing predictions.jsonl")
        rows = _prediction_rows(root / "predictions.jsonl")
        if set(rows) != set(keys):
            raise RuntimeConfidenceError("prediction-confidence sample coverage mismatch")
        for record in records:
            row = rows[(record.context.condition_id, record.context.sample_id)]
            context = record.context
            if row["run_id"] != context.run_id:
                raise RuntimeConfidenceError("prediction run identity mismatch")
            for field in (
                "model_identity",
                "tokenizer_identity",
                "adapter_identity",
                "prompt_version",
                "inference_config_identity",
            ):
                if row[field] != getattr(context, field):
                    raise RuntimeConfidenceError(f"prediction {field} mismatch")
            if row.get("retrieval_identity") != context.retrieval_identity:
                raise RuntimeConfidenceError("prediction retrieval identity mismatch")
            if row["score_source"] != record.score_source.value:
                raise RuntimeConfidenceError("prediction score source mismatch")
            if row["score_definition"] != record.score_definition:
                raise RuntimeConfidenceError("prediction score definition mismatch")
            if context.prediction_sha256 != row["prediction_sha256"]:
                raise RuntimeConfidenceError("prediction content identity mismatch")
            instrumented = tuple(row["instrumented_generated_token_ids"])
            baseline = tuple(row["baseline_generated_token_ids"])
            if instrumented != record.generated_token_ids:
                raise RuntimeConfidenceError("instrumented token identity mismatch")
            if record.baseline_generated_token_ids != baseline:
                raise RuntimeConfidenceError("baseline token identity mismatch")
            if row["instrumentation_equivalence"] != record.instrumentation_equivalence:
                raise RuntimeConfidenceError("instrumentation equivalence mismatch")
            if (
                expected is None or expected.require_instrumentation_equivalence
            ) and record.instrumentation_equivalence is not True:
                raise RuntimeConfidenceError("instrumentation equivalence is not verified")
            _verify_record_numerics(record)
    for record in records:
        if (
            record.score_source is RuntimeScoreSource.RAW_MODEL_LOGITS
            and not record.raw_logits_available
        ):
            raise RuntimeConfidenceError("raw-logit evidence is misclassified")
        if (
            record.score_source is RuntimeScoreSource.PROCESSED_GENERATION_SCORES
            and record.raw_logits_available
        ):
            raise RuntimeConfidenceError("processed score evidence is misclassified as raw logits")
        if not record.context.prediction_sha256 and require_prediction_binding:
            raise RuntimeConfidenceError("missing prediction content identity")
    if expected is not None:
        if expected.source_commit and manifest.source_commit != expected.source_commit:
            raise RuntimeConfidenceError("source commit does not match expected identity")
        if expected.conditions and manifest.conditions != tuple(sorted(expected.conditions)):
            raise RuntimeConfidenceError("condition identity does not match expected identity")
        if expected.sample_ids and manifest.sample_ids != tuple(sorted(expected.sample_ids)):
            raise RuntimeConfidenceError("sample identity does not match expected identity")
        runtime_manifest = json.loads((root / "runtime_manifest.json").read_text(encoding="utf-8"))
        if (
            expected.runtime_source_identity
            and runtime_manifest.get("runtime_source_identity") != expected.runtime_source_identity
        ):
            raise RuntimeConfidenceError("runtime source identity does not match expected identity")
        if (
            expected.model_revision
            and runtime_manifest.get("model_revision") != expected.model_revision
        ):
            raise RuntimeConfidenceError("model revision does not match expected identity")
        if (
            expected.generation_config_identity
            and runtime_manifest.get("generation_config_identity")
            != expected.generation_config_identity
        ):
            raise RuntimeConfidenceError(
                "generation configuration does not match expected identity"
            )
        if (
            expected.retrieval_identity
            and runtime_manifest.get("retrieval_index_identity") != expected.retrieval_identity
        ):
            raise RuntimeConfidenceError("retrieval identity does not match expected identity")
        for record in records:
            adapter = expected.adapter_identities.get(record.context.condition_id)
            if adapter and record.context.adapter_identity != adapter:
                raise RuntimeConfidenceError("adapter identity does not match expected identity")
    return manifest


def verify_confidence_archive(
    archive_path: str | Path,
    output_dir: str | Path,
    *,
    expected: ConfidenceExpectedIdentity | None = None,
    require_prediction_binding: bool = True,
) -> ConfidenceEvidenceManifest:
    """Safely extract and verify a confidence archive without following links."""

    archive = Path(archive_path)
    destination = Path(output_dir)
    if destination.is_symlink():
        raise RuntimeConfidenceError("confidence archive output directory is a symlink")
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        if any(not _safe_member(name) for name in names):
            raise RuntimeConfidenceError("confidence archive contains an unsafe member")
        if len(names) != len(set(names)):
            raise RuntimeConfidenceError("confidence archive contains duplicate members")
        if "confidence_manifest.json" not in names or "confidence_records.jsonl" not in names:
            raise RuntimeConfidenceError(
                "confidence archive is missing its required manifest or records"
            )
        for name in names:
            info = bundle.getinfo(name)
            if info.is_dir() or info.external_attr >> 16 & 0o170000 == 0o120000:
                raise RuntimeConfidenceError("confidence archive contains a link or directory")
            target = destination / name
            if target.is_symlink() or any(
                parent.is_symlink() for parent in (target.parent, *target.parent.parents)
            ):
                raise RuntimeConfidenceError("confidence archive extraction would follow a link")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bundle.read(name))
    return verify_confidence_bundle(
        destination,
        expected=expected,
        require_prediction_binding=require_prediction_binding,
    )


__all__ = [
    "ConfidenceArtifactFile",
    "ConfidenceEvidenceManifest",
    "ConfidenceExpectedIdentity",
    "RuntimeConfidenceConfig",
    "RuntimeConfidenceContext",
    "RuntimeConfidenceError",
    "RuntimeConfidenceEvidence",
    "RuntimeScoreSource",
    "RUNTIME_CONFIDENCE_CONTRACT_VERSION",
    "RUNTIME_CONFIDENCE_IMPLEMENTATION_VERSION",
    "RUNTIME_CONFIDENCE_MANIFEST_VERSION",
    "RUNTIME_SCORE_DEFINITION",
    "attach_instrumentation_equivalence",
    "collect_generation_confidence",
    "export_confidence_bundle",
    "generate_with_confidence",
    "unavailable_confidence_evidence",
    "verify_confidence_archive",
    "verify_confidence_bundle",
]
