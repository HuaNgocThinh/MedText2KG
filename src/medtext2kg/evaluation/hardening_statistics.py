"""Independent numerical checks for the R5-SCI-05C hardened evaluation.

The functions in this module intentionally do not import the project scorer or
paired-statistics implementation.  They accept plain count rows and recompute
the arithmetic independently, which makes them suitable for an audit path.
They never call a model and never read experimental evidence implicitly.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from math import comb

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class IndependentCountRow(BaseModel):
    """One sample's TP/FP/FN counts for a paired micro-F1 calculation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1)
    parent_id: str = Field(min_length=1)
    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    fn: int = Field(ge=0)
    applicable: bool = True


class IndependentBootstrapResult(BaseModel):
    """Deterministic independent verification output."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: str
    left_micro_f1: float | None
    right_micro_f1: float | None
    delta_right_minus_left: float | None
    interval95: tuple[float, float] | None
    sample_count: int = Field(ge=0)
    parent_count: int = Field(ge=0)
    resamples: int = Field(ge=0)
    seed: int
    undefined_replicates: int = Field(ge=0)
    applicable_replicates: int = Field(ge=0)
    parent_draws_sha256: str | None = None
    limitations: tuple[str, ...] = ()


class IndependentMcNemarResult(BaseModel):
    """Exact two-sided McNemar calculation from discordant cell counts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    b: int = Field(ge=0)
    c: int = Field(ge=0)
    discordant: int = Field(ge=0)
    exact_two_sided_p_value: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_discordance(self) -> "IndependentMcNemarResult":
        if self.discordant != self.b + self.c:
            raise ValueError("discordant must equal b + c")
        return self


def micro_f1(tp: int, fp: int, fn: int) -> float | None:
    """Compute F1 from aggregated support, returning None for zero support."""

    denominator = 2 * tp + fp + fn
    return (2 * tp / denominator) if denominator else None


def exact_mcnemar(b: int, c: int) -> IndependentMcNemarResult:
    """Compute the exact two-sided binomial McNemar p-value."""

    if b < 0 or c < 0:
        raise ValueError("McNemar discordant cells must be non-negative")
    discordant = b + c
    if discordant == 0:
        p_value = 1.0
    else:
        lower_tail = sum(comb(discordant, index) for index in range(min(b, c) + 1))
        p_value = min(1.0, 2.0 * lower_tail / (2.0**discordant))
    return IndependentMcNemarResult(
        b=b,
        c=c,
        discordant=discordant,
        exact_two_sided_p_value=p_value,
    )


def holm_adjust(p_values: Mapping[str, float | None]) -> dict[str, float | None]:
    """Apply Holm-Bonferroni within exactly the supplied comparison family."""

    applicable = [(key, value) for key, value in p_values.items() if value is not None]
    if any(value < 0 or value > 1 for _, value in applicable):
        raise ValueError("p-values must be between zero and one")
    ordered = sorted(applicable, key=lambda item: (item[1], item[0]))
    adjusted: dict[str, float | None] = {key: None for key in p_values}
    running = 0.0
    total = len(ordered)
    for rank, (key, value) in enumerate(ordered):
        running = max(running, min(1.0, (total - rank) * value))
        adjusted[key] = running
    return adjusted


def _validated_pair(
    left: Iterable[IndependentCountRow],
    right: Iterable[IndependentCountRow],
) -> tuple[dict[str, IndependentCountRow], dict[str, IndependentCountRow]]:
    left_map: dict[str, IndependentCountRow] = {}
    right_map: dict[str, IndependentCountRow] = {}
    for label, rows, target in (("left", left, left_map), ("right", right, right_map)):
        for row in rows:
            if not row.applicable:
                raise ValueError("independent bootstrap requires an applicable population")
            if row.sample_id in target:
                raise ValueError(f"duplicate {label} sample_id: {row.sample_id}")
            target[row.sample_id] = row
    if not left_map or set(left_map) != set(right_map):
        raise ValueError("paired rows require the same non-empty sample IDs")
    for sample_id in sorted(left_map):
        left_row = left_map[sample_id]
        right_row = right_map[sample_id]
        if left_row.parent_id != right_row.parent_id:
            raise ValueError(f"parent mismatch for sample {sample_id}")
        if left_row.tp + left_row.fn != right_row.tp + right_row.fn:
            raise ValueError(f"Gold support mismatch for sample {sample_id}")
    return left_map, right_map


def _count_arrays(
    rows: Mapping[str, IndependentCountRow], clusters: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tp: list[int] = []
    fp: list[int] = []
    fn: list[int] = []
    for parent_id in clusters:
        cluster_rows = [row for row in rows.values() if row.parent_id == parent_id]
        tp.append(sum(row.tp for row in cluster_rows))
        fp.append(sum(row.fp for row in cluster_rows))
        fn.append(sum(row.fn for row in cluster_rows))
    return (
        np.asarray(tp, dtype=np.int64),
        np.asarray(fp, dtype=np.int64),
        np.asarray(fn, dtype=np.int64),
    )


def independent_parent_bootstrap(
    left: Sequence[IndependentCountRow],
    right: Sequence[IndependentCountRow],
    *,
    confidence: float = 0.95,
    resamples: int = 10_000,
    seed: int = 42,
    minimum_usable_replicates: int = 1_000,
) -> IndependentBootstrapResult:
    """Recompute paired parent-cluster bootstrap deltas with NumPy.

    One shared draw matrix is used for both conditions.  The unit of resampling
    is the unique parent, and each replicate recomputes micro-F1 from summed
    TP/FP/FN rather than averaging sample-level F1 values.
    """

    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    if resamples <= 0 or minimum_usable_replicates <= 0:
        raise ValueError("resamples and minimum_usable_replicates must be positive")
    left_map, right_map = _validated_pair(left, right)
    parent_ids = sorted({row.parent_id for row in left_map.values()})
    left_tp, left_fp, left_fn = _count_arrays(left_map, parent_ids)
    right_tp, right_fp, right_fn = _count_arrays(right_map, parent_ids)
    left_value = micro_f1(int(left_tp.sum()), int(left_fp.sum()), int(left_fn.sum()))
    right_value = micro_f1(int(right_tp.sum()), int(right_fp.sum()), int(right_fn.sum()))
    delta = None if left_value is None or right_value is None else right_value - left_value
    if len(parent_ids) < 2:
        return IndependentBootstrapResult(
            method="parent_cluster_bootstrap_micro_f1_independent_v1",
            left_micro_f1=left_value,
            right_micro_f1=right_value,
            delta_right_minus_left=delta,
            interval95=None,
            sample_count=len(left_map),
            parent_count=len(parent_ids),
            resamples=resamples,
            seed=seed,
            undefined_replicates=0,
            applicable_replicates=0,
            limitations=("at least two independent parent clusters are required",),
        )

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(parent_ids), size=(resamples, len(parent_ids)), dtype=np.int64)
    draw_hash = hashlib.sha256(draws.tobytes()).hexdigest()
    left_tp_draw = left_tp[draws].sum(axis=1)
    left_fp_draw = left_fp[draws].sum(axis=1)
    left_fn_draw = left_fn[draws].sum(axis=1)
    right_tp_draw = right_tp[draws].sum(axis=1)
    right_fp_draw = right_fp[draws].sum(axis=1)
    right_fn_draw = right_fn[draws].sum(axis=1)
    left_denominator = 2 * left_tp_draw + left_fp_draw + left_fn_draw
    right_denominator = 2 * right_tp_draw + right_fp_draw + right_fn_draw
    usable = (left_denominator > 0) & (right_denominator > 0)
    left_f1 = 2 * left_tp_draw[usable] / left_denominator[usable]
    right_f1 = 2 * right_tp_draw[usable] / right_denominator[usable]
    deltas = right_f1 - left_f1
    minimum = max(minimum_usable_replicates, int(np.ceil(0.95 * resamples)))
    limitations: list[str] = []
    if int(deltas.size) < minimum:
        limitations.append("usable bootstrap replicates are below the declared minimum")
        interval = None
    else:
        interval_values = np.quantile(
            deltas,
            [(1.0 - confidence) / 2.0, 1.0 - (1.0 - confidence) / 2.0],
            method="linear",
        )
        interval = (float(interval_values[0]), float(interval_values[1]))
    return IndependentBootstrapResult(
        method="parent_cluster_bootstrap_micro_f1_independent_v1",
        left_micro_f1=left_value,
        right_micro_f1=right_value,
        delta_right_minus_left=delta,
        interval95=interval,
        sample_count=len(left_map),
        parent_count=len(parent_ids),
        resamples=resamples,
        seed=seed,
        undefined_replicates=resamples - int(deltas.size),
        applicable_replicates=int(deltas.size),
        parent_draws_sha256=draw_hash,
        limitations=tuple(limitations),
    )


def one_class_auroc(labels: Sequence[int], scores: Sequence[float]) -> dict[str, object]:
    """Return NOT_EVALUABLE for one-class labels instead of fabricating AUROC."""

    if len(labels) != len(scores):
        raise ValueError("labels and scores must have equal length")
    if not labels:
        return {"status": "NOT_EVALUABLE", "reason": "empty support", "value": None}
    unique = set(labels)
    if not unique <= {0, 1}:
        raise ValueError("labels must be binary 0/1")
    if len(unique) < 2:
        return {
            "status": "NOT_EVALUABLE",
            "reason": "AUROC requires both positive and negative classes",
            "value": None,
        }
    positives = [score for label, score in zip(labels, scores) if label == 1]
    negatives = [score for label, score in zip(labels, scores) if label == 0]
    wins = sum(
        1.0 if positive > negative else 0.5 if positive == negative else 0.0
        for positive in positives
        for negative in negatives
    )
    return {
        "status": "APPLICABLE",
        "reason": "both classes present",
        "value": wins / (len(positives) * len(negatives)),
    }


__all__ = [
    "IndependentBootstrapResult",
    "IndependentCountRow",
    "IndependentMcNemarResult",
    "exact_mcnemar",
    "holm_adjust",
    "independent_parent_bootstrap",
    "micro_f1",
    "one_class_auroc",
]
