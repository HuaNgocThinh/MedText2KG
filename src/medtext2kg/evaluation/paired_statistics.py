"""Dependency-free paired statistics for the R3-08 final comparison.

The implementation operates on already validated per-sample outcomes.  It does
not inspect a dataset, call a model, or make a causal claim.  In particular, a
zero-discordance result is reported as a ceiling effect instead of being
interpreted as evidence of superiority.
"""

from collections.abc import Iterable, Mapping, Sequence
from math import comb, erfc, exp, log, sqrt

from pydantic import BaseModel, ConfigDict, Field, model_validator

from medtext2kg.evaluation.comparison import PairedMetricName, SampleMetricOutcome

MODEL_PAIRS: tuple[tuple[str, str], ...] = (("A", "B"), ("B", "C"), ("A", "C"))
Z_95 = 1.959963984540054


class PairedStatisticsError(ValueError):
    """Paired outcomes cannot be compared safely."""


class ContingencyMatrix(BaseModel):
    """The four paired correctness cells and McNemar discordant cells.

    ``b`` counts samples correct for the left model and wrong for the right
    model. ``c`` counts samples wrong for the left model and correct for the
    right model.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: PairedMetricName
    left_model: str = Field(min_length=1)
    right_model: str = Field(min_length=1)
    n: int = Field(gt=0)
    both_correct: int = Field(ge=0)
    b: int = Field(ge=0)
    c: int = Field(ge=0)
    both_wrong: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_cells(self) -> "ContingencyMatrix":
        if self.both_correct + self.b + self.c + self.both_wrong != self.n:
            raise ValueError("contingency cells must sum to n")
        if self.left_model == self.right_model:
            raise ValueError("paired models must be distinct")
        return self

    @property
    def left_accuracy(self) -> float:
        return (self.both_correct + self.b) / self.n

    @property
    def right_accuracy(self) -> float:
        return (self.both_correct + self.c) / self.n

    @property
    def discordant_pairs(self) -> int:
        return self.b + self.c


class PairedMetricStatistics(BaseModel):
    """McNemar results, effect sizes, intervals, and interpretation guard."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: PairedMetricName
    left_model: str = Field(min_length=1)
    right_model: str = Field(min_length=1)
    contingency: ContingencyMatrix
    exact_two_sided_p_value: float = Field(ge=0, le=1)
    continuity_corrected_chi_square: float = Field(ge=0)
    continuity_corrected_p_value: float = Field(ge=0, le=1)
    odds_ratio: float | None = Field(default=None, gt=0)
    odds_ratio_ci95: tuple[float, float] | None = None
    accuracy_left: float = Field(ge=0, le=1)
    accuracy_right: float = Field(ge=0, le=1)
    accuracy_delta_right_minus_left: float = Field(ge=-1, le=1)
    accuracy_delta_ci95: tuple[float, float] | None = None
    log_odds_ratio: float | None = None
    effect_size: float | None = None
    ceiling_effect: bool
    interpretation: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_consistency(self) -> "PairedMetricStatistics":
        if self.contingency.metric != self.metric:
            raise ValueError("contingency metric differs from result metric")
        if (self.contingency.left_model, self.contingency.right_model) != (
            self.left_model,
            self.right_model,
        ):
            raise ValueError("contingency model labels differ from result labels")
        if self.ceiling_effect != (self.contingency.discordant_pairs == 0):
            raise ValueError("ceiling_effect must match discordant pair count")
        return self


def exact_mcnemar_p_value(*, b: int, c: int) -> float:
    """Return the exact two-sided binomial McNemar p-value."""

    _validate_discordance(b, c)
    discordant = b + c
    if discordant == 0:
        return 1.0
    tail = min(b, c)
    probability = sum(comb(discordant, value) for value in range(tail + 1))
    return min(1.0, 2.0 * probability / (2**discordant))


def continuity_corrected_mcnemar(*, b: int, c: int) -> tuple[float, float]:
    """Return Edwards continuity-corrected chi-square and its 1-df p-value."""

    _validate_discordance(b, c)
    discordant = b + c
    if discordant == 0:
        return 0.0, 1.0
    statistic = max(0.0, (abs(b - c) - 1.0) ** 2 / discordant)
    # A one-degree-of-freedom chi-square survival function is erfc(sqrt(x/2)).
    p_value = erfc(sqrt(statistic / 2.0))
    return statistic, min(1.0, max(0.0, p_value))


def build_contingency_matrix(
    left: Iterable[SampleMetricOutcome],
    right: Iterable[SampleMetricOutcome],
    *,
    left_model: str,
    right_model: str,
    metric: PairedMetricName = "semantic_exact_match",
) -> ContingencyMatrix:
    """Build one deterministic paired contingency matrix by sample ID."""

    left_rows = _unique_outcomes(left, label=left_model)
    right_rows = _unique_outcomes(right, label=right_model)
    if set(left_rows) != set(right_rows):
        raise PairedStatisticsError("paired outcomes must contain exactly the same sample IDs")
    if not left_rows:
        raise PairedStatisticsError("at least one paired outcome is required")
    both_correct = b = c = both_wrong = 0
    for sample_id in sorted(left_rows):
        left_value = left_rows[sample_id].value(metric)
        right_value = right_rows[sample_id].value(metric)
        if left_value and right_value:
            both_correct += 1
        elif left_value:
            b += 1
        elif right_value:
            c += 1
        else:
            both_wrong += 1
    return ContingencyMatrix(
        metric=metric,
        left_model=left_model,
        right_model=right_model,
        n=len(left_rows),
        both_correct=both_correct,
        b=b,
        c=c,
        both_wrong=both_wrong,
    )


def compute_paired_statistics(matrix: ContingencyMatrix) -> PairedMetricStatistics:
    """Compute exact/chi-square tests and paired effect-size intervals."""

    exact_p = exact_mcnemar_p_value(b=matrix.b, c=matrix.c)
    chi_square, chi_square_p = continuity_corrected_mcnemar(b=matrix.b, c=matrix.c)
    left_accuracy = matrix.left_accuracy
    right_accuracy = matrix.right_accuracy
    delta = right_accuracy - left_accuracy
    discordant = matrix.discordant_pairs
    ceiling = discordant == 0

    if ceiling:
        odds_ratio = None
        odds_ratio_ci = None
        log_odds_ratio = None
        delta_ci = (0.0, 0.0)
        interpretation = (
            "No discordant pairs (b=c=0); this is a ceiling/equivalence observation, "
            "not evidence of superiority."
        )
    else:
        # Use the ordinary matched odds ratio when both discordant cells are
        # observed. Haldane-Anscombe correction keeps it finite when one cell
        # is zero.
        corrected_b = matrix.b if matrix.b else 0.5
        corrected_c = matrix.c if matrix.c else 0.5
        log_odds_ratio = log(corrected_b / corrected_c)
        odds_ratio = exp(log_odds_ratio)
        odds_se = sqrt(1.0 / corrected_b + 1.0 / corrected_c)
        odds_margin = Z_95 * odds_se
        odds_ratio_ci = (
            exp(log_odds_ratio - odds_margin),
            exp(log_odds_ratio + odds_margin),
        )
        variance = discordant / (matrix.n**2) - ((matrix.c - matrix.b) ** 2) / (matrix.n**3)
        delta_margin = Z_95 * sqrt(max(0.0, variance))
        delta_ci = (
            max(-1.0, delta - delta_margin),
            min(1.0, delta + delta_margin),
        )
        interpretation = (
            f"{matrix.right_model} has {matrix.c} right-only correct pairs versus "
            f"{matrix.left_model} with {matrix.b}; intervals are descriptive, not causal."
        )

    return PairedMetricStatistics(
        metric=matrix.metric,
        left_model=matrix.left_model,
        right_model=matrix.right_model,
        contingency=matrix,
        exact_two_sided_p_value=exact_p,
        continuity_corrected_chi_square=chi_square,
        continuity_corrected_p_value=chi_square_p,
        odds_ratio=odds_ratio,
        odds_ratio_ci95=odds_ratio_ci,
        accuracy_left=left_accuracy,
        accuracy_right=right_accuracy,
        accuracy_delta_right_minus_left=delta,
        accuracy_delta_ci95=delta_ci,
        log_odds_ratio=log_odds_ratio,
        effect_size=delta,
        ceiling_effect=ceiling,
        interpretation=interpretation,
    )


def compute_all_paired_statistics(
    outcomes_by_model: Mapping[str, Iterable[SampleMetricOutcome]],
    *,
    metrics: Sequence[PairedMetricName] = (
        "parse_success",
        "ontology_valid",
        "entity_exact_match",
        "relation_exact_match",
        "semantic_exact_match",
    ),
) -> list[PairedMetricStatistics]:
    """Compute A/B, B/C, and A/C statistics in frozen order."""

    if set(outcomes_by_model) != {"A", "B", "C"}:
        raise PairedStatisticsError("paired analysis requires exactly models A, B, and C")
    rows = {label: tuple(outcomes_by_model[label]) for label in ("A", "B", "C")}
    results: list[PairedMetricStatistics] = []
    for left_model, right_model in MODEL_PAIRS:
        for metric in metrics:
            matrix = build_contingency_matrix(
                rows[left_model],
                rows[right_model],
                left_model=left_model,
                right_model=right_model,
                metric=metric,
            )
            results.append(compute_paired_statistics(matrix))
    return results


def _unique_outcomes(
    outcomes: Iterable[SampleMetricOutcome], *, label: str
) -> dict[str, SampleMetricOutcome]:
    rows: dict[str, SampleMetricOutcome] = {}
    for outcome in outcomes:
        if outcome.sample_id in rows:
            raise PairedStatisticsError(f"Duplicate {label} sample ID: {outcome.sample_id!r}")
        rows[outcome.sample_id] = outcome
    return rows


def _validate_discordance(b: int, c: int) -> None:
    if b < 0 or c < 0:
        raise ValueError("McNemar discordant counts cannot be negative")


def paired_cluster_bootstrap_ci95(
    left: Sequence[object],
    right: Sequence[object],
    *,
    parent_ids: Mapping[str, str],
    metric: str = "semantic_exact_match",
    resamples: int = 10_000,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Return the protocol's parent-cluster bootstrap interval.

    The implementation lives with the R5 scoring engine; this lazy facade
    keeps the historical paired-statistics module import-safe and exposes the
    new cluster-aware method without changing its frozen McNemar semantics.
    """

    from medtext2kg.evaluation.scoring import cluster_bootstrap_delta_ci95

    return cluster_bootstrap_delta_ci95(
        left,
        right,
        parent_ids=parent_ids,
        metric=metric,
        resamples=resamples,
        seed=seed,
    )


__all__ = [
    "ContingencyMatrix",
    "MODEL_PAIRS",
    "PairedMetricStatistics",
    "PairedStatisticsError",
    "build_contingency_matrix",
    "compute_all_paired_statistics",
    "compute_paired_statistics",
    "continuity_corrected_mcnemar",
    "exact_mcnemar_p_value",
    "paired_cluster_bootstrap_ci95",
]
