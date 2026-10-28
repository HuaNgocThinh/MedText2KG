"""Reference tests for dependency-free R3-08 paired statistics."""

import pytest

from medtext2kg.evaluation.comparison import SampleMetricOutcome
from medtext2kg.evaluation.paired_statistics import (
    PairedStatisticsError,
    build_contingency_matrix,
    compute_all_paired_statistics,
    compute_paired_statistics,
    continuity_corrected_mcnemar,
    exact_mcnemar_p_value,
)


def outcome(sample_id: str, correct: bool) -> SampleMetricOutcome:
    return SampleMetricOutcome(
        sample_id=sample_id,
        generation_success=correct,
        parse_success=correct,
        ontology_valid=correct,
        entity_exact_match=correct,
        relation_exact_match=correct,
        semantic_exact_match=correct,
    )


def test_contingency_matrix_and_exact_mcnemar_reference_values():
    left = [
        outcome("both", True),
        outcome("b", True),
        outcome("c1", False),
        outcome("c2", False),
        outcome("c3", False),
        outcome("wrong", False),
    ]
    right = [
        outcome("both", True),
        outcome("b", False),
        outcome("c1", True),
        outcome("c2", True),
        outcome("c3", True),
        outcome("wrong", False),
    ]

    matrix = build_contingency_matrix(
        left,
        right,
        left_model="A",
        right_model="B",
        metric="semantic_exact_match",
    )

    assert matrix.n == 6
    assert (matrix.both_correct, matrix.b, matrix.c, matrix.both_wrong) == (1, 1, 3, 1)
    assert matrix.discordant_pairs == 4
    assert exact_mcnemar_p_value(b=1, c=3) == pytest.approx(0.625)
    statistic, p_value = continuity_corrected_mcnemar(b=1, c=3)
    assert statistic == pytest.approx(0.25)
    assert p_value == pytest.approx(0.6170750774519738)


def test_statistics_include_odds_ratio_effect_and_confidence_intervals():
    matrix = build_contingency_matrix(
        [
            outcome("1", True),
            outcome("2", True),
            outcome("3", True),
            outcome("4", True),
            outcome("5", False),
            outcome("6", False),
        ],
        [
            outcome("1", False),
            outcome("2", False),
            outcome("3", True),
            outcome("4", True),
            outcome("5", True),
            outcome("6", False),
        ],
        left_model="A",
        right_model="C",
        metric="semantic_exact_match",
    )
    result = compute_paired_statistics(matrix)

    assert result.ceiling_effect is False
    assert result.odds_ratio == pytest.approx(2.0)
    assert result.odds_ratio_ci95 is not None
    assert result.accuracy_delta_right_minus_left == pytest.approx(-1 / 6)
    assert result.accuracy_delta_ci95 is not None
    assert result.effect_size == pytest.approx(-1 / 6)


def test_zero_discordance_is_explicit_ceiling_effect():
    matrix = build_contingency_matrix(
        [outcome("1", True), outcome("2", False)],
        [outcome("1", True), outcome("2", False)],
        left_model="A",
        right_model="B",
    )
    result = compute_paired_statistics(matrix)

    assert result.ceiling_effect is True
    assert result.exact_two_sided_p_value == 1.0
    assert result.odds_ratio is None
    assert "ceiling" in result.interpretation


def test_all_frozen_model_pairs_and_metrics_are_generated_in_order():
    rows = [outcome("1", True), outcome("2", False)]
    results = compute_all_paired_statistics({"A": rows, "B": rows, "C": rows})

    assert len(results) == 15
    assert [(item.left_model, item.right_model) for item in results[::5]] == [
        ("A", "B"),
        ("B", "C"),
        ("A", "C"),
    ]
    assert [item.metric for item in results[:5]] == [
        "parse_success",
        "ontology_valid",
        "entity_exact_match",
        "relation_exact_match",
        "semantic_exact_match",
    ]


def test_paired_statistics_reject_duplicate_or_misaligned_ids():
    with pytest.raises(PairedStatisticsError, match="Duplicate"):
        build_contingency_matrix(
            [outcome("duplicate", True), outcome("duplicate", False)],
            [outcome("duplicate", True)],
            left_model="A",
            right_model="B",
        )
    with pytest.raises(PairedStatisticsError, match="same sample IDs"):
        build_contingency_matrix(
            [outcome("left", True)],
            [outcome("right", True)],
            left_model="A",
            right_model="B",
        )
