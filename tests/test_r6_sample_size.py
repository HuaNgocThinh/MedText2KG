"""Hermetic tests for the R6-04 transparent planning calculation."""

from __future__ import annotations

import pytest

from medtext2kg.evaluation.r6_sample_size import (
    calculate_paired_sample_size,
    default_sensitivity_proposal,
)

pytestmark = pytest.mark.hermetic


def test_sample_size_is_explicit_and_monotonic_in_effect_sensitivity():
    smaller = calculate_paired_sample_size(standardized_effect=0.20)
    moderate = calculate_paired_sample_size(standardized_effect=0.30)

    assert smaller["status"] == "PROPOSED_PENDING_OWNER_APPROVAL"
    assert smaller["attrition_adjusted_pairs"] > moderate["attrition_adjusted_pairs"]
    assert smaller["design_effect"] == pytest.approx(1.05)


def test_sample_size_rejects_invalid_assumptions():
    with pytest.raises(ValueError, match="standardized_effect"):
        calculate_paired_sample_size(standardized_effect=0)
    with pytest.raises(ValueError, match="intracluster_correlation"):
        calculate_paired_sample_size(standardized_effect=0.3, intracluster_correlation=1.1)


def test_default_proposal_is_pending_approval_and_has_three_scenarios():
    proposal = default_sensitivity_proposal()

    assert proposal["proposal_status"] == "PROPOSED_PENDING_OWNER_APPROVAL"
    assert len(proposal["scenarios"]) == 3
    assert all(
        item["status"] == "PROPOSED_PENDING_OWNER_APPROVAL"
        for item in proposal["scenarios"]
    )
