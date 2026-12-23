"""Transparent, CPU-only planning calculations for the R6-04 protocol.

These calculations are planning scenarios, not observed effects or an
authorization to collect data.  The owner must approve the estimand, smallest
effect of interest, correlation and attrition assumptions before use.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any


def calculate_paired_sample_size(
    *,
    standardized_effect: float,
    alpha: float = 0.05,
    power: float = 0.80,
    cluster_size: int = 2,
    intracluster_correlation: float = 0.05,
    attrition: float = 0.10,
) -> dict[str, Any]:
    """Calculate a conservative paired-mean planning size with cluster inflation.

    The unclustered approximation is ``((z_(1-alpha/2) + z_power) / d)^2``.
    ``d`` is a proposed standardized paired difference, not a measured project
    effect.  The design effect and attrition inflation are explicit so an owner
    can replace assumptions without hidden constants.
    """

    if not 0 < standardized_effect:
        raise ValueError("standardized_effect must be greater than zero")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    if not 0 < power < 1:
        raise ValueError("power must be between zero and one")
    if cluster_size < 1:
        raise ValueError("cluster_size must be at least one")
    if not 0 <= intracluster_correlation <= 1:
        raise ValueError("intracluster_correlation must be between zero and one")
    if not 0 <= attrition < 1:
        raise ValueError("attrition must be in [0, 1)")

    normal = NormalDist()
    z_alpha = normal.inv_cdf(1 - alpha / 2)
    z_power = normal.inv_cdf(power)
    unclustered = math.ceil(((z_alpha + z_power) / standardized_effect) ** 2)
    design_effect = 1 + (cluster_size - 1) * intracluster_correlation
    clustered = math.ceil(unclustered * design_effect)
    attrition_adjusted = math.ceil(clustered / (1 - attrition))
    return {
        "status": "PROPOSED_PENDING_OWNER_APPROVAL",
        "standardized_effect": standardized_effect,
        "alpha": alpha,
        "power": power,
        "cluster_size": cluster_size,
        "intracluster_correlation": intracluster_correlation,
        "attrition": attrition,
        "z_alpha_two_sided": z_alpha,
        "z_power": z_power,
        "unclustered_pairs": unclustered,
        "design_effect": design_effect,
        "cluster_adjusted_pairs": clustered,
        "attrition_adjusted_pairs": attrition_adjusted,
        "formula": (
            "ceil(ceil(((z_alpha + z_power) / d)^2) * "
            "(1 + (m - 1) * ICC) / (1 - attrition))"
        ),
    }


def default_sensitivity_proposal() -> dict[str, Any]:
    """Return owner-review scenarios spanning small, moderate and larger effects."""

    effects = (0.20, 0.30, 0.40)
    return {
        "proposal_status": "PROPOSED_PENDING_OWNER_APPROVAL",
        "endpoint_family": (
            "paired descriptive primary endpoint; exact endpoint remains owner decision"
        ),
        "scenarios": [
            calculate_paired_sample_size(
                standardized_effect=effect,
                alpha=0.05,
                power=0.80,
                cluster_size=2,
                intracluster_correlation=0.05,
                attrition=0.10,
            )
            for effect in effects
        ],
        "assumptions": {
            "alpha": 0.05,
            "power": 0.80,
            "cluster_size": 2,
            "intracluster_correlation": 0.05,
            "attrition": 0.10,
            "calculation_software": "Python statistics.NormalDist and math; CPU-only",
        },
    }
