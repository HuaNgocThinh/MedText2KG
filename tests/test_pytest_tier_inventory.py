"""Synthetic checks for deterministic pytest tier ownership inventory."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from pytest_tier_inventory import classify_item  # noqa: E402


def _item(markers: tuple[str, ...] = (), fixtures: tuple[str, ...] = ()):
    return SimpleNamespace(
        nodeid="synthetic::test",
        fixturenames=list(fixtures),
        iter_markers=lambda: [SimpleNamespace(name=name) for name in markers],
    )


def test_unmarked_test_is_explicitly_accounted_as_implicit_hermetic():
    result = classify_item(_item())
    assert result["implicit_hermetic"] is True
    assert result["selected_tiers"] == ["hermetic"]
    assert result["issues"] == []


def test_artifact_and_integration_ownership_is_not_misclassified_as_hermetic():
    result = classify_item(_item(("artifact", "integration"), ("r5_live",)))
    assert result["selected_tiers"] == ["integration"]
    assert "hermetic" not in result["selected_tiers"]
    assert result["service_fixtures"] == ["r5_live"]


def test_sealed_ownership_requires_the_sealed_tier():
    result = classify_item(_item(("sealed",)))
    assert result["selected_tiers"] == ["sealed_final_evaluation"]
    assert result["requires_sealed_authorization"] is True


def test_explicit_hermetic_artifact_overlap_is_reported():
    result = classify_item(_item(("hermetic", "artifact")))
    assert result["issues"] == ["artifact test is also explicitly marked hermetic"]
