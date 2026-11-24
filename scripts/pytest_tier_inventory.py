#!/usr/bin/env python3
"""Collect a deterministic ownership inventory for the documented pytest tiers."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import pytest

CORE_MARKERS = frozenset({"hermetic", "artifact", "sealed", "integration"})
SERVICE_FIXTURES = frozenset({"r5_live", "r5_other_live"})


def classify_item(item: Any) -> dict[str, Any]:
    """Classify one collected pytest item without executing it."""
    markers = sorted({marker.name for marker in item.iter_markers()})
    core = set(markers).intersection(CORE_MARKERS)
    fixtures = sorted(set(getattr(item, "fixturenames", ())))
    service_fixtures = sorted(set(fixtures).intersection(SERVICE_FIXTURES))
    if service_fixtures:
        core.add("integration")
    implicit_hermetic = not core
    if implicit_hermetic:
        core.add("hermetic")

    selected: list[str] = []
    if "integration" in core:
        selected.append("integration")
    if "sealed" in core:
        selected.append("sealed_final_evaluation")
    elif "artifact" in core and "integration" not in core:
        selected.append("artifact_backed")
    elif "integration" not in core:
        selected.append("hermetic")

    issues: list[str] = []
    if "artifact" in core and "hermetic" in markers:
        issues.append("artifact test is also explicitly marked hermetic")
    if "sealed" in core and "hermetic" in markers:
        issues.append("sealed test is also explicitly marked hermetic")
    if not selected:
        issues.append("test is not selected by any documented tier")

    return {
        "nodeid": str(item.nodeid),
        "markers": markers,
        "fixtures": fixtures,
        "service_fixtures": service_fixtures,
        "ownership": sorted(core),
        "implicit_hermetic": implicit_hermetic,
        "selected_tiers": selected,
        "requires_sealed_authorization": "sealed" in core,
        "issues": issues,
    }


class _InventoryPlugin:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def pytest_collection_modifyitems(self, items: list[Any]) -> None:
        self.items = [classify_item(item) for item in items]


def collect_inventory(paths: Sequence[str]) -> dict[str, Any]:
    """Run pytest collection only and return tier ownership evidence."""
    plugin = _InventoryPlugin()
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
        exit_code = pytest.main(["--collect-only", "-q", *paths], plugins=[plugin])
    items = sorted(plugin.items, key=lambda item: item["nodeid"])
    issues = [
        {"nodeid": item["nodeid"], "issue": issue} for item in items for issue in item["issues"]
    ]
    counts = {
        tier: sum(tier in item["selected_tiers"] for item in items)
        for tier in ("hermetic", "artifact_backed", "sealed_final_evaluation", "integration")
    }
    return {
        "collection_exit_code": int(exit_code),
        "test_count": len(items),
        "tier_counts": counts,
        "unowned_or_invalid": issues,
        "collection_output": captured.getvalue().strip(),
        "tests": items,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", default=["tests"])
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload = collect_inventory(args.paths)
    rendered = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        sys.stdout.write(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    return 0 if payload["collection_exit_code"] == 0 and not payload["unowned_or_invalid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
