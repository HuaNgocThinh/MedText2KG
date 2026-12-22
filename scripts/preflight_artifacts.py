#!/usr/bin/env python3
"""Validate the tracked artifact contract without downloading or rebuilding data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.artifact_contract import (  # noqa: E402
    ArtifactContractError,
    load_artifact_contract,
    preflight_artifacts,
)

DEFAULT_CONTRACT = Path("configs/artifacts/r5_artifact_contract_v1.yaml")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--tier",
        required=True,
        help="Acceptance tier to verify (for example hermetic or artifact_backed).",
    )
    parser.add_argument(
        "--allow-sealed-test",
        action="store_true",
        help="Authorize read-only inspection of sealed test artifacts.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        contract = load_artifact_contract(args.contract)
        result = preflight_artifacts(
            contract,
            root=args.root,
            allow_sealed_test=args.allow_sealed_test,
            tier_id=args.tier,
        )
    except ArtifactContractError as exc:
        payload = {
            "valid": False,
            "error_code": "CONTRACT_INVALID",
            "errors": [str(exc)],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 2

    print(result.model_dump_json(indent=2))
    if result.valid:
        return 0
    if any("sealed artifact requires" in error for error in result.errors):
        return 4
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
