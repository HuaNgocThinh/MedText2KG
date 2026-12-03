#!/usr/bin/env python3
"""Run the offline R5-05 hermetic integration workflow.

This entry point never grants scientific authority. A scientific plan must be
validated by a separately trusted approval anchor, and Track A executes only
hermetic synthetic plans.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.evaluation.acceptance import (  # noqa: E402
    AcceptanceFailure,
    AcceptanceMode,
    execute_acceptance,
    load_acceptance_plan,
)
from medtext2kg.evaluation.authorization import (
    register_authorized_dataset,
    register_authorized_prediction,
    unregister_authorized_dataset,
    unregister_authorized_prediction,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--trusted-approval-anchor",
        default=None,
        help="Externally supplied approval-record SHA-256; never read from the plan itself.",
    )
    parser.add_argument(
        "--trusted-plan-identity",
        default=None,
        help="Independent SHA-256 identity of the canonical acceptance plan.",
    )
    parser.add_argument(
        "--trusted-approval-record",
        type=Path,
        default=None,
        help="Separately trusted owner approval record; its raw bytes are verified.",
    )
    parser.add_argument(
        "--authorize-synthetic-fixtures",
        action="store_true",
        help="Register only the explicitly synthetic input paths for this child process.",
    )
    parser.add_argument(
        "--regression-evidence",
        type=Path,
        default=None,
        help="Optional sanitized JSON regression evidence; never treated as authenticated.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        plan = load_acceptance_plan(args.plan)
    except AcceptanceFailure as exc:
        print(exc.code, file=sys.stderr)
        return 2
    registered = False
    if args.authorize_synthetic_fixtures:
        if (
            plan.mode is not AcceptanceMode.HERMETIC
            or not plan.synthetic_fixture
            or not plan.dataset_id.casefold().startswith("synthetic")
        ):
            print("SYNTHETIC_AUTHORIZATION_REQUIRES_HERMETIC_FIXTURE", file=sys.stderr)
            return 2
        register_authorized_dataset(
            args.gold,
            dataset_id=plan.dataset_id,
            dataset_version=plan.dataset_version,
            eligibility=plan.eligibility,
        )
        register_authorized_prediction(
            args.predictions,
            dataset_id=plan.dataset_id,
            eligibility=plan.eligibility,
        )
        registered = True
    try:
        result = execute_acceptance(
            plan,
            gold_path=args.gold,
            prediction_path=args.predictions,
            output_dir=args.output_dir,
            trusted_approval_anchor=args.trusted_approval_anchor,
            trusted_plan_identity=args.trusted_plan_identity,
            trusted_approval_record_path=args.trusted_approval_record,
            regression_evidence_path=args.regression_evidence,
        )
    finally:
        if registered:
            unregister_authorized_dataset(args.gold)
            unregister_authorized_prediction(args.predictions)
    print(result.model_dump_json(indent=2))
    if result.mode is AcceptanceMode.SCIENTIFIC or result.status.value != "completed":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
