"""Prepare and verify R6-05B, or validate one human's submission offline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.datasets import r6_05_pilot  # noqa: E402
from medtext2kg.datasets.r6_05_single_annotator import (  # noqa: E402
    R605_V5_OUTPUT_ROOT,
    R605SingleAnnotatorError,
    R605SingleAnnotatorSubmission,
    load_r605_single_artifact_context,
    prepare_r605_single_annotator_artifacts_v5,
    read_r605_single_annotator_status,
    validate_single_annotator_submission_bytes,
    verify_r605_single_annotator_artifacts,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare-artifact", help="publish a new immutable v5 package")
    prepare.add_argument("--output-root", type=Path, default=R605_V5_OUTPUT_ROOT)
    prepare.add_argument(
        "--parent-artifact-root", type=Path, default=r6_05_pilot.R605_V4_OUTPUT_ROOT
    )

    verify = commands.add_parser("verify-artifact", help="verify an existing v5 package")
    verify.add_argument("--artifact-root", type=Path, default=R605_V5_OUTPUT_ROOT)
    verify.add_argument(
        "--parent-artifact-root", type=Path, default=r6_05_pilot.R605_V4_OUTPUT_ROOT
    )

    validate = commands.add_parser("validate", help="validate one complete human submission")
    validate.add_argument("--submission", type=Path, required=True)
    validate.add_argument("--artifact-root", type=Path, default=R605_V5_OUTPUT_ROOT)
    validate.add_argument(
        "--parent-artifact-root", type=Path, default=r6_05_pilot.R605_V4_OUTPUT_ROOT
    )

    status = commands.add_parser("status", help="show pending R6-05B counts")
    status.add_argument("--artifact-root", type=Path, default=R605_V5_OUTPUT_ROOT)
    status.add_argument(
        "--parent-artifact-root", type=Path, default=r6_05_pilot.R605_V4_OUTPUT_ROOT
    )

    commands.add_parser("schema", help="print the strict single-annotator submission schema")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "schema":
            print(
                json.dumps(
                    R605SingleAnnotatorSubmission.model_json_schema(), indent=2, sort_keys=True
                )
            )
            return 0
        if args.command == "prepare-artifact":
            result = prepare_r605_single_annotator_artifacts_v5(
                output_root=args.output_root,
                parent_artifact_root=args.parent_artifact_root,
                repository_root=REPOSITORY_ROOT,
            )
        elif args.command == "verify-artifact":
            result = verify_r605_single_annotator_artifacts(
                args.artifact_root,
                parent_artifact_root=args.parent_artifact_root,
                repository_root=REPOSITORY_ROOT,
            )
        elif args.command == "validate":
            raw_bytes = args.submission.read_bytes()
            context = load_r605_single_artifact_context(
                args.artifact_root,
                parent_artifact_root=args.parent_artifact_root,
                repository_root=REPOSITORY_ROOT,
            )
            result = validate_single_annotator_submission_bytes(raw_bytes, context)
            print(result.model_dump_json(indent=2))
            return 0 if result.valid else 2
        else:
            result = read_r605_single_annotator_status(
                args.artifact_root,
                parent_artifact_root=args.parent_artifact_root,
                repository_root=REPOSITORY_ROOT,
            )
    except (OSError, ValueError, R605SingleAnnotatorError) as exc:
        print(f"R6-05B single-annotator intake failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
