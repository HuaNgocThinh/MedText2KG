"""Validate initial R6-05 submissions and create a separate adjudication handoff."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.datasets.r6_05_annotation_intake import (  # noqa: E402
    R605_DEFAULT_HANDOFF_ROOT,
    R605InitialSubmission,
    R605IntakeError,
    R605IntakeRejected,
    load_r605_artifact_context,
    prepare_adjudication_handoff,
    read_intake_status,
    validate_submission_bytes,
    verify_adjudication_handoff,
)
from medtext2kg.datasets.r6_05_pilot import R605_V3_OUTPUT_ROOT  # noqa: E402

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="validate one initial submission")
    validate.add_argument("--submission", type=Path, required=True)
    validate.add_argument("--artifact-root", type=Path, default=R605_V3_OUTPUT_ROOT)

    prepare = commands.add_parser(
        "prepare-handoff",
        help="preserve two valid initial submissions in an external adjudication package",
    )
    prepare.add_argument("--submission-a", type=Path, required=True)
    prepare.add_argument("--submission-b", type=Path, required=True)
    prepare.add_argument("--artifact-root", type=Path, default=R605_V3_OUTPUT_ROOT)
    prepare.add_argument("--output-root", type=Path, default=R605_DEFAULT_HANDOFF_ROOT)

    verify = commands.add_parser("verify-handoff", help="verify an existing handoff package")
    verify.add_argument("--handoff-root", type=Path, required=True)
    verify.add_argument("--artifact-root", type=Path, default=R605_V3_OUTPUT_ROOT)

    status = commands.add_parser("status", help="show current intake counts")
    status.add_argument("--handoff-root", type=Path, default=R605_DEFAULT_HANDOFF_ROOT)
    status.add_argument("--artifact-root", type=Path, default=R605_V3_OUTPUT_ROOT)

    commands.add_parser("schema", help="print the strict initial submission JSON schema")
    return parser.parse_args(argv)


def _read_submission(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise R605IntakeError(f"could not read submission {path}: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "schema":
            print(json.dumps(R605InitialSubmission.model_json_schema(), indent=2, sort_keys=True))
            return 0
        if args.command == "status":
            if not args.handoff_root.exists():
                result = read_intake_status(
                    args.handoff_root,
                    repository_root=REPOSITORY_ROOT,
                )
            else:
                context = load_r605_artifact_context(
                    args.artifact_root,
                    repository_root=REPOSITORY_ROOT,
                )
                result = read_intake_status(
                    args.handoff_root,
                    repository_root=REPOSITORY_ROOT,
                    context=context,
                )
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0

        context = load_r605_artifact_context(
            args.artifact_root,
            repository_root=REPOSITORY_ROOT,
        )
        if args.command == "validate":
            report = validate_submission_bytes(_read_submission(args.submission), context)
            print(report.model_dump_json(indent=2))
            return 0 if report.valid else 2
        if args.command == "prepare-handoff":
            result = prepare_adjudication_handoff(
                _read_submission(args.submission_a),
                _read_submission(args.submission_b),
                output_root=args.output_root,
                repository_root=REPOSITORY_ROOT,
                context=context,
            )
        else:
            result = verify_adjudication_handoff(
                args.handoff_root,
                repository_root=REPOSITORY_ROOT,
                context=context,
            )
    except R605IntakeRejected as exc:
        print(
            json.dumps(
                {
                    "valid": False,
                    "message": str(exc),
                    "submission_reports": [
                        report.model_dump(mode="json") for report in exc.reports
                    ],
                    "handoff_created": False,
                },
                indent=2,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2
    except (OSError, ValueError, R605IntakeError) as exc:
        print(f"R6-05 annotation intake failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
