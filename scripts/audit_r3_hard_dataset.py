"""Audit an R3 hard dataset without opening a sealed test source by default."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.benchmark.dataset_builder import (  # noqa: E402
    R3SealedTestAccessError,
    atomic_write_bytes,
    authorize_source_split,
)
from medtext2kg.benchmark.leakage import (  # noqa: E402
    AuditIssue,
    audit_json_bytes,
    load_and_audit_r3_dataset,
)
from medtext2kg.ontology.r3_schema import load_r3_ontology  # noqa: E402
from medtext2kg.validation.ontology_validator import OntologyValidator  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-test", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        # This guard must precede every operation on args.input.
        authorize_source_split(args.split, allow_test=args.allow_test)
        report = load_and_audit_r3_dataset(
            args.input,
            OntologyValidator(load_r3_ontology()),
        )
        unexpected_splits = sorted(set(report.split_counts) - {args.split})
        if unexpected_splits:
            split_issue = AuditIssue(
                code="UNEXPECTED_SPLIT",
                message=(
                    f"Audit expected split {args.split!r}, found additional splits "
                    f"{unexpected_splits}"
                ),
            )
            report = report.model_copy(
                update={
                    "valid": False,
                    "issues": tuple(
                        sorted(
                            (*report.issues, split_issue),
                            key=lambda item: (item.code, item.sample_ids, item.message),
                        )
                    ),
                }
            )
        payload = audit_json_bytes(report)
        if args.output is not None:
            atomic_write_bytes(args.output, payload, overwrite=args.overwrite)
    except (
        FileExistsError,
        OSError,
        UnicodeError,
        ValueError,
        R3SealedTestAccessError,
    ) as exc:
        print(f"R3 hard dataset audit failed: {exc}", file=sys.stderr)
        return 1

    sys.stdout.buffer.write(payload)
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
