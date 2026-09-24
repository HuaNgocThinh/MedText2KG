"""Prepare a canonical JSONL dataset from a registered deterministic adapter."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

# Make direct execution from a source checkout work before an editable install.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.datasets.adapters.base import DatasetRowError  # noqa: E402
from medtext2kg.datasets.loader import load_dataset_jsonl, write_dataset_jsonl  # noqa: E402
from medtext2kg.datasets.registry import (  # noqa: E402
    DatasetAdapterNotFoundError,
    registry,
)


def positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="Registered dataset adapter name.")
    parser.add_argument("--input", required=True, type=Path, help="Immutable source dataset path.")
    parser.add_argument("--output", required=True, type=Path, help="Canonical JSONL output path.")
    parser.add_argument(
        "--limit",
        type=positive_integer,
        help="Process at most this many source rows for a smoke test.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    input_path = args.input.resolve()
    output_path = args.output.resolve()
    if input_path == output_path:
        print("Input and output paths must differ; the raw dataset is immutable.", file=sys.stderr)
        return 2

    try:
        adapter = registry.get(args.adapter)
    except DatasetAdapterNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    row_errors: list[DatasetRowError] = []
    samples = adapter.load(args.input, limit=args.limit, on_error=row_errors.append)
    try:
        valid_rows = write_dataset_jsonl(samples, args.output)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"Dataset preparation failed: {exc}", file=sys.stderr)
        return 1

    for error in row_errors:
        print(str(error), file=sys.stderr)

    healthy_rows = 0
    disease_rows = 0
    for sample in load_dataset_jsonl(args.output):
        if str(sample.source_metadata["diagnosis_label"]).casefold() == "healthy":
            healthy_rows += 1
        else:
            disease_rows += 1

    statistics = {
        "total_rows": valid_rows + len(row_errors),
        "valid_rows": valid_rows,
        "invalid_rows": len(row_errors),
        "healthy_rows": healthy_rows,
        "disease_rows": disease_rows,
        "output_path": str(args.output),
    }
    print(json.dumps(statistics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
