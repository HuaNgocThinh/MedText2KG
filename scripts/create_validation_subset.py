"""Copy the exact first canonical validation records for deterministic evaluation."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.student.kd_inference import write_validation_subset  # noqa: E402

DEFAULT_INPUT = Path("data/processed/disease_diagnosis/validation.jsonl")
DEFAULT_OUTPUT = Path("/kaggle/working/r2_07_validation5.jsonl")


def positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=positive_integer, default=5)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        sample_ids = write_validation_subset(args.input, args.output, limit=args.limit)
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"Validation subset creation failed: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {"records": len(sample_ids), "sample_ids": sample_ids, "output": str(args.output)},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
