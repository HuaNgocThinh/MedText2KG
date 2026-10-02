"""Evaluate R2-06 Student predictions against validation Gold only."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.datasets.loader import load_dataset_jsonl  # noqa: E402
from medtext2kg.student.evaluation import (  # noqa: E402
    evaluate_validation_predictions,
    load_predictions_jsonl,
)
from medtext2kg.student.io import atomic_write_json  # noqa: E402

DEFAULT_PREDICTIONS = Path("data/student/experiments/r2_06/zero_shot_validation_predictions.jsonl")
DEFAULT_DATASET = Path("data/processed/disease_diagnosis/validation.jsonl")
DEFAULT_OUTPUT = Path("data/student/experiments/r2_06/zero_shot_validation_metrics.json")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--split", choices=("validation",), default="validation")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        metrics = evaluate_validation_predictions(
            load_predictions_jsonl(args.predictions),
            load_dataset_jsonl(args.dataset),
        )
        atomic_write_json(args.output, metrics)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"Student evaluation failed: {exc}", file=sys.stderr)
        return 1
    print(metrics.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
