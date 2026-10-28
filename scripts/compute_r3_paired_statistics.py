"""Compute R3-08 paired statistics from aligned GraphIR prediction artifacts."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.evaluation.paired_statistics import (  # noqa: E402
    compute_all_paired_statistics,
)
from medtext2kg.evaluation.r3_final import (  # noqa: E402
    R3_BENCHMARK_ID,
    R3_FINAL_PROTOCOL_ID,
    evaluate_r3_predictions,
    load_r3_final_test_context,
)
from medtext2kg.student.evaluation import load_predictions_jsonl  # noqa: E402
from medtext2kg.student.io import atomic_write_json  # noqa: E402

DEFAULT_OUTPUT = Path("artifacts/r3_08_final_evaluation/paired_statistics.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-sealed-test", action="store_true")
    parser.add_argument("--benchmark-path", type=Path, required=True)
    parser.add_argument("--benchmark-id", default=R3_BENCHMARK_ID)
    parser.add_argument("--protocol-id", default=R3_FINAL_PROTOCOL_ID)
    parser.add_argument("--model-a-predictions", type=Path, required=True)
    parser.add_argument("--model-b-predictions", type=Path, required=True)
    parser.add_argument("--model-c-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        context = load_r3_final_test_context(
            args.benchmark_path,
            allow_sealed_test=args.allow_sealed_test,
            benchmark_id=args.benchmark_id,
            protocol_id=args.protocol_id,
        )
        paths = {
            "A": args.model_a_predictions,
            "B": args.model_b_predictions,
            "C": args.model_c_predictions,
        }
        predictions = {label: list(load_predictions_jsonl(path)) for label, path in paths.items()}
        outcome_sets = {}
        metrics = {}
        for label in ("A", "B", "C"):
            overall, outcomes, _ = evaluate_r3_predictions(
                predictions[label], context.samples, model_label=label
            )
            outcome_sets[label] = outcomes
            metrics[label] = overall
        paired = compute_all_paired_statistics(outcome_sets)
        payload = {
            "schema_version": 1,
            "phase": "r3_08_final_evaluation",
            "protocol_id": R3_FINAL_PROTOCOL_ID,
            "benchmark_id": R3_BENCHMARK_ID,
            "split": "test",
            "test_split_accessed": True,
            "dataset": context.dataset_identity.model_dump(mode="json"),
            "models": {label: metrics[label].model_dump(mode="json") for label in ("A", "B", "C")},
            "paired_statistics": [item.model_dump(mode="json") for item in paired],
        }
        atomic_write_json(args.output, payload)
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"R3-08 paired statistics failed: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "output": str(args.output),
                "comparison_count": len(payload["paired_statistics"]),
                "test_split_accessed": payload["test_split_accessed"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
