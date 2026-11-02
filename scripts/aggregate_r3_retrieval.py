"""Aggregate deterministic R3-05 per-sample retrieval result files."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.benchmark.dataset_builder import atomic_write_bytes  # noqa: E402
from medtext2kg.retrieval.r3_ablation_models import canonical_json_bytes  # noqa: E402
from medtext2kg.retrieval.r3_retrieval_eval import load_validate_results  # noqa: E402
from medtext2kg.retrieval.r3_retrieval_metrics import aggregate_metrics  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        records = load_validate_results(sorted(args.inputs, key=str))
        report = aggregate_metrics(records)
        payload = canonical_json_bytes(report)
        atomic_write_bytes(args.output, payload, overwrite=args.overwrite)
        sys.stdout.buffer.write(payload)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"R3 retrieval aggregation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
