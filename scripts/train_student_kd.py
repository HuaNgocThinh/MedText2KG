"""Train the frozen R2-07 ontology-aware Student with target-only QLoRA KD."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.training.kd_config import load_student_kd_config  # noqa: E402
from medtext2kg.training.kd_training import train_student_kd  # noqa: E402

DEFAULT_CONFIG = Path("configs/experiments/student_kd_qwen3_1_7b_v1.yaml")
DEFAULT_OUTPUT = Path("outputs/r2_07/qwen3_1_7b_ontology_kd_v1")


def positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-train-samples", type=positive_integer)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest complete, compatible Trainer checkpoint",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_student_kd_config(args.config)
        statistics, manifest = train_student_kd(
            config=config,
            config_path=args.config,
            output_dir=args.output_dir,
            max_train_samples=args.max_train_samples,
            resume=args.resume,
        )
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"Student KD training failed: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "experiment_id": manifest.experiment_id,
                "sample_count": manifest.sample_count,
                "adapter_path": manifest.adapter_path,
                "statistics": statistics.model_dump(mode="json"),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
