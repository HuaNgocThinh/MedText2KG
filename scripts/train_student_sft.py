"""Train the fixed R2-06 Qwen Student with direct target-only LoRA/QLoRA SFT."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.training.config import load_student_sft_config  # noqa: E402
from medtext2kg.training.sft import train_student_sft  # noqa: E402

DEFAULT_CONFIG = Path("configs/experiments/student_sft_qwen3_1_7b_v1.yaml")
DEFAULT_OUTPUT = Path("outputs/r2_06/qwen3_1_7b_sft_v1")


def positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--max-train-samples", type=positive_integer)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest complete, compatible Trainer checkpoint",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_student_sft_config(args.config)
        metrics, manifest = train_student_sft(
            config=config,
            config_path=args.config,
            output_dir=args.output_dir,
            max_train_samples=args.max_train_samples,
            resume=args.resume,
        )
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"Student SFT failed: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "experiment_id": manifest.experiment_id,
                "sample_count": manifest.sample_count,
                "adapter_path": manifest.adapter_path,
                "metrics": metrics,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
