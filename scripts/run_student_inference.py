"""Run deterministic R2-06 base or adapter Student inference on validation only."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.datasets.loader import load_dataset_jsonl  # noqa: E402
from medtext2kg.student.inference import (  # noqa: E402
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SEED,
    DEFAULT_STUDENT_MODEL,
    StudentInferenceEngine,
    run_validation_inference,
    set_inference_seed,
)

DEFAULT_INPUT = Path("data/processed/disease_diagnosis/validation.jsonl")
DEFAULT_OUTPUT = Path("data/student/experiments/r2_06/zero_shot_validation_predictions.jsonl")
DEFAULT_MANIFEST_OUTPUT = Path("data/student/experiments/r2_06/zero_shot_experiment_manifest.json")
DEFAULT_SFT_OUTPUT = Path("data/student/experiments/r2_06/sft_validation_predictions.jsonl")
DEFAULT_SFT_MANIFEST_OUTPUT = Path("data/student/experiments/r2_06/sft_experiment_manifest.json")


def positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_STUDENT_MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--split", choices=("validation",), default="validation")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest-output", type=Path, default=DEFAULT_MANIFEST_OUTPUT)
    parser.add_argument("--max-samples", type=positive_integer)
    parser.add_argument("--max-new-tokens", type=positive_integer, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume from an existing prediction JSONL by sample_id and skip already "
            "completed samples."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    experiment_id = (
        "r2_06_qwen3_1_7b_sft_validation" if args.adapter else "r2_06_qwen3_1_7b_zero_shot"
    )
    output_path = (
        DEFAULT_SFT_OUTPUT if args.adapter and args.output == DEFAULT_OUTPUT else args.output
    )
    manifest_path = (
        DEFAULT_SFT_MANIFEST_OUTPUT
        if args.adapter and args.manifest_output == DEFAULT_MANIFEST_OUTPUT
        else args.manifest_output
    )
    try:
        set_inference_seed(args.seed)
        samples = list(load_dataset_jsonl(args.input))
        engine = StudentInferenceEngine.load(
            args.model,
            revision=args.revision,
            adapter_path=args.adapter,
            max_new_tokens=args.max_new_tokens,
        )
        predictions, manifest = run_validation_inference(
            samples,
            engine=engine,
            output_path=output_path,
            model_name=args.model,
            dataset_path=args.input,
            manifest_path=manifest_path,
            experiment_id=experiment_id,
            adapter_path=args.adapter,
            requested_model_revision=args.revision,
            max_samples=args.max_samples,
            seed=args.seed,
            resume=args.resume,
            progress=print,
        )
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"Student inference failed: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "experiment_id": manifest.experiment_id,
                "prediction_count": len(predictions),
                "output": str(output_path),
                "manifest": str(manifest_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
