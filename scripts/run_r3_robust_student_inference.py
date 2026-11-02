"""Run one R3-06 robust Student adapter on validation data only."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.student.inference import (  # noqa: E402
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SEED,
    set_inference_seed,
)
from medtext2kg.student.r3_inference import (  # noqa: E402
    R3InferenceError,
    load_r3_inference_engine,
    load_r3_training_config,
    load_validation_samples,
    require_validation_dataset_path,
    run_r3_validation_inference,
    validate_regime,
    write_metrics,
)

DEFAULT_ONTOLOGY_INDEX = Path("data/processed/ontology_index")


def positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def nonnegative_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--split", choices=("validation",), default="validation")
    parser.add_argument(
        "--validation-data",
        "--input",
        dest="validation_data",
        type=Path,
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--metrics-output", type=Path, required=True)
    parser.add_argument(
        "--regime",
        choices=("robust_text_only_kd", "robust_ontology_aware_kd"),
    )
    parser.add_argument("--checkpoint-step", type=nonnegative_integer)
    parser.add_argument("--ontology-index", type=Path, default=DEFAULT_ONTOLOGY_INDEX)
    parser.add_argument("--limit", type=positive_integer)
    parser.add_argument("--max-new-tokens", type=positive_integer, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_r3_training_config(args.config)
        regime = validate_regime(config, args.regime)
        validation_path = require_validation_dataset_path(args.validation_data)
        samples = load_validation_samples(validation_path)
        if args.limit is not None:
            samples = samples[: args.limit]
        set_inference_seed(args.seed)
        engine, _, index_hash = load_r3_inference_engine(
            config,
            args.adapter,
            regime=regime,
            checkpoint_step=args.checkpoint_step,
            ontology_index=args.ontology_index,
            max_new_tokens=args.max_new_tokens,
        )
        run = run_r3_validation_inference(
            samples,
            engine=engine,
            config=config,
            adapter_path=args.adapter,
            output_path=args.output,
            manifest_path=args.manifest_output,
            validation_data_path=validation_path,
            regime=regime,
            checkpoint_step=args.checkpoint_step,
            retrieval_index_sha256=index_hash,
            seed=args.seed,
            resume=args.resume,
            progress=print,
        )
        write_metrics(args.metrics_output, run)
    except (R3InferenceError, OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"R3 Student validation inference failed: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "evaluation_id": run.manifest.evaluation_id,
                "training_id": run.manifest.training_id,
                "regime": run.manifest.regime,
                "split": run.manifest.split,
                "prediction_count": len(run.predictions),
                "metrics": str(args.metrics_output),
                "manifest": str(args.manifest_output),
                "output": str(args.output),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
