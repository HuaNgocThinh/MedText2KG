"""Evaluate and rank retained R3-06 checkpoints on validation data only."""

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
from medtext2kg.student.io import atomic_write_json  # noqa: E402
from medtext2kg.student.r3_inference import (  # noqa: E402
    R3InferenceError,
    build_selection_manifest,
    load_r3_inference_engine,
    load_r3_training_config,
    load_validation_samples,
    make_checkpoint_measurement,
    require_validation_dataset_path,
    run_r3_validation_inference,
    select_r3_retained_checkpoint,
    validate_regime,
    write_metrics,
)
from medtext2kg.student.r3_training_models import R3ValidationMeasurement  # noqa: E402

DEFAULT_ONTOLOGY_INDEX = Path("data/processed/ontology_index")


def nonnegative_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--adapter",
        "--checkpoint",
        dest="adapters",
        type=Path,
        action="append",
        required=True,
        help="Repeat once per retained checkpoint adapter.",
    )
    parser.add_argument("--split", choices=("validation",), default="validation")
    parser.add_argument(
        "--validation-data",
        "--input",
        dest="validation_data",
        type=Path,
        required=True,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument(
        "--regime",
        choices=("robust_text_only_kd", "robust_ontology_aware_kd"),
    )
    parser.add_argument(
        "--checkpoint-step",
        dest="checkpoint_steps",
        type=nonnegative_integer,
        action="append",
        help="Repeat in the same order as --adapter; otherwise derive from directory names.",
    )
    parser.add_argument("--ontology-index", type=Path, default=DEFAULT_ONTOLOGY_INDEX)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def _steps_for_adapters(
    adapters: list[Path],
    supplied: list[int] | None,
) -> list[int]:
    if supplied is not None and len(supplied) != len(adapters):
        raise R3InferenceError("--checkpoint-step must be supplied once per --adapter")
    steps: list[int] = []
    for index, adapter in enumerate(adapters):
        step = supplied[index] if supplied is not None else None
        if step is None:
            name = adapter.name.casefold()
            if not name.startswith("checkpoint-"):
                raise R3InferenceError(
                    f"Cannot infer retained checkpoint step from adapter path: {adapter}"
                )
            try:
                step = int(name.removeprefix("checkpoint-"))
            except ValueError as exc:
                raise R3InferenceError(f"Invalid checkpoint adapter name: {adapter}") from exc
        steps.append(step)
    if len(steps) != len(set(steps)):
        raise R3InferenceError("Checkpoint steps must be unique")
    return steps


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_r3_training_config(args.config)
        regime = validate_regime(config, args.regime)
        validation_path = require_validation_dataset_path(args.validation_data)
        samples = load_validation_samples(validation_path)
        steps = _steps_for_adapters(args.adapters, args.checkpoint_steps)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        set_inference_seed(args.seed)
        measurements: list[R3ValidationMeasurement] = []
        result_details: list[dict[str, object]] = []
        for adapter_path, step in zip(args.adapters, steps, strict=True):
            engine, _, index_hash = load_r3_inference_engine(
                config,
                adapter_path,
                regime=regime,
                checkpoint_step=step,
                ontology_index=args.ontology_index,
                max_new_tokens=args.max_new_tokens,
            )
            checkpoint_dir = args.output_dir / f"checkpoint-{step}"
            predictions_path = checkpoint_dir.with_suffix(".predictions.jsonl")
            inference_manifest_path = checkpoint_dir.with_suffix(".inference.json")
            metrics_path = checkpoint_dir.with_suffix(".metrics.json")
            run = run_r3_validation_inference(
                samples,
                engine=engine,
                config=config,
                adapter_path=adapter_path,
                output_path=predictions_path,
                manifest_path=inference_manifest_path,
                validation_data_path=validation_path,
                regime=regime,
                checkpoint_step=step,
                retrieval_index_sha256=index_hash,
                seed=args.seed,
                resume=args.resume,
                progress=print,
            )
            write_metrics(metrics_path, run)
            measurement = make_checkpoint_measurement(
                run,
                checkpoint_step=step,
                validation_dataset=config.validation_policy.validation_datasets[0],
            )
            measurements.append(measurement)
            result_details.append(
                {
                    **measurement.model_dump(mode="json"),
                    "metrics_path": str(metrics_path),
                    "prediction_output_path": str(predictions_path),
                    "inference_manifest_path": str(inference_manifest_path),
                }
            )
        selected = select_r3_retained_checkpoint(measurements, policy=config.validation_policy)
        selection_manifest = build_selection_manifest(
            config=config,
            validation_dataset=config.validation_policy.validation_datasets[0],
            measurements=measurements,
            selected=selected,
            save_total_limit=config.save_total_limit,
        )
        selection_manifest["checkpoint_results"] = result_details
        atomic_write_json(args.manifest_output, selection_manifest)
    except (R3InferenceError, OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"R3 checkpoint evaluation failed: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "training_id": config.training_id,
                "regime": regime,
                "split": "validation",
                "evaluated_checkpoint_steps": steps,
                "selected_checkpoint": selected.model_dump(mode="json"),
                "manifest": str(args.manifest_output),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
