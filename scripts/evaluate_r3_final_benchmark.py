"""Run the explicitly authorized R3-08 A/B/C final benchmark evaluation.

The command is default-closed.  Without ``--allow-sealed-test`` it rejects the
request before opening or hashing the benchmark path.  Model output remains
GraphIR and is evaluated deterministically; no Cypher is generated here.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.evaluation.r3_final import (  # noqa: E402
    MODEL_A_ADAPTER_SHA256,
    R3_BENCHMARK_ID,
    R3_FINAL_PROTOCOL_ID,
    R3FinalEvaluationError,
    R3FinalModelSpec,
    build_r3_final_summary,
    load_r3_final_test_context,
    run_r3_final_model,
)
from medtext2kg.student.inference import (  # noqa: E402
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SEED,
    DEFAULT_STUDENT_MODEL,
    StudentInferenceEngine,
    set_inference_seed,
)
from medtext2kg.student.io import file_sha256  # noqa: E402
from medtext2kg.student.r3_inference import (  # noqa: E402
    load_r3_inference_engine,
    load_r3_training_config,
    validate_regime,
)

DEFAULT_BENCHMARK_PATH = Path("data/processed/r3_hard_dataset_v1/test.jsonl")
DEFAULT_OUTPUT_DIR = Path("artifacts/r3_08_final_evaluation")
DEFAULT_ONTOLOGY_INDEX = Path("data/processed/ontology_index")
DEFAULT_TEXT_ONLY_CONFIG = Path("configs/student/r3_robust_text_only_kd_v1.yaml")
DEFAULT_ONTOLOGY_AWARE_CONFIG = Path("configs/student/r3_robust_ontology_aware_kd_v1.yaml")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-sealed-test", action="store_true")
    parser.add_argument("--benchmark-path", type=Path, default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--benchmark-id", default=R3_BENCHMARK_ID)
    parser.add_argument("--protocol-id", default=R3_FINAL_PROTOCOL_ID)
    parser.add_argument("--model-a-adapter", type=Path, required=True)
    parser.add_argument("--model-b-adapter", type=Path, required=True)
    parser.add_argument("--model-c-adapter", type=Path, required=True)
    parser.add_argument("--text-only-config", type=Path, default=DEFAULT_TEXT_ONLY_CONFIG)
    parser.add_argument(
        "--ontology-aware-config",
        type=Path,
        default=DEFAULT_ONTOLOGY_AWARE_CONFIG,
    )
    parser.add_argument("--ontology-index", type=Path, default=DEFAULT_ONTOLOGY_INDEX)
    parser.add_argument("--model", default=DEFAULT_STUDENT_MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--resume", action="store_true")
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
        if args.max_new_tokens != DEFAULT_MAX_NEW_TOKENS:
            raise R3FinalEvaluationError(f"R3-08 preserves max_new_tokens={DEFAULT_MAX_NEW_TOKENS}")
        set_inference_seed(args.seed)
        model_specs = {
            "A": R3FinalModelSpec(
                label="A",
                adapter_path=str(args.model_a_adapter),
                training_id="r2_08_direct_sft_frozen_adapter",
            ),
            "B": R3FinalModelSpec(
                label="B",
                adapter_path=str(args.model_b_adapter),
                training_id="r3_robust_text_only_kd_v1",
                checkpoint_step=1180,
            ),
            "C": R3FinalModelSpec(
                label="C",
                adapter_path=str(args.model_c_adapter),
                training_id="r3_robust_ontology_aware_kd_v1",
                checkpoint_step=1185,
            ),
        }
        engines = {
            "A": _load_model_a(args),
            "B": _load_model_b(args, model_specs["B"]),
            "C": _load_model_c(args, model_specs["C"]),
        }
        predictions = {}
        details = {}
        for label in ("A", "B", "C"):
            predicted, metrics, manifest = run_r3_final_model(
                context,
                model=model_specs[label],
                engine=engines[label],
                output_dir=args.output_dir,
                resume=args.resume,
                progress=print,
            )
            predictions[label] = predicted
            details[label] = {
                "prediction_count": len(predicted),
                "semantic_exact_match_rate": metrics.semantic_exact_match_rate,
                "metrics_path": str(args.output_dir / f"model_{label.casefold()}_metrics.json"),
                "manifest": manifest,
            }
        summary = build_r3_final_summary(
            context,
            predictions_by_model=predictions,
            output_dir=args.output_dir,
        )
    except (ImportError, OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"R3-08 final benchmark failed: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "protocol_id": summary["protocol_id"],
                "benchmark_id": summary["benchmark_id"],
                "split": summary["split"],
                "test_split_accessed": summary["test_split_accessed"],
                "models": details,
                "summary": str(args.output_dir / "final_evaluation.json"),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _load_model_a(args: argparse.Namespace):
    adapter_path = args.model_a_adapter
    weights = adapter_path / "adapter_model.safetensors"
    if not weights.is_file():
        raise R3FinalEvaluationError(f"Model A adapter is missing {weights}")
    if file_sha256(weights) != MODEL_A_ADAPTER_SHA256:
        raise R3FinalEvaluationError("Model A adapter SHA-256 does not match the frozen identity")
    return StudentInferenceEngine.load(
        args.model,
        revision=args.revision,
        adapter_path=adapter_path,
        max_new_tokens=args.max_new_tokens,
    )


def _load_model_b(args: argparse.Namespace, spec: R3FinalModelSpec):
    config = load_r3_training_config(args.text_only_config)
    regime = validate_regime(config, "robust_text_only_kd")
    engine, _, index_hash = load_r3_inference_engine(
        config,
        spec.adapter_path,
        regime=regime,
        checkpoint_step=spec.checkpoint_step,
        ontology_index=args.ontology_index,
        max_new_tokens=args.max_new_tokens,
    )
    if index_hash is not None:
        raise R3FinalEvaluationError("Text-only Model B must not load an ontology index")
    return engine


def _load_model_c(args: argparse.Namespace, spec: R3FinalModelSpec):
    config = load_r3_training_config(args.ontology_aware_config)
    regime = validate_regime(config, "robust_ontology_aware_kd")
    engine, _, index_hash = load_r3_inference_engine(
        config,
        spec.adapter_path,
        regime=regime,
        checkpoint_step=spec.checkpoint_step,
        ontology_index=args.ontology_index,
        max_new_tokens=args.max_new_tokens,
    )
    if index_hash is None:
        raise R3FinalEvaluationError("Ontology-aware Model C requires the frozen ontology index")
    return engine


if __name__ == "__main__":
    raise SystemExit(main())
