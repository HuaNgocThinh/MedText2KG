"""Run deterministic R2-07 ontology-aware Student inference on validation only."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.datasets.loader import load_dataset_jsonl  # noqa: E402
from medtext2kg.retrieval.config import load_ontology_retrieval_config  # noqa: E402
from medtext2kg.retrieval.retriever import OntologyRetriever  # noqa: E402
from medtext2kg.student.inference import (  # noqa: E402
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SEED,
    DEFAULT_STUDENT_MODEL,
    set_inference_seed,
)
from medtext2kg.student.kd_inference import (  # noqa: E402
    StudentKDInferenceEngine,
    build_frozen_ontology_index_reference,
    run_student_kd_validation_inference,
)

DEFAULT_INPUT = Path("data/processed/disease_diagnosis/validation.jsonl")
DEFAULT_RETRIEVAL_CONFIG = Path("configs/ontology_retrieval.yaml")
DEFAULT_ONTOLOGY_INDEX = Path("data/processed/ontology_index")
DEFAULT_OUTPUT = Path("data/student/experiments/r2_07/smoke100_validation5_predictions.jsonl")
DEFAULT_MANIFEST_OUTPUT = Path("data/student/experiments/r2_07/smoke100_validation5_manifest.json")


def positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_STUDENT_MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--split", choices=("validation",), default="validation")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--retrieval-config", type=Path, default=DEFAULT_RETRIEVAL_CONFIG)
    parser.add_argument("--ontology-index", type=Path, default=DEFAULT_ONTOLOGY_INDEX)
    parser.add_argument("--limit", type=positive_integer)
    parser.add_argument("--max-new-tokens", type=positive_integer, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest-output", type=Path, default=DEFAULT_MANIFEST_OUTPUT)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume and skip every already checkpointed status, including parse_error",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        retrieval_config = load_ontology_retrieval_config(args.retrieval_config)
        retriever = OntologyRetriever.load(args.ontology_index)
        if retriever.config != retrieval_config:
            raise ValueError("Ontology index config does not match --retrieval-config")
        index_reference = build_frozen_ontology_index_reference(
            args.ontology_index,
            retriever=retriever,
        )
        samples = list(load_dataset_jsonl(args.input))
        set_inference_seed(args.seed)
        engine = StudentKDInferenceEngine.load(
            retriever=retriever,
            adapter_path=args.adapter,
            model_name=args.model,
            revision=args.revision,
            max_new_tokens=args.max_new_tokens,
        )
        predictions, manifest = run_student_kd_validation_inference(
            samples,
            engine=engine,
            output_path=args.output,
            manifest_path=args.manifest_output,
            dataset_path=args.input,
            retrieval_config_path=args.retrieval_config,
            ontology_index=index_reference,
            adapter_path=args.adapter,
            model_name=args.model,
            requested_model_revision=args.revision,
            limit=args.limit,
            seed=args.seed,
            resume=args.resume,
            progress=print,
        )
    except (ImportError, OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"Student KD inference failed: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "experiment_id": manifest.experiment_id,
                "prediction_count": len(predictions),
                "output": str(args.output),
                "manifest": str(args.manifest_output),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
