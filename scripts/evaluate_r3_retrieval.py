"""Evaluate one frozen R3 source split under one explicit retrieval condition."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.retrieval.r3_ablation import verify_index_identity  # noqa: E402
from medtext2kg.retrieval.r3_ablation_models import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    AblationCondition,
    load_r3_retrieval_config,
)
from medtext2kg.retrieval.r3_retrieval_eval import (  # noqa: E402
    R3RetrievalEvaluationError,
    authorize_evaluation_split,
    evaluate_samples,
    load_evaluation_samples,
    sha256_file,
    write_evaluation_outputs,
)
from medtext2kg.retrieval.r3_retrieval_metrics import summarize_metrics  # noqa: E402
from medtext2kg.retrieval.retriever import OntologyRetriever  # noqa: E402


def _positive(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument(
        "--source-dataset",
        choices=("r3_hard_dataset_v1", "r3_ood_evaluation_v1"),
        required=True,
    )
    parser.add_argument("--condition", choices=tuple(AblationCondition), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--limit", type=_positive)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        # Must precede config, input, and index access. There is no test bypass.
        authorize_evaluation_split(args.split)
        config = load_r3_retrieval_config(args.config)
        root = Path(__file__).resolve().parents[1]
        expected_input = root / "data" / "processed" / args.source_dataset / f"{args.split}.jsonl"
        if args.input.resolve() != expected_input.resolve():
            raise R3RetrievalEvaluationError("Input path is not the canonical frozen artifact")
        source_hash = sha256_file(args.input)
        expected_hash = config.source_dataset_policy.frozen_artifact_sha256[
            f"{args.source_dataset}/{args.split}"
        ]
        if source_hash != expected_hash:
            raise R3RetrievalEvaluationError("Frozen source artifact hash mismatch")
        index_dir = root / config.retrieval_index_policy.directory
        index_hash = verify_index_identity(index_dir, config.retrieval_index_policy)
        retriever = OntologyRetriever.load(index_dir)
        samples = list(
            load_evaluation_samples(
                args.input,
                source_dataset_id=args.source_dataset,
                split=args.split,
            )
        )
        if sha256_file(args.input) != source_hash:
            raise R3RetrievalEvaluationError("Source artifact changed while being read")
        result = evaluate_samples(
            samples,
            condition=AblationCondition(args.condition),
            retriever=retriever,
            config=config,
            source_artifact_sha256=source_hash,
            config_sha256=sha256_file(args.config),
            index_bundle_sha256=index_hash,
            limit=args.limit,
        )
        write_evaluation_outputs(
            result,
            output_path=args.output,
            manifest_path=args.manifest_output,
            overwrite=args.overwrite,
        )
        summary = summarize_metrics(result.records)
    except (OSError, UnicodeError, ValueError, RuntimeError, PermissionError) as exc:
        print(f"R3 retrieval evaluation failed: {exc}", file=sys.stderr)
        return 1
    payload = {
        "condition": result.manifest.condition.value,
        "record_count": result.manifest.record_count,
        "retrieval_runtime_failure_count": (result.manifest.retrieval_runtime_failure_count),
        "index_uncovered_entity_target_count": (
            result.manifest.index_uncovered_entity_target_count
        ),
        "index_uncovered_relation_target_count": (
            result.manifest.index_uncovered_relation_target_count
        ),
        "metrics": summary.model_dump(mode="json"),
        "output_sha256": result.manifest.output_sha256,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
