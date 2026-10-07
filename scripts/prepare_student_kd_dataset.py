"""Prepare the deterministic R2-07 ontology-aware Student KD train dataset."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.retrieval.retriever import OntologyRetriever  # noqa: E402
from medtext2kg.training.kd_dataset import prepare_student_kd_dataset  # noqa: E402

DEFAULT_TRAIN = Path("data/processed/disease_diagnosis/train.jsonl")
DEFAULT_ACCEPTED = Path("data/distillation/disease_diagnosis/accepted.jsonl")
DEFAULT_FROZEN_MANIFEST = Path("data/manifests/disease_diagnosis_distillation_v1.yaml")
DEFAULT_RETRIEVAL_CONFIG = Path("configs/ontology_retrieval.yaml")
DEFAULT_RETRIEVAL_INDEX = Path("data/processed/ontology_index")
DEFAULT_OUTPUT = Path("data/student/disease_diagnosis/student_kd_v1/train.jsonl")
DEFAULT_MANIFEST_OUTPUT = Path("data/student/disease_diagnosis/student_kd_v1/manifest.json")


def positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--accepted", type=Path, default=DEFAULT_ACCEPTED)
    parser.add_argument("--freeze-manifest", type=Path, default=DEFAULT_FROZEN_MANIFEST)
    parser.add_argument("--retrieval-config", type=Path, default=DEFAULT_RETRIEVAL_CONFIG)
    parser.add_argument("--retrieval-index", type=Path, default=DEFAULT_RETRIEVAL_INDEX)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest-output", type=Path, default=DEFAULT_MANIFEST_OUTPUT)
    parser.add_argument("--limit", type=positive_integer)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        retriever = OntologyRetriever.load(args.retrieval_index)
        result = prepare_student_kd_dataset(
            train_path=args.train,
            accepted_path=args.accepted,
            frozen_manifest_path=args.freeze_manifest,
            retrieval_config_path=args.retrieval_config,
            retrieval_index_dir=args.retrieval_index,
            output_path=args.output,
            manifest_output_path=args.manifest_output,
            retriever=retriever,
            limit=args.limit,
        )
    except (ImportError, OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"Student KD dataset preparation failed: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                **result.statistics.model_dump(mode="json"),
                "dataset_version": result.manifest.dataset_version,
                "prompt_version": result.manifest.prompt_version,
                "output_sha256": result.manifest.output_sha256,
                "output": str(args.output),
                "manifest": str(args.manifest_output),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
