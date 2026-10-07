"""Audit the first R2-07 validation prompts with real retrieval and no model loading."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.datasets.loader import load_dataset_jsonl  # noqa: E402
from medtext2kg.retrieval.config import load_ontology_retrieval_config  # noqa: E402
from medtext2kg.retrieval.retriever import OntologyRetriever  # noqa: E402
from medtext2kg.student.kd_inference import (  # noqa: E402
    audit_student_kd_inference_inputs,
    build_frozen_ontology_index_reference,
)

DEFAULT_INPUT = Path("data/processed/disease_diagnosis/validation.jsonl")
DEFAULT_RETRIEVAL_CONFIG = Path("configs/ontology_retrieval.yaml")
DEFAULT_ONTOLOGY_INDEX = Path("data/processed/ontology_index")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--retrieval-config", type=Path, default=DEFAULT_RETRIEVAL_CONFIG)
    parser.add_argument("--ontology-index", type=Path, default=DEFAULT_ONTOLOGY_INDEX)
    parser.add_argument("--limit", type=int, default=5)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_ontology_retrieval_config(args.retrieval_config)
        retriever = OntologyRetriever.load(args.ontology_index)
        if retriever.config != config:
            raise ValueError("Ontology index config does not match --retrieval-config")
        build_frozen_ontology_index_reference(args.ontology_index, retriever=retriever)
        audit = audit_student_kd_inference_inputs(
            load_dataset_jsonl(args.input),
            retriever=retriever,
            limit=args.limit,
        )
    except (ImportError, OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"Student KD input audit failed: {exc}", file=sys.stderr)
        return 1
    print(audit.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
