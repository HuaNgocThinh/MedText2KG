"""Retrieve structured ontology candidates from a previously built index."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.retrieval.retriever import OntologyRetriever  # noqa: E402


def non_blank_text(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("must not be empty or whitespace-only")
    return value


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--text", required=True, type=non_blank_text)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        retriever = OntologyRetriever.load(args.index_dir)
        context = retriever.retrieve(args.text)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Ontology retrieval failed: {exc}", file=sys.stderr)
        return 1
    print(context.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
