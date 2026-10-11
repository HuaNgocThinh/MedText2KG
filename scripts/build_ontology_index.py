"""Build and persist entity and relation FAISS indexes for the medical ontology."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.ontology.loader import load_ontology  # noqa: E402
from medtext2kg.retrieval.config import load_ontology_retrieval_config  # noqa: E402
from medtext2kg.retrieval.embedder import SentenceTransformerEmbedder  # noqa: E402
from medtext2kg.retrieval.retriever import OntologyRetriever  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_ontology_retrieval_config(args.config)
        embedder = SentenceTransformerEmbedder(config.embedding_model)
        retriever = OntologyRetriever.build(
            ontology=load_ontology(),
            config=config,
            embedder=embedder,
        )
        metadata = retriever.save(args.output_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Ontology index build failed: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "entity_document_count": metadata.entity_document_count,
                "relation_document_count": metadata.relation_document_count,
                "embedding_dimension": metadata.embedding_dimension,
                "embedding_model": metadata.config.embedding_model,
                "output_path": str(args.output_dir),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
