"""Build and persist entity and relation FAISS indexes for the medical ontology."""

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.ontology.loader import load_ontology  # noqa: E402
from medtext2kg.retrieval.config import load_ontology_retrieval_config  # noqa: E402
from medtext2kg.retrieval.embedder import SentenceTransformerEmbedder  # noqa: E402
from medtext2kg.retrieval.retriever import OntologyRetriever  # noqa: E402

INDEX_FILES = (
    # metadata.json records these four member hashes; its own hash and the
    # complete bundle hash are finalized by the artifact contract/manifest.
    "entities.faiss",
    "entities.json",
    "relations.faiss",
    "relations.json",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dependency_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for distribution in ("sentence-transformers", "transformers", "torch", "faiss-cpu"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    return versions


def _git_value(root: Path, *arguments: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    value = result.stdout.strip()
    return value if result.returncode == 0 and value else None


def _build_provenance(
    *,
    output_dir: Path,
    config_path: Path,
    ontology_path: Path,
    config,
    embedding_dimension: int,
    restore_source_id: str | None,
    evaluation_config_path: Path | None,
) -> dict[str, object]:
    output_root = output_dir.resolve()
    project_root = Path.cwd().resolve()
    provenance: dict[str, object] = {
        "embedding_model": {
            "name": config.embedding_model,
            "resolved_revision": config.embedding_revision,
            "tokenizer_revision": config.embedding_revision,
        },
        "embedding_dimension": embedding_dimension,
        "ontology_sha256": _sha256(ontology_path),
        "retrieval_config_sha256": _sha256(config_path),
        "dependencies": _dependency_versions(),
        "builder_commit": _git_value(project_root, "rev-parse", "HEAD"),
        "builder_worktree_dirty": bool(_git_value(project_root, "status", "--porcelain")),
        "index_member_sha256": {name: _sha256(output_root / name) for name in INDEX_FILES},
        "restore_source_id": restore_source_id,
    }
    if evaluation_config_path is not None:
        provenance["evaluation_config_sha256"] = _sha256(evaluation_config_path)
    return provenance


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ontology", type=Path, default=Path("configs/ontology.yaml"))
    parser.add_argument(
        "--restore-source-id",
        help="Stable identifier for the authorized external artifact source recorded in metadata",
    )
    parser.add_argument(
        "--evaluation-config",
        type=Path,
        help="Optional evaluation configuration whose hash is recorded in index provenance",
    )
    parser.add_argument(
        "--require-pinned-revision",
        action="store_true",
        help="Fail unless the retrieval config pins a 40-character model revision",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_ontology_retrieval_config(args.config)
        if args.require_pinned_revision and config.embedding_revision is None:
            raise ValueError("an immutable embedding_revision is required for this index")
        ontology_path = args.ontology.resolve()
        config_path = args.config.resolve()
        evaluation_config_path = (
            args.evaluation_config.resolve() if args.evaluation_config is not None else None
        )
        if evaluation_config_path is not None and not evaluation_config_path.is_file():
            raise ValueError(f"evaluation config does not exist: {evaluation_config_path}")
        embedder = SentenceTransformerEmbedder(
            config.embedding_model,
            revision=config.embedding_revision,
        )
        retriever = OntologyRetriever.build(
            ontology=load_ontology(ontology_path),
            config=config,
            embedder=embedder,
        )
        metadata = retriever.save(args.output_dir)
        if config.embedding_revision is not None:
            provenance = _build_provenance(
                output_dir=args.output_dir,
                config_path=config_path,
                ontology_path=ontology_path,
                config=config,
                embedding_dimension=metadata.embedding_dimension,
                restore_source_id=args.restore_source_id,
                evaluation_config_path=evaluation_config_path,
            )
            metadata = retriever.save(args.output_dir, provenance=provenance)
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
