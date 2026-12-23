"""Prepare and verify the R6-04 full-schema retrieval artifact.

This command deliberately does not load an embedding model.  It creates the
approved, deterministic ontology-document corpus and records the pinned
embedding contract, but leaves vector-index construction blocked until an
owner-approved model-loading run is authorized.  It never copies or mutates
the frozen R3/R5 index bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from medtext2kg.ontology.r3_schema import load_r3_ontology  # noqa: E402
from medtext2kg.retrieval.config import load_ontology_retrieval_config  # noqa: E402
from medtext2kg.retrieval.document_builder import build_ontology_documents  # noqa: E402

DEFAULT_OUTPUT_ROOT = REPOSITORY_ROOT.parent / "MedText2KG-r6-artifacts" / (
    "r6-04-full-schema-retrieval-v1"
)
ARTIFACT_ID = "r6_full_schema_retrieval_v1"
ARTIFACT_VERSION = "1.0.0"
ONTOLOGY_PATH = REPOSITORY_ROOT / "configs" / "ontology" / "r3_ontology_v1.yaml"
RETRIEVAL_CONFIG_PATH = REPOSITORY_ROOT / "configs" / "retrieval" / "r6_04_full_schema_v1.yaml"
R6_02_MANIFEST = (
    REPOSITORY_ROOT.parent
    / "MedText2KG-r6-artifacts"
    / "r6-02-synthetic-dev-v1"
    / "r6_synthetic_dev_fixture_v1"
    / "0.1.0"
    / "dataset_manifest.json"
)
R6_03B_REGISTRY = (
    REPOSITORY_ROOT.parent
    / "MedText2KG-r6-artifacts"
    / "r6-03b-r3-checkpoint-recovery-v1"
    / "model_registry.json"
)
R5_V2_ROOT = REPOSITORY_ROOT.parent / "MedText2KG-r5-artifacts" / (
    "r3_retrieval_ablation_v2_clean_2621a4d"
)
R5_CANONICAL_ROOT = REPOSITORY_ROOT.parent / "MedText2KG-r5-artifacts" / (
    "r5_canonical_v2_release_v2"
)
R5_CANONICAL_MANIFEST = (
    REPOSITORY_ROOT.parent
    / "MedText2KG-r5-artifacts"
    / "r5_canonical_v2_release_v2_manifest.json"
)
R5_V2_REFERENCE_HASHES = {
    "entities.faiss": "5854b3630b34d4cb36e5df56f3175ab479c2d9b90ed07ce3c61a3414778169fb",
    "entities.json": "52c3fb96a4fbb287c61e1d007bb79de3d19269396aef3bd95ffa2d266c26c244",
    "metadata.json": "283aa908d0ef1145bf76da128d422e87e0e4d2612005d5f4964d10b9ce419aca",
    "relations.faiss": "cdd2b8e67aadd9f0586f4024a9f44b336718e4ccb9c9235aa2767909ce10b073",
    "relations.json": "7ac0482da03f0d7594d3cf23b39805c40b86ffddf4ad002a76acdcdd7282b550",
}
R3_V1_CANONICAL_HASHES = {
    "entities.faiss": "5854b3630b34d4cb36e5df56f3175ab479c2d9b90ed07ce3c61a3414778169fb",
    "entities.json": "52c3fb96a4fbb287c61e1d007bb79de3d19269396aef3bd95ffa2d266c26c244",
    "metadata.json": "5451a5e739672755127e940274fd4d16591d0b87aa63dd2a97be473b7b3ead59",
    "relations.faiss": "cdd2b8e67aadd9f0586f4024a9f44b336718e4ccb9c9235aa2767909ce10b073",
    "relations.json": "7ac0482da03f0d7594d3cf23b39805c40b86ffddf4ad002a76acdcdd7282b550",
}
R5_V2_CANONICAL_HASHES = {
    "entities.faiss": R5_V2_REFERENCE_HASHES["entities.faiss"],
    "entities.json": R5_V2_REFERENCE_HASHES["entities.json"],
    "metadata.json": R5_V2_REFERENCE_HASHES["metadata.json"],
    "relations.faiss": R5_V2_REFERENCE_HASHES["relations.faiss"],
    "relations.json": R5_V2_REFERENCE_HASHES["relations.json"],
}
PINNED_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class RetrievalPreparationError(RuntimeError):
    """The R6-04 retrieval artifact cannot be prepared or verified safely."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise RetrievalPreparationError(f"Unable to hash artifact file {path}: {exc}") from exc
    return digest.hexdigest()


def _require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise RetrievalPreparationError(f"Required {label} is missing: {path}")
    return path


def _git_head() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _backend_observation(config: Any) -> dict[str, Any]:
    package_names = {
        "sentence-transformers": "sentence_transformers",
        "faiss-cpu": "faiss",
        "numpy": "numpy",
        "torch": "torch",
    }
    packages: dict[str, Any] = {}
    for distribution, module_name in package_names.items():
        available = importlib.util.find_spec(module_name) is not None
        version: str | None = None
        if available:
            try:
                version = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                available = False
        packages[distribution] = {"available": available, "version": version}
    return {
        "embedding_model": config.embedding_model,
        "embedding_revision": config.embedding_revision,
        "revision_pinned": config.embedding_revision == PINNED_EMBEDDING_REVISION,
        "packages": packages,
        "model_loaded": False,
        "index_constructed": False,
        "policy": "model_loading_forbidden_in_r6_04_preparation",
    }


def _verify_r5_reference() -> dict[str, Any]:
    observed: dict[str, str] = {}
    for name, expected in sorted(R5_V2_REFERENCE_HASHES.items()):
        path = _require_file(R5_V2_ROOT / name, f"preserved R5 v2 index member {name}")
        actual = sha256_file(path)
        if actual != expected:
            raise RetrievalPreparationError(
                f"Preserved R5 v2 member {name} changed: expected {expected}, received {actual}"
            )
        observed[name] = actual
    return {
        "artifact_id": "r3_retrieval_ablation_v2_clean_2621a4d",
        "root": str(R5_V2_ROOT),
        "member_sha256": observed,
        "mutation": "none",
    }


def _verify_canonical_index(directory: Path, expected: dict[str, str]) -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, expected_hash in sorted(expected.items()):
        path = _require_file(directory / name, f"preserved canonical index member {name}")
        actual = sha256_file(path)
        if actual != expected_hash:
            raise RetrievalPreparationError(
                f"Preserved canonical index member {name} changed: "
                f"expected {expected_hash}, received {actual}"
            )
        observed[name] = actual
    return observed


def _verify_all_preserved_indexes() -> dict[str, Any]:
    _require_file(R5_CANONICAL_MANIFEST, "R5 canonical artifact manifest")
    return {
        "r3_v1": {
            "root": str(R5_CANONICAL_ROOT / "data" / "processed" / "ontology_index"),
            "member_sha256": _verify_canonical_index(
                R5_CANONICAL_ROOT / "data" / "processed" / "ontology_index",
                R3_V1_CANONICAL_HASHES,
            ),
        },
        "r5_v2": {
            "root": str(R5_CANONICAL_ROOT / "data" / "processed" / "ontology_index_v2"),
            "member_sha256": _verify_canonical_index(
                R5_CANONICAL_ROOT / "data" / "processed" / "ontology_index_v2",
                R5_V2_CANONICAL_HASHES,
            ),
        },
        "canonical_manifest": {
            "path": str(R5_CANONICAL_MANIFEST),
            "sha256": sha256_file(R5_CANONICAL_MANIFEST),
        },
        "mutation": "none",
    }


def _source_identities(config_path: Path) -> dict[str, Any]:
    _require_file(ONTOLOGY_PATH, "R3 ontology")
    _require_file(config_path, "R6-04 retrieval configuration")
    _require_file(R6_02_MANIFEST, "R6-02 dataset manifest")
    _require_file(R6_03B_REGISTRY, "R6-03B model registry")
    return {
        "repository_head": _git_head(),
        "ontology": {
            "path": str(ONTOLOGY_PATH),
            "ontology_id": "r3_ontology_v1",
            "sha256": sha256_file(ONTOLOGY_PATH),
        },
        "retrieval_config": {
            "path": str(config_path),
            "sha256": sha256_file(config_path),
        },
        "dependency_lock": {
            "path": str(REPOSITORY_ROOT / "uv.lock"),
            "sha256": sha256_file(REPOSITORY_ROOT / "uv.lock"),
        },
        "r6_02_development_manifest": {
            "path": str(R6_02_MANIFEST),
            "sha256": sha256_file(R6_02_MANIFEST),
            "eligibility": "DEVELOPMENT_ONLY",
        },
        "r6_03b_model_registry": {
            "path": str(R6_03B_REGISTRY),
            "sha256": sha256_file(R6_03B_REGISTRY),
            "payloads_read": False,
        },
        "preserved_r5_v2": _verify_r5_reference(),
        "preserved_r3_and_r5_indexes": _verify_all_preserved_indexes(),
    }


def _document_lines(ontology: Any, config: Any) -> str:
    document_set = build_ontology_documents(ontology, config)
    documents = [*document_set.entities, *document_set.relations]
    return "".join(
        json.dumps(document.model_dump(mode="json"), sort_keys=True, ensure_ascii=False) + "\n"
        for document in documents
    )


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RetrievalPreparationError(f"Malformed JSON artifact metadata {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RetrievalPreparationError(f"Artifact metadata must be an object: {path}")
    return payload


def _integrity_entries(directory: Path) -> list[dict[str, Any]]:
    entries = []
    for path in sorted(item for item in directory.rglob("*") if item.is_file()):
        relative = path.relative_to(directory).as_posix()
        if relative == "integrity_manifest.json":
            continue
        entries.append({"path": relative, "size": path.stat().st_size, "sha256": sha256_file(path)})
    return entries


def _write_text(directory: Path, relative: str, content: str) -> None:
    target = directory / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def _artifact_metadata(
    *, source_identities: dict[str, Any], documents_path: Path
) -> dict[str, Any]:
    ontology = load_r3_ontology(ONTOLOGY_PATH)
    config = load_ontology_retrieval_config(RETRIEVAL_CONFIG_PATH)
    return {
        "artifact_id": ARTIFACT_ID,
        "artifact_version": ARTIFACT_VERSION,
        "schema": "r6_full_schema_retrieval_artifact_v1",
        "construction_status": "BLOCKED_MODEL_LOAD_FORBIDDEN",
        "readiness": "NOT_READY",
        "index_ready": False,
        "index_files": [],
        "documents_path": documents_path.as_posix(),
        "document_counts": {
            "entities": len(ontology.entity_types),
            "relations": len(ontology.relation_types),
            "total": len(ontology.entity_types) + len(ontology.relation_types),
        },
        "entity_vocabulary": [item.name for item in ontology.entity_types],
        "relation_vocabulary": [item.name for item in ontology.relation_types],
        "relation_endpoints": [
            {"relation": item.name, "domain": item.domain, "range": item.range}
            for item in ontology.relation_types
        ],
        "ontology_id": ontology.ontology_id,
        "ontology_version": ontology.version,
        "retrieval_config": config.model_dump(mode="json"),
        "embedding_backend": _backend_observation(config),
        "source_identities": source_identities,
        "prohibitions": {
            "clinical_or_patient_records": False,
            "r2_r3_payloads": False,
            "historical_predictions": False,
            "student_model_loaded": False,
            "teacher_or_llm_called": False,
            "existing_index_mutated": False,
        },
        "blockers": [
            "R6-04 preparation policy forbids loading any embedding model; "
            "vector files were not fabricated.",
            "An owner-approved CPU build must load the pinned embedding revision "
            "before this artifact can be runtime-ready.",
        ],
    }


def _write_artifact(output_root: Path) -> Path:
    target = output_root / ARTIFACT_ID / ARTIFACT_VERSION
    if target.exists():
        verify_artifact(output_root)
        return target
    output_root.mkdir(parents=True, exist_ok=True)
    source_identities = _source_identities(RETRIEVAL_CONFIG_PATH)
    ontology = load_r3_ontology(ONTOLOGY_PATH)
    config = load_ontology_retrieval_config(RETRIEVAL_CONFIG_PATH)
    documents_text = _document_lines(ontology, config)
    staging = Path(tempfile.mkdtemp(prefix=".r6-04-retrieval-", dir=output_root))
    try:
        documents_relative = "ontology_documents.jsonl"
        _write_text(staging, documents_relative, documents_text)
        metadata = _artifact_metadata(
            source_identities=source_identities,
            documents_path=Path(documents_relative),
        )
        _write_text(
            staging,
            "artifact_metadata.json",
            json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )
        _write_text(
            staging,
            "README.md",
            "# R6-04 full-schema retrieval artifact\n\n"
            "This external artifact contains only the 5-entity/6-relation ontology "
            "document corpus. Vector index construction is explicitly blocked in "
            "this preparation task because loading an embedding model is not authorized. "
            "See `BLOCKER.md` and `artifact_metadata.json`.\n",
        )
        _write_text(
            staging,
            "BLOCKER.md",
            "# Construction blocker\n\n"
            "`BLOCKED_MODEL_LOAD_FORBIDDEN`: the pinned SentenceTransformer backend and "
            "revision are recorded, but this task forbids loading or running any model. "
            "No FAISS files or substitute vectors were created. An owner-approved future "
            "run must load the pinned revision, build both entity and relation indexes "
            "through the existing backend, and update the checksum manifest atomically.\n",
        )
        manifest = {
            "manifest_id": f"{ARTIFACT_ID}_integrity_v1",
            "artifact_id": ARTIFACT_ID,
            "artifact_version": ARTIFACT_VERSION,
            "hash_algorithm": "sha256",
            "files": _integrity_entries(staging),
            "self_hash": None,
        }
        _write_text(
            staging,
            "integrity_manifest.json",
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    verify_artifact(output_root)
    return target


def verify_artifact(output_root: Path) -> Path:
    target = output_root / ARTIFACT_ID / ARTIFACT_VERSION
    if not target.is_dir():
        raise RetrievalPreparationError(f"R6-04 artifact directory is missing: {target}")
    metadata = _read_json(target / "artifact_metadata.json")
    manifest = _read_json(target / "integrity_manifest.json")
    if (
        metadata.get("artifact_id") != ARTIFACT_ID
        or metadata.get("artifact_version") != ARTIFACT_VERSION
    ):
        raise RetrievalPreparationError(
            "R6-04 artifact identity does not match the expected version"
        )
    if metadata.get("index_ready") is not False or metadata.get("index_files") != []:
        raise RetrievalPreparationError("R6-04 blocked artifact must not claim a vector index")
    for entry in manifest.get("files", []):
        if not isinstance(entry, dict):
            raise RetrievalPreparationError("Integrity manifest contains a malformed entry")
        relative = entry.get("path")
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            raise RetrievalPreparationError("Integrity manifest contains an unsafe path")
        path = target / relative
        if not path.is_file():
            raise RetrievalPreparationError(f"Integrity manifest member is missing: {relative}")
        actual = sha256_file(path)
        if actual != entry.get("sha256") or path.stat().st_size != entry.get("size"):
            raise RetrievalPreparationError(f"Integrity mismatch for {relative}")
    _verify_all_preserved_indexes()
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--verify", action="store_true", help="verify an existing artifact only")
    args = parser.parse_args(argv)
    try:
        target = (
            verify_artifact(args.output_root)
            if args.verify
            else _write_artifact(args.output_root)
        )
    except RetrievalPreparationError as exc:
        print(f"R6-04 retrieval artifact failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"artifact": str(target), "status": "verified"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
