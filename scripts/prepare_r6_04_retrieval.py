"""Build and verify the R6-04 full-schema ontology-only retrieval index.

The pinned SentenceTransformer runs on CPU and embeds only the five entity and
six relation documents from the approved R3 ontology. No clinical text, model
payload, prediction, Teacher, or Student is loaded. Existing R3/R5 indexes are
checked for preservation and never copied or mutated.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from medtext2kg.ontology.r3_schema import load_r3_ontology  # noqa: E402
from medtext2kg.retrieval.config import load_ontology_retrieval_config  # noqa: E402
from medtext2kg.retrieval.document_builder import build_ontology_documents  # noqa: E402
from medtext2kg.retrieval.embedder import (  # noqa: E402
    EmbeddingProvider,
    SentenceTransformerEmbedder,
)
from medtext2kg.retrieval.index import OntologyVectorIndex  # noqa: E402
from medtext2kg.retrieval.retriever import OntologyRetriever  # noqa: E402

DEFAULT_OUTPUT_ROOT = REPOSITORY_ROOT.parent / "MedText2KG-r6-artifacts" / (
    "r6-04-full-schema-retrieval-v1"
)
ARTIFACT_ID = "r6_full_schema_retrieval_v1"
ARTIFACT_VERSION = "1.1.0"
PREVIOUS_CORPUS_VERSION = "1.0.0"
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


def _backend_observation(
    config: Any,
    *,
    model_loaded: bool,
    index_constructed: bool,
) -> dict[str, Any]:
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
        "device": "cpu",
        "model_loaded": model_loaded,
        "index_constructed": index_constructed,
        "policy": "pinned_cpu_ontology_document_embedding_only",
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
        "ontology": {
            "path": ONTOLOGY_PATH.relative_to(REPOSITORY_ROOT).as_posix(),
            "ontology_id": "r3_ontology_v1",
            "sha256": sha256_file(ONTOLOGY_PATH),
        },
        "retrieval_config": {
            "path": config_path.relative_to(REPOSITORY_ROOT).as_posix(),
            "sha256": sha256_file(config_path),
        },
        "dependency_lock": {
            "path": "uv.lock",
            "sha256": sha256_file(REPOSITORY_ROOT / "uv.lock"),
        },
        "r6_02_development_manifest": {
            "path": Path(os.path.relpath(R6_02_MANIFEST, REPOSITORY_ROOT)).as_posix(),
            "sha256": sha256_file(R6_02_MANIFEST),
            "eligibility": "DEVELOPMENT_ONLY",
        },
        "r6_03b_model_registry": {
            "path": Path(os.path.relpath(R6_03B_REGISTRY, REPOSITORY_ROOT)).as_posix(),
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


def _verify_manifest(target: Path) -> dict[str, Any]:
    manifest = _read_json(target / "integrity_manifest.json")
    files = manifest.get("files")
    if not isinstance(files, list):
        raise RetrievalPreparationError("Integrity manifest files must be a list")
    expected_paths: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict):
            raise RetrievalPreparationError("Integrity manifest contains a malformed entry")
        relative = entry.get("path")
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            raise RetrievalPreparationError("Integrity manifest contains an unsafe path")
        if relative in expected_paths:
            raise RetrievalPreparationError(f"Duplicate integrity manifest member: {relative}")
        expected_paths.add(relative)
        path = target / relative
        if not path.is_file():
            raise RetrievalPreparationError(f"Integrity manifest member is missing: {relative}")
        actual = sha256_file(path)
        if actual != entry.get("sha256") or path.stat().st_size != entry.get("size"):
            raise RetrievalPreparationError(f"Integrity mismatch for {relative}")
    observed_paths = {
        path.relative_to(target).as_posix()
        for path in target.rglob("*")
        if path.is_file() and path.name != "integrity_manifest.json"
    }
    if observed_paths != expected_paths:
        raise RetrievalPreparationError("Integrity manifest does not enumerate the exact artifact")
    return manifest


def _verify_previous_corpus(output_root: Path) -> dict[str, Any]:
    target = output_root / ARTIFACT_ID / PREVIOUS_CORPUS_VERSION
    if not target.is_dir():
        raise RetrievalPreparationError(f"preserved R6-04 ontology corpus is missing: {target}")
    metadata = _read_json(target / "artifact_metadata.json")
    if (
        metadata.get("artifact_id") != ARTIFACT_ID
        or metadata.get("artifact_version") != PREVIOUS_CORPUS_VERSION
        or metadata.get("index_ready") is not False
        or metadata.get("construction_status") != "BLOCKED_MODEL_LOAD_FORBIDDEN"
        or metadata.get("document_counts") != {"entities": 5, "relations": 6, "total": 11}
    ):
        raise RetrievalPreparationError("the preserved 1.0.0 ontology corpus metadata changed")
    manifest = _verify_manifest(target)
    return {
        "artifact_version": PREVIOUS_CORPUS_VERSION,
        "index_ready": False,
        "manifest_sha256": sha256_file(target / "integrity_manifest.json"),
        "corpus_sha256": sha256_file(target / "ontology_documents.jsonl"),
        "mutation": "none",
        "manifest_file_count": len(manifest["files"]),
    }


class _OntologyOnlyEmbedder:
    """Guard the model boundary so only the expected 11 ontology documents are encoded."""

    def __init__(self, embedder: EmbeddingProvider, expected_groups: list[list[str]]) -> None:
        self.embedder = embedder
        self.model_name = embedder.model_name
        self.revision = embedder.revision
        self.expected_groups = expected_groups
        self.calls = 0
        self.document_count = 0

    def encode(self, texts: list[str]) -> list[list[float]]:
        values = list(texts)
        if self.calls >= len(self.expected_groups):
            raise RetrievalPreparationError("unexpected non-ontology embedding request")
        expected = self.expected_groups[self.calls]
        if values != expected:
            raise RetrievalPreparationError(
                "embedding input did not exactly match the next ontology document group"
            )
        self.calls += 1
        self.document_count += len(values)
        return self.embedder.encode(values)


def _load_pinned_cpu_embedder(config: Any) -> SentenceTransformerEmbedder:
    if (
        config.embedding_model != "sentence-transformers/all-MiniLM-L6-v2"
        or config.embedding_revision != PINNED_EMBEDDING_REVISION
    ):
        raise RetrievalPreparationError("R6-04 model identity is not the approved pinned revision")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError as exc:
        raise RetrievalPreparationError("BLOCKED: CPU PyTorch is unavailable") from exc
    try:
        return SentenceTransformerEmbedder(
            config.embedding_model,
            revision=config.embedding_revision,
            device="cpu",
            local_files_only=True,
        )
    except Exception as local_error:
        try:
            return SentenceTransformerEmbedder(
                config.embedding_model,
                revision=config.embedding_revision,
                device="cpu",
                local_files_only=False,
            )
        except Exception as official_source_error:
            raise RetrievalPreparationError(
                "BLOCKED: exact pinned SentenceTransformer weights are unavailable locally "
                "and could not be loaded from the official Hugging Face source; no alternate "
                "embedder or vector data was created. "
                f"Local error: {local_error}; official source error: {official_source_error}"
            ) from official_source_error


def _stable_provenance(source_identities: dict[str, Any], corpus_sha256: str) -> dict[str, Any]:
    source_payload = json.dumps(source_identities, sort_keys=True, separators=(",", ":"))
    return {
        "artifact_id": ARTIFACT_ID,
        "artifact_version": ARTIFACT_VERSION,
        "ontology_document_corpus_sha256": corpus_sha256,
        "source_identities_sha256": hashlib.sha256(source_payload.encode("utf-8")).hexdigest(),
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "embedding_revision": PINNED_EMBEDDING_REVISION,
        "device": "cpu",
        "embedding_scope": "exactly_11_r3_ontology_documents_only",
    }


def _build_retriever(
    *,
    ontology: Any,
    config: Any,
    embedder: EmbeddingProvider,
    documents: Any,
) -> tuple[OntologyRetriever, _OntologyOnlyEmbedder]:
    guarded = _OntologyOnlyEmbedder(
        embedder,
        [
            [document.embedding_text for document in documents.entities],
            [document.embedding_text for document in documents.relations],
        ],
    )
    retriever = OntologyRetriever.build(ontology=ontology, config=config, embedder=guarded)
    if guarded.calls != 2 or guarded.document_count != 11:
        raise RetrievalPreparationError(
            "embedding scope did not consume exactly five entity and six relation documents"
        )
    return retriever, guarded


def _write_artifact(output_root: Path) -> Path:
    target = output_root / ARTIFACT_ID / ARTIFACT_VERSION
    if target.exists():
        verify_artifact(output_root)
        return target
    output_root.mkdir(parents=True, exist_ok=True)
    previous_corpus = _verify_previous_corpus(output_root)
    source_identities = _source_identities(RETRIEVAL_CONFIG_PATH)
    source_identities["preserved_r6_04_ontology_document_corpus"] = previous_corpus
    ontology = load_r3_ontology(ONTOLOGY_PATH)
    config = load_ontology_retrieval_config(RETRIEVAL_CONFIG_PATH)
    if len(ontology.entity_types) != 5 or len(ontology.relation_types) != 6:
        raise RetrievalPreparationError("R6-04 requires exactly five entities and six relations")
    documents = build_ontology_documents(ontology, config)
    if len(documents.entities) != 5 or len(documents.relations) != 6:
        raise RetrievalPreparationError("ontology document builder did not produce the 5/6 schema")
    documents_text = _document_lines(ontology, config)
    corpus_sha256 = hashlib.sha256(documents_text.encode("utf-8")).hexdigest()
    provenance = _stable_provenance(source_identities, corpus_sha256)
    embedder = _load_pinned_cpu_embedder(config)
    staging = Path(tempfile.mkdtemp(prefix=".r6-04-retrieval-", dir=output_root))
    try:
        documents_relative = "ontology_documents.jsonl"
        _write_text(staging, documents_relative, documents_text)
        retriever, guarded = _build_retriever(
            ontology=ontology,
            config=config,
            embedder=embedder,
            documents=documents,
        )
        index_root = staging / "vector_index"
        index_metadata = retriever.save(index_root, provenance=provenance)
        index_members = [
            "vector_index/entities.faiss",
            "vector_index/entities.json",
            "vector_index/metadata.json",
            "vector_index/relations.faiss",
            "vector_index/relations.json",
        ]

        with tempfile.TemporaryDirectory(prefix="r6-04-repro-") as temporary_directory:
            reproducibility_retriever, reproducibility_guard = _build_retriever(
                ontology=ontology,
                config=config,
                embedder=embedder,
                documents=documents,
            )
            reproducibility_root = Path(temporary_directory) / "vector_index"
            reproducibility_retriever.save(reproducibility_root, provenance=provenance)
            first_hashes = {
                member: sha256_file(staging / member) for member in index_members
            }
            second_hashes = {
                member: sha256_file(reproducibility_root / Path(member).name)
                for member in index_members
            }
            if first_hashes != second_hashes:
                raise RetrievalPreparationError(
                    "same-process CPU rebuild did not reproduce the saved index bytes"
                )
            if reproducibility_guard.document_count != 11:
                raise RetrievalPreparationError(
                    "reproducibility build used an unexpected input scope"
                )

        metadata = {
            "artifact_id": ARTIFACT_ID,
            "artifact_version": ARTIFACT_VERSION,
            "schema": "r6_full_schema_retrieval_artifact_v1",
            "construction_status": "READY",
            "readiness": "INDEX_READY",
            "index_ready": True,
            "index_files": index_members,
            "documents_path": documents_relative,
            "document_counts": {
                "entities": len(documents.entities),
                "relations": len(documents.relations),
                "total": len(documents.entities) + len(documents.relations),
            },
            "entity_vocabulary": [item.name for item in documents.entities],
            "relation_vocabulary": [item.name for item in documents.relations],
            "relation_endpoints": [
                {"relation": item.name, "domain": item.domain, "range": item.range}
                for item in documents.relations
            ],
            "ontology_id": ontology.ontology_id,
            "ontology_version": ontology.version,
            "retrieval_config": config.model_dump(mode="json"),
            "embedding_backend": _backend_observation(
                config,
                model_loaded=True,
                index_constructed=True,
            ),
            "embedding_scope": {
                "input_kind": "r3_ontology_documents",
                "entity_documents_embedded": len(documents.entities),
                "relation_documents_embedded": len(documents.relations),
                "total_documents_embedded_per_build": guarded.document_count,
                "clinical_text_embedded": False,
                "query_text_embedded": False,
                "reproducibility_build_repeated_same_11_documents": (
                    reproducibility_guard.document_count == 11
                ),
            },
            "embedding_dimension": index_metadata.embedding_dimension,
            "source_identities": source_identities,
            "prohibitions": {
                "patient_or_clinical_records_loaded": False,
                "r2_r3_model_payloads_loaded": False,
                "historical_predictions_loaded": False,
                "student_model_loaded": False,
                "teacher_or_llm_called": False,
                "inference_on_clinical_text": False,
                "existing_r3_r5_indexes_mutated": False,
            },
            "reproducibility": {
                "status": "PASSED",
                "method": "two same-process CPU builds of the same 11 ontology documents",
                "index_member_sha256_first_build": first_hashes,
                "index_member_sha256_rebuild": second_hashes,
            },
            "blockers": [],
        }
        _write_text(
            staging,
            "artifact_metadata.json",
            json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )
        _write_text(
            staging,
            "README.md",
            "# R6-04 full-schema ontology vector index\n\n"
            "Version 1.1.0 adds real FAISS entity and relation indexes built by the "
            "pinned `sentence-transformers/all-MiniLM-L6-v2` revision on CPU. Only "
            "the 11 approved ontology documents were embedded. Version 1.0.0 remains "
            "the separately preserved ontology-document corpus and has no vectors. "
            "See `artifact_metadata.json` for scope, identity, and replay hashes.\n",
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
    _verify_manifest(target)
    if (
        metadata.get("artifact_id") != ARTIFACT_ID
        or metadata.get("artifact_version") != ARTIFACT_VERSION
        or metadata.get("construction_status") != "READY"
        or metadata.get("index_ready") is not True
        or metadata.get("document_counts") != {"entities": 5, "relations": 6, "total": 11}
        or metadata.get("reproducibility", {}).get("status") != "PASSED"
    ):
        raise RetrievalPreparationError("R6-04 vector artifact metadata is incomplete or not ready")
    config = load_ontology_retrieval_config(RETRIEVAL_CONFIG_PATH)
    if (
        config.embedding_model != "sentence-transformers/all-MiniLM-L6-v2"
        or config.embedding_revision != PINNED_EMBEDDING_REVISION
    ):
        raise RetrievalPreparationError(
            "R6-04 artifact is not bound to the approved model revision"
        )
    ontology = load_r3_ontology(ONTOLOGY_PATH)
    documents = build_ontology_documents(ontology, config)
    expected_documents = _document_lines(ontology, config)
    if (target / "ontology_documents.jsonl").read_text(encoding="utf-8") != expected_documents:
        raise RetrievalPreparationError("ontology-document corpus does not match its sources")
    index_root = target / "vector_index"
    entity_index = OntologyVectorIndex.load(
        index_root / "entities.faiss",
        index_root / "entities.json",
    )
    relation_index = OntologyVectorIndex.load(
        index_root / "relations.faiss",
        index_root / "relations.json",
    )
    if len(entity_index.documents) != 5 or len(relation_index.documents) != 6:
        raise RetrievalPreparationError(
            "entity/relation vector index is not complete for 5/6 types"
        )
    if list(entity_index.documents) != documents.entities:
        raise RetrievalPreparationError("entity index documents differ from the ontology corpus")
    if list(relation_index.documents) != documents.relations:
        raise RetrievalPreparationError("relation index documents differ from the ontology corpus")
    if entity_index.dimension != relation_index.dimension:
        raise RetrievalPreparationError("entity and relation index dimensions differ")
    _verify_previous_corpus(output_root)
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
