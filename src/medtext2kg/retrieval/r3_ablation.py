"""Explicit, isolated retrieval strategies for the R3-05 ablation registry."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from medtext2kg.retrieval.embedder import EmbeddingProviderError, validate_embeddings
from medtext2kg.retrieval.models import OntologyDocument, RetrievedOntologyItem
from medtext2kg.retrieval.r3_ablation_models import (
    INDEX_BUNDLE_SHA256,
    AblationCondition,
    RetrievalIndexPolicy,
    RetrievalProvenance,
    RetrievedCandidate,
)
from medtext2kg.retrieval.retriever import OntologyRetrievalError, OntologyRetriever


class R3RetrievalAblationError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ConditionBehavior:
    entity_retrieval: bool
    relation_retrieval: bool
    vector_retrieval: bool
    ontology_postprocessing: bool
    strategy: str


CONDITION_REGISTRY = {
    AblationCondition.FULL_ONTOLOGY_RETRIEVAL: ConditionBehavior(
        True, True, True, True, "production_ontology_retrieval"
    ),
    AblationCondition.ENTITY_ONLY_RETRIEVAL: ConditionBehavior(
        True, False, True, False, "entity_vector_only"
    ),
    AblationCondition.RELATION_ONLY_RETRIEVAL: ConditionBehavior(
        False, True, True, False, "relation_vector_only"
    ),
    AblationCondition.NO_RERANKING: ConditionBehavior(
        True, True, True, False, "raw_vector_without_ontology_postprocessing"
    ),
    AblationCondition.LEXICAL_ONLY: ConditionBehavior(
        True, True, False, False, "deterministic_lexical_overlap"
    ),
    AblationCondition.NO_RETRIEVAL: ConditionBehavior(False, False, False, False, "empty_control"),
}


@dataclass(frozen=True, slots=True)
class AblationRetrievalOutput:
    entities: tuple[RetrievedCandidate, ...]
    relations: tuple[RetrievedCandidate, ...]
    provenance: RetrievalProvenance


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calculate_index_bundle_sha256(index_dir: str | Path, file_hashes: dict[str, str]) -> str:
    directory = Path(index_dir)
    digest = hashlib.sha256()
    for name in sorted(file_hashes):
        actual = _sha256_file(directory / name)
        if actual != file_hashes[name]:
            raise R3RetrievalAblationError(
                f"Frozen index file hash mismatch for {name}: expected {file_hashes[name]}, "
                f"received {actual}"
            )
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(actual.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def verify_index_identity(index_dir: str | Path, policy: RetrievalIndexPolicy) -> str:
    directory = Path(index_dir)
    bundle_hash = calculate_index_bundle_sha256(directory, policy.file_sha256)
    if bundle_hash != policy.bundle_sha256 or bundle_hash != INDEX_BUNDLE_SHA256:
        raise R3RetrievalAblationError("Frozen ontology retrieval index identity mismatch")
    try:
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise R3RetrievalAblationError(f"Unable to validate index metadata: {exc}") from exc
    checks = {
        "embedding model": (
            metadata.get("config", {}).get("embedding_model"),
            policy.embedding_model,
        ),
        "embedding dimension": (metadata.get("embedding_dimension"), policy.embedding_dimension),
        "entity count": (metadata.get("entity_document_count"), policy.entity_document_count),
        "relation count": (metadata.get("relation_document_count"), policy.relation_document_count),
    }
    for label, (actual, expected) in checks.items():
        if actual != expected:
            raise R3RetrievalAblationError(
                f"Frozen index {label} mismatch: expected {expected!r}, received {actual!r}"
            )
    return bundle_hash


def _candidate(
    item: RetrievedOntologyItem,
    *,
    kind: str,
    rank: int,
    provenance: str,
) -> RetrievedCandidate:
    return RetrievedCandidate(
        name=item.name,
        kind=kind,
        rank=rank,
        score=item.similarity_score,
        provenance=provenance,
    )


def _raw_candidates(
    retriever: OntologyRetriever,
    text: str,
    *,
    entities: bool,
    relations: bool,
) -> tuple[tuple[RetrievedCandidate, ...], tuple[RetrievedCandidate, ...]]:
    try:
        vector = validate_embeddings(retriever.embedder.encode([text]), expected_count=1)[0]
    except (EmbeddingProviderError, RuntimeError) as exc:
        raise R3RetrievalAblationError(str(exc)) from exc
    entity_items = (
        retriever.entity_index.search(vector, top_k=retriever.config.entity_top_k)
        if entities
        else []
    )
    relation_items = (
        retriever.relation_index.search(vector, top_k=retriever.config.relation_top_k)
        if relations
        else []
    )
    return (
        tuple(
            _candidate(item, kind="entity", rank=rank, provenance="raw_vector")
            for rank, item in enumerate(entity_items, 1)
        ),
        tuple(
            _candidate(item, kind="relation", rank=rank, provenance="raw_vector")
            for rank, item in enumerate(relation_items, 1)
        ),
    )


def _tokens(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", value.casefold().replace("_", " ")))


def _lexical_rank(
    text: str,
    documents: tuple[OntologyDocument, ...],
    *,
    kind: str,
    top_k: int,
) -> tuple[RetrievedCandidate, ...]:
    query_tokens = _tokens(text)
    scored: list[tuple[float, str, OntologyDocument]] = []
    normalized_text = " ".join(text.casefold().split())
    for document in documents:
        document_tokens = _tokens(document.embedding_text)
        overlap = len(query_tokens & document_tokens)
        exact_bonus = 2 if document.name.casefold().replace("_", " ") in normalized_text else 0
        score = float(overlap + exact_bonus)
        if score > 0:
            scored.append((score, document.name, document))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return tuple(
        RetrievedCandidate(
            name=document.name,
            kind=kind,
            rank=rank,
            score=score,
            provenance="lexical_overlap",
        )
        for rank, (score, _, document) in enumerate(scored[:top_k], 1)
    )


def retrieve_for_condition(
    retriever: OntologyRetriever,
    text: str,
    condition: AblationCondition,
    *,
    index_bundle_sha256: str = INDEX_BUNDLE_SHA256,
) -> AblationRetrievalOutput:
    if not isinstance(condition, AblationCondition):
        raise R3RetrievalAblationError(f"Unknown ablation condition: {condition!r}")
    behavior = CONDITION_REGISTRY[condition]
    if condition == AblationCondition.FULL_ONTOLOGY_RETRIEVAL:
        try:
            context = retriever.retrieve(text)
        except OntologyRetrievalError as exc:
            raise R3RetrievalAblationError(str(exc)) from exc
        entities = tuple(
            _candidate(
                item,
                kind="entity",
                rank=rank,
                provenance=f"ontology_{item.inclusion_reason}",
            )
            for rank, item in enumerate(context.entities, 1)
        )
        relations = tuple(
            _candidate(item, kind="relation", rank=rank, provenance="ontology_retrieved")
            for rank, item in enumerate(context.relations, 1)
        )
    elif condition == AblationCondition.ENTITY_ONLY_RETRIEVAL:
        entities, relations = _raw_candidates(retriever, text, entities=True, relations=False)
    elif condition == AblationCondition.RELATION_ONLY_RETRIEVAL:
        entities, relations = _raw_candidates(retriever, text, entities=False, relations=True)
    elif condition == AblationCondition.NO_RERANKING:
        entities, relations = _raw_candidates(retriever, text, entities=True, relations=True)
    elif condition == AblationCondition.LEXICAL_ONLY:
        entities = _lexical_rank(
            text,
            retriever.entity_index.documents,
            kind="entity",
            top_k=retriever.config.entity_top_k,
        )
        relations = _lexical_rank(
            text,
            retriever.relation_index.documents,
            kind="relation",
            top_k=retriever.config.relation_top_k,
        )
    else:
        entities, relations = (), ()
    return AblationRetrievalOutput(
        entities=entities,
        relations=relations,
        provenance=RetrievalProvenance(
            index_bundle_sha256=index_bundle_sha256,
            strategy=behavior.strategy,
            embedding_model=(retriever.embedder.model_name if behavior.vector_retrieval else None),
            entity_retrieval_enabled=behavior.entity_retrieval,
            relation_retrieval_enabled=behavior.relation_retrieval,
            ontology_postprocessing_enabled=behavior.ontology_postprocessing,
        ),
    )
