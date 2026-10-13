"""Source loading, evaluation orchestration, validation, and persistence for R3-05."""

import hashlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from medtext2kg.benchmark.dataset_builder import atomic_write_bytes
from medtext2kg.benchmark.dataset_models import load_r3_dataset_jsonl
from medtext2kg.benchmark.ood_models import load_ood_jsonl
from medtext2kg.retrieval.r3_ablation import (
    R3RetrievalAblationError,
    retrieve_for_condition,
)
from medtext2kg.retrieval.r3_ablation_models import (
    BENCHMARK_ID,
    EVALUATION_ID,
    ONTOLOGY_ID,
    SCHEMA_VERSION,
    SEED,
    AblationCondition,
    R3RetrievalAblationConfig,
    RetrievalEvaluationManifest,
    RetrievalEvaluationRecord,
    RetrievalProvenance,
    canonical_json_bytes,
)
from medtext2kg.retrieval.r3_retrieval_metrics import hit_at_k, reciprocal_rank
from medtext2kg.retrieval.retriever import OntologyRetriever
from medtext2kg.schemas.graph import GraphIR


class R3RetrievalEvaluationError(ValueError):
    pass


class R3RetrievalSealedTestError(PermissionError):
    pass


@dataclass(frozen=True, slots=True)
class EvaluationSample:
    sample_id: str
    source_dataset_id: str
    split: str
    text: str
    gold_graph: GraphIR
    difficulty_tags: tuple[str, ...] = ()
    shift_family: str | None = None
    shift_type: str | None = None


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    records: tuple[RetrievalEvaluationRecord, ...]
    manifest: RetrievalEvaluationManifest
    output_bytes: bytes


def authorize_evaluation_split(split: str) -> None:
    if split == "test":
        raise R3RetrievalSealedTestError(
            "R3 final test is sealed; retrieval evaluation has no test bypass"
        )
    if split not in {"train", "validation"}:
        raise R3RetrievalEvaluationError(f"Unsupported split: {split!r}")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_evaluation_samples(
    path: str | Path,
    *,
    source_dataset_id: str,
    split: str,
) -> Iterator[EvaluationSample]:
    authorize_evaluation_split(split)
    if source_dataset_id == "r3_hard_dataset_v1":
        for record in load_r3_dataset_jsonl(path):
            if record.split != split:
                raise R3RetrievalEvaluationError(
                    f"Source record {record.sample_id!r} has split {record.split!r}"
                )
            yield EvaluationSample(
                sample_id=record.sample_id,
                source_dataset_id=record.dataset_id,
                split=record.split,
                text=record.text,
                gold_graph=record.gold_graph,
                difficulty_tags=tuple(tag.value for tag in record.difficulty_tags),
            )
    elif source_dataset_id == "r3_ood_evaluation_v1":
        for record in load_ood_jsonl(path):
            if record.split != split:
                raise R3RetrievalEvaluationError(
                    f"Source record {record.sample_id!r} has split {record.split!r}"
                )
            yield EvaluationSample(
                sample_id=record.sample_id,
                source_dataset_id=record.dataset_id,
                split=record.split,
                text=record.text,
                gold_graph=record.gold_graph,
                shift_family=record.shift_family.value,
                shift_type=record.shift_type,
            )
    else:
        raise R3RetrievalEvaluationError(f"Unknown source dataset: {source_dataset_id!r}")


def extract_gold_targets(graph: GraphIR) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract schema-level entity and relation targets solely from Gold GraphIR."""
    entities = tuple(sorted({entity.type for entity in graph.entities}))
    relations = tuple(sorted({relation.relation for relation in graph.relations}))
    if not entities and not relations:
        raise R3RetrievalEvaluationError("Gold GraphIR contains no retrieval targets")
    return entities, relations


def _metric_map(targets: tuple[str, ...], ranked: tuple[str, ...]) -> dict[str, bool]:
    return {str(k): hit_at_k(targets, ranked, k) for k in (1, 3, 5)}


def _covered_metric_map(
    targets: tuple[str, ...], ranked: tuple[str, ...]
) -> dict[str, bool | None]:
    if not targets:
        return {str(k): None for k in (1, 3, 5)}
    return {str(k): hit_at_k(targets, ranked, k) for k in (1, 3, 5)}


def evaluate_sample(
    sample: EvaluationSample,
    *,
    condition: AblationCondition,
    retriever: OntologyRetriever,
    index_bundle_sha256: str,
) -> RetrievalEvaluationRecord:
    entity_targets, relation_targets = extract_gold_targets(sample.gold_graph)
    entity_vocabulary = {document.name for document in retriever.entity_index.documents}
    relation_vocabulary = {document.name for document in retriever.relation_index.documents}
    covered_entity_targets = tuple(
        target for target in entity_targets if target in entity_vocabulary
    )
    covered_relation_targets = tuple(
        target for target in relation_targets if target in relation_vocabulary
    )
    uncovered_entity_targets = tuple(
        target for target in entity_targets if target not in entity_vocabulary
    )
    uncovered_relation_targets = tuple(
        target for target in relation_targets if target not in relation_vocabulary
    )
    try:
        output = retrieve_for_condition(
            retriever,
            sample.text,
            condition,
            index_bundle_sha256=index_bundle_sha256,
        )
        runtime_failed = False
        runtime_failure_reason = None
        entities = output.entities
        relations = output.relations
        provenance = output.provenance
    except R3RetrievalAblationError as exc:
        runtime_failed = True
        runtime_failure_reason = str(exc)
        entities = ()
        relations = ()
        provenance = RetrievalProvenance(
            index_bundle_sha256=index_bundle_sha256,
            strategy=f"failed:{condition.value}",
            embedding_model=None,
            entity_retrieval_enabled=False,
            relation_retrieval_enabled=False,
            ontology_postprocessing_enabled=False,
        )
    entity_names = tuple(item.name for item in entities)
    relation_names = tuple(item.name for item in relations)
    entity_hits = _metric_map(entity_targets, entity_names)
    relation_hits = _metric_map(relation_targets, relation_names)
    covered_entity_hits = _covered_metric_map(covered_entity_targets, entity_names)
    covered_relation_hits = _covered_metric_map(covered_relation_targets, relation_names)
    return RetrievalEvaluationRecord(
        sample_id=sample.sample_id,
        source_dataset_id=sample.source_dataset_id,
        split=sample.split,
        condition=condition,
        difficulty_tags=sample.difficulty_tags,
        shift_family=sample.shift_family,
        shift_type=sample.shift_type,
        gold_entity_targets=entity_targets,
        gold_relation_types=relation_targets,
        entity_gold_target_count=len(entity_targets),
        relation_gold_target_count=len(relation_targets),
        entity_index_covered_target_count=len(covered_entity_targets),
        relation_index_covered_target_count=len(covered_relation_targets),
        entity_index_coverage=(
            len(covered_entity_targets) / len(entity_targets) if entity_targets else None
        ),
        relation_index_coverage=(
            len(covered_relation_targets) / len(relation_targets) if relation_targets else None
        ),
        has_uncovered_entity_target=bool(uncovered_entity_targets),
        has_uncovered_relation_target=bool(uncovered_relation_targets),
        uncovered_entity_targets=uncovered_entity_targets,
        uncovered_relation_targets=uncovered_relation_targets,
        retrieved_entities=entities,
        retrieved_relations=relations,
        entity_hit_at_k=entity_hits,
        relation_hit_at_k=relation_hits,
        entity_mrr=reciprocal_rank(entity_targets, entity_names),
        relation_mrr=reciprocal_rank(relation_targets, relation_names),
        entity_covered_target_hit_at_k=covered_entity_hits,
        relation_covered_target_hit_at_k=covered_relation_hits,
        entity_covered_target_mrr=(
            reciprocal_rank(covered_entity_targets, entity_names)
            if covered_entity_targets
            else None
        ),
        relation_covered_target_mrr=(
            reciprocal_rank(covered_relation_targets, relation_names)
            if covered_relation_targets
            else None
        ),
        joint_success_at_k={
            key: entity_hits[key] and relation_hits[key] for key in ("1", "3", "5")
        },
        retrieval_runtime_failed=runtime_failed,
        runtime_failure_reason=runtime_failure_reason,
        latency_ms=None,
        retrieval_provenance=provenance,
        schema_version=SCHEMA_VERSION,
    )


def serialize_evaluation_records(records: Iterable[RetrievalEvaluationRecord]) -> bytes:
    return b"".join(
        canonical_json_bytes(record.model_dump(mode="json", exclude={"latency_ms"}))
        for record in records
    )


def validate_evaluation_records(records: Iterable[RetrievalEvaluationRecord]) -> None:
    items = tuple(records)
    keys = [(item.sample_id, item.condition.value) for item in items]
    if len(keys) != len(set(keys)):
        raise R3RetrievalEvaluationError("Duplicate sample-condition result key")
    if any(not item.sample_id.strip() for item in items):
        raise R3RetrievalEvaluationError("Evaluation result has a missing sample ID")
    for item in items:
        for candidates in (item.retrieved_entities, item.retrieved_relations):
            if tuple(candidate.rank for candidate in candidates) != tuple(
                range(1, len(candidates) + 1)
            ):
                raise R3RetrievalEvaluationError("Retrieved candidate ranks are malformed")


def evaluate_samples(
    samples: Iterable[EvaluationSample],
    *,
    condition: AblationCondition,
    retriever: OntologyRetriever,
    config: R3RetrievalAblationConfig,
    source_artifact_sha256: str,
    config_sha256: str,
    index_bundle_sha256: str,
    limit: int | None = None,
) -> EvaluationResult:
    if condition not in config.conditions:
        raise R3RetrievalEvaluationError(f"Unknown configured condition: {condition}")
    if limit is not None and limit <= 0:
        raise R3RetrievalEvaluationError("limit must be positive")
    ordered = tuple(sorted(samples, key=lambda item: item.sample_id))
    if limit is not None:
        ordered = ordered[:limit]
    if not ordered:
        raise R3RetrievalEvaluationError("At least one evaluation sample is required")
    source_ids = {sample.source_dataset_id for sample in ordered}
    splits = {sample.split for sample in ordered}
    if len(source_ids) != 1 or len(splits) != 1:
        raise R3RetrievalEvaluationError("One evaluation run must use one source and split")
    source_dataset_id = next(iter(source_ids))
    split = next(iter(splits))
    expected_source_hash = config.source_dataset_policy.frozen_artifact_sha256.get(
        f"{source_dataset_id}/{split}"
    )
    if expected_source_hash is None or expected_source_hash != source_artifact_sha256:
        raise R3RetrievalEvaluationError("Frozen source artifact identity mismatch")
    records = tuple(
        evaluate_sample(
            sample,
            condition=condition,
            retriever=retriever,
            index_bundle_sha256=index_bundle_sha256,
        )
        for sample in ordered
    )
    validate_evaluation_records(records)
    output_bytes = serialize_evaluation_records(records)
    ordered_keys = "\n".join(
        f"{record.sample_id}\0{record.condition.value}" for record in records
    ).encode()
    manifest = RetrievalEvaluationManifest(
        evaluation_id=EVALUATION_ID,
        benchmark_id=BENCHMARK_ID,
        ontology_id=ONTOLOGY_ID,
        schema_version=SCHEMA_VERSION,
        seed=SEED,
        source_dataset_id=source_dataset_id,
        split=split,
        condition=condition,
        source_artifact_sha256=source_artifact_sha256,
        config_sha256=config_sha256,
        index_bundle_sha256=index_bundle_sha256,
        ordered_sample_condition_sha256=hashlib.sha256(ordered_keys).hexdigest(),
        output_sha256=hashlib.sha256(output_bytes).hexdigest(),
        record_count=len(records),
        retrieval_runtime_failure_count=sum(record.retrieval_runtime_failed for record in records),
        index_entity_vocabulary=tuple(
            sorted(document.name for document in retriever.entity_index.documents)
        ),
        index_relation_vocabulary=tuple(
            sorted(document.name for document in retriever.relation_index.documents)
        ),
        index_entity_target_coverage_count=sum(
            record.entity_index_covered_target_count for record in records
        ),
        index_relation_target_coverage_count=sum(
            record.relation_index_covered_target_count for record in records
        ),
        index_uncovered_entity_target_count=sum(
            len(record.uncovered_entity_targets) for record in records
        ),
        index_uncovered_relation_target_count=sum(
            len(record.uncovered_relation_targets) for record in records
        ),
    )
    return EvaluationResult(records=records, manifest=manifest, output_bytes=output_bytes)


def load_evaluation_jsonl(path: str | Path) -> Iterator[RetrievalEvaluationRecord]:
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                yield RetrievalEvaluationRecord.model_validate_json(line)
            except ValidationError as exc:
                raise R3RetrievalEvaluationError(
                    f"Malformed retrieval result at {path}:{line_number}: {exc}"
                ) from exc


def write_evaluation_outputs(
    result: EvaluationResult,
    *,
    output_path: str | Path,
    manifest_path: str | Path,
    overwrite: bool = False,
) -> None:
    output = Path(output_path)
    manifest = Path(manifest_path)
    if output.resolve() == manifest.resolve():
        raise R3RetrievalEvaluationError("Result and manifest paths must differ")
    if not overwrite and (output.exists() or manifest.exists()):
        raise FileExistsError("Refusing to overwrite retrieval evaluation outputs")
    atomic_write_bytes(output, result.output_bytes, overwrite=overwrite)
    atomic_write_bytes(manifest, canonical_json_bytes(result.manifest), overwrite=overwrite)


def load_validate_results(paths: Iterable[str | Path]) -> tuple[RetrievalEvaluationRecord, ...]:
    records: list[RetrievalEvaluationRecord] = []
    for path in paths:
        records.extend(load_evaluation_jsonl(path))
    validate_evaluation_records(records)
    return tuple(records)
