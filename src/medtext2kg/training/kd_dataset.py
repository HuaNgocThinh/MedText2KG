"""Deterministic, leakage-safe R2-07 ontology-aware KD dataset preparation."""

from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from medtext2kg.datasets.loader import load_dataset_jsonl
from medtext2kg.datasets.models import DatasetSample
from medtext2kg.distillation.filtering_models import AcceptedRecord
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.retrieval.config import load_ontology_retrieval_config
from medtext2kg.retrieval.models import OntologyContext, OntologyRetrievalConfig
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.student.dataset import load_accepted_jsonl, load_frozen_manifest
from medtext2kg.student.io import (
    atomic_write_bytes,
    atomic_write_json,
    bytes_sha256,
    file_sha256,
    jsonl_bytes,
)
from medtext2kg.student.kd_formatter import StudentKDFormatError, format_student_kd_record
from medtext2kg.student.kd_models import (
    OntologyIndexReference,
    StudentKDDatasetManifest,
    StudentKDDatasetPreparation,
    StudentKDStatistics,
)
from medtext2kg.student.kd_prompts import (
    STUDENT_KD_FORMATTER_VERSION,
    STUDENT_KD_PROMPT_VERSION,
)
from medtext2kg.student.models import SourceDatasetReference, StudentSFTRecord
from medtext2kg.student.parser import StudentOutputError, parse_student_graph
from medtext2kg.validation.ontology_validator import OntologyValidator

DEFAULT_STUDENT_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_SEED = 42
_INDEX_FILENAMES = (
    "metadata.json",
    "entities.faiss",
    "entities.json",
    "relations.faiss",
    "relations.json",
)


class StudentKDDatasetError(ValueError):
    """R2-07 KD preparation violates source, retrieval, target, or leakage rules."""


class OntologyContextRetriever(Protocol):
    config: OntologyRetrievalConfig

    @property
    def embedding_dimension(self) -> int: ...

    def retrieve(self, text: str) -> OntologyContext: ...


def build_student_kd_records(
    train_samples: Iterable[DatasetSample],
    accepted_records: Iterable[AcceptedRecord],
    *,
    retriever: OntologyContextRetriever,
    limit: int | None = None,
    validator: OntologyValidator | None = None,
) -> tuple[list[StudentSFTRecord], StudentKDStatistics]:
    """Join in train order and retrieve schema context from sample.text only."""
    if limit is not None and limit <= 0:
        raise StudentKDDatasetError("limit must be a positive integer")
    train = [DatasetSample.model_validate(sample) for sample in train_samples]
    accepted = _validate_accepted_records(accepted_records)
    if not train:
        raise StudentKDDatasetError("At least one train sample is required")
    if any(sample.split != "train" for sample in train):
        received = sorted({sample.split for sample in train})
        raise StudentKDDatasetError(
            f"R2-07 KD preparation accepts train split only; received splits={received}"
        )

    train_ids = [sample.id for sample in train]
    accepted_ids = [record.sample_id for record in accepted]
    _reject_duplicates(train_ids, "train samples")
    _reject_duplicates(accepted_ids, "accepted Teacher records")
    train_by_id = {sample.id: sample for sample in train}
    unknown_accepted = sorted(set(accepted_ids) - set(train_ids))
    if unknown_accepted:
        raise StudentKDDatasetError(
            f"Accepted Teacher records contain unknown train IDs: {unknown_accepted[:5]}"
        )
    for record in accepted:
        sample = train_by_id[record.sample_id]
        if record.text != sample.text:
            raise StudentKDDatasetError(
                f"Accepted Teacher text differs from train text for {sample.id!r}"
            )

    selected = train[:limit] if limit is not None else train
    accepted_by_id = {record.sample_id: record for record in accepted}
    ontology_validator = validator or OntologyValidator(load_ontology())
    records: list[StudentSFTRecord] = []
    unmatched_count = 0
    for sample in selected:
        accepted_record = accepted_by_id.get(sample.id)
        if accepted_record is None:
            unmatched_count += 1
            continue
        teacher_graph = accepted_record.final_teacher_output
        if teacher_graph is None:
            raise StudentKDDatasetError(
                f"Accepted Teacher record {sample.id!r} lacks final_teacher_output"
            )
        if not isinstance(teacher_graph, GraphIR):
            raise StudentKDDatasetError(
                f"Accepted Teacher record {sample.id!r} has malformed final_teacher_output"
            )
        try:
            ontology_context = retriever.retrieve(sample.text)
        except Exception as exc:
            raise StudentKDDatasetError(
                f"Ontology retrieval failed for train sample {sample.id!r}: {exc}"
            ) from exc
        try:
            row = format_student_kd_record(
                sample_id=sample.id,
                medical_text=sample.text,
                ontology_context=ontology_context,
                teacher_graph=teacher_graph,
            )
            target = parse_student_graph(row.messages[2].content)
        except (StudentKDFormatError, StudentOutputError) as exc:
            raise StudentKDDatasetError(
                f"KD target formatting failed for train sample {sample.id!r}: {exc}"
            ) from exc
        validation = ontology_validator.validate(target)
        if not validation.is_valid:
            raise StudentKDDatasetError(
                f"Accepted Teacher target violates ontology for train sample {sample.id!r}"
            )
        if target.document_id is not None:
            raise StudentKDDatasetError(
                f"KD target document_id is not null for train sample {sample.id!r}"
            )
        records.append(row)

    if not records:
        raise StudentKDDatasetError("No matched accepted Teacher records were available for output")
    statistics = StudentKDStatistics(
        source_train_count=len(train),
        selected_train_count=len(selected),
        unselected_train_count=len(train) - len(selected),
        accepted_record_count=len(accepted),
        joined_record_count=len(records),
        unmatched_train_count=unmatched_count,
        output_record_count=len(records),
    )
    return records, statistics


def prepare_student_kd_dataset(
    *,
    train_path: str | Path,
    accepted_path: str | Path,
    frozen_manifest_path: str | Path,
    retrieval_config_path: str | Path,
    retrieval_index_dir: str | Path,
    output_path: str | Path,
    manifest_output_path: str | Path,
    retriever: OntologyContextRetriever,
    limit: int | None = None,
    planned_model_name: str = DEFAULT_STUDENT_MODEL,
    seed: int = DEFAULT_SEED,
    timestamp: Callable[[], datetime] | None = None,
    enforce_frozen_counts: bool = True,
) -> StudentKDDatasetPreparation:
    """Load frozen train/Teacher sources and atomically publish KD JSONL plus manifest."""
    source_paths = (
        Path(train_path),
        Path(accepted_path),
        Path(frozen_manifest_path),
        Path(retrieval_config_path),
    )
    outputs = (Path(output_path), Path(manifest_output_path))
    if outputs[0].resolve() == outputs[1].resolve():
        raise StudentKDDatasetError("KD dataset and manifest outputs must be different files")
    if {path.resolve() for path in source_paths} & {path.resolve() for path in outputs}:
        raise StudentKDDatasetError("KD outputs must not overwrite source or frozen files")

    frozen = load_frozen_manifest(frozen_manifest_path)
    source_hashes = {path: file_sha256(path) for path in source_paths}
    if source_hashes[Path(accepted_path)] != frozen.files.accepted_records.sha256:
        raise StudentKDDatasetError(
            "Accepted Teacher SHA-256 does not match the frozen distillation manifest"
        )
    retrieval_config = load_ontology_retrieval_config(retrieval_config_path)
    if retriever.config != retrieval_config:
        raise StudentKDDatasetError("Retriever config differs from the requested retrieval config")
    index_reference = build_ontology_index_reference(retrieval_index_dir, retriever=retriever)

    train = list(load_dataset_jsonl(train_path))
    accepted = list(load_accepted_jsonl(accepted_path))
    if enforce_frozen_counts and (
        len(train) != frozen.sample_count or len(accepted) != frozen.accepted_count
    ):
        raise StudentKDDatasetError(
            "Train and accepted counts do not match the frozen distillation manifest"
        )
    records, statistics = build_student_kd_records(
        train,
        accepted,
        retriever=retriever,
        limit=limit,
    )
    content = jsonl_bytes(records)
    output_hash = bytes_sha256(content)
    now = timestamp or (lambda: datetime.now(timezone.utc))
    manifest = StudentKDDatasetManifest(
        formatter_version=STUDENT_KD_FORMATTER_VERSION,
        source_train=SourceDatasetReference(
            path=str(train_path), sha256=source_hashes[Path(train_path)]
        ),
        accepted_teacher_source=SourceDatasetReference(
            path=str(accepted_path), sha256=source_hashes[Path(accepted_path)]
        ),
        frozen_distillation_manifest=SourceDatasetReference(
            path=str(frozen_manifest_path), sha256=source_hashes[Path(frozen_manifest_path)]
        ),
        retrieval_config=SourceDatasetReference(
            path=str(retrieval_config_path),
            sha256=source_hashes[Path(retrieval_config_path)],
        ),
        retrieval_index=index_reference,
        planned_model_name=planned_model_name,
        seed=seed,
        limit=limit,
        statistics=statistics,
        output_path=str(output_path),
        output_sha256=output_hash,
        created_at=now(),
    )

    for path, expected_hash in source_hashes.items():
        if file_sha256(path) != expected_hash:
            raise StudentKDDatasetError(f"Source changed during KD preparation: {path}")
    if build_ontology_index_reference(retrieval_index_dir, retriever=retriever) != index_reference:
        raise StudentKDDatasetError("Ontology retrieval index changed during KD preparation")
    atomic_write_bytes(output_path, content)
    atomic_write_json(manifest_output_path, manifest)
    return StudentKDDatasetPreparation(
        records=tuple(records),
        statistics=statistics,
        manifest=manifest,
    )


def build_ontology_index_reference(
    index_dir: str | Path,
    *,
    retriever: OntologyContextRetriever,
) -> OntologyIndexReference:
    directory = Path(index_dir)
    files = {name: directory / name for name in _INDEX_FILENAMES}
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise StudentKDDatasetError(f"Ontology index is missing required files: {missing}")
    return OntologyIndexReference(
        path=str(index_dir),
        metadata_sha256=file_sha256(files["metadata.json"]),
        entities_index_sha256=file_sha256(files["entities.faiss"]),
        entities_document_sha256=file_sha256(files["entities.json"]),
        relations_index_sha256=file_sha256(files["relations.faiss"]),
        relations_document_sha256=file_sha256(files["relations.json"]),
        embedding_model=retriever.config.embedding_model,
        embedding_dimension=retriever.embedding_dimension,
    )


def load_student_kd_jsonl(path: str | Path) -> Iterator[StudentSFTRecord]:
    dataset_path = Path(path)
    with dataset_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = StudentSFTRecord.model_validate_json(line)
            except ValidationError as exc:
                raise StudentKDDatasetError(
                    f"Invalid Student KD record at {dataset_path}:{line_number}: {exc}"
                ) from exc
            if record.prompt_version != STUDENT_KD_PROMPT_VERSION:
                raise StudentKDDatasetError(
                    f"Unexpected Student KD prompt version at {dataset_path}:{line_number}"
                )
            yield record


def verify_prepared_kd_dataset(
    dataset_path: str | Path,
    manifest_path: str | Path,
) -> tuple[list[StudentSFTRecord], StudentKDDatasetManifest]:
    try:
        manifest = StudentKDDatasetManifest.model_validate_json(
            Path(manifest_path).read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, ValidationError) as exc:
        raise StudentKDDatasetError(f"Invalid Student KD dataset manifest: {exc}") from exc
    if file_sha256(dataset_path) != manifest.output_sha256:
        raise StudentKDDatasetError("Student KD dataset checksum does not match its manifest")
    records = list(load_student_kd_jsonl(dataset_path))
    if len(records) != manifest.statistics.output_record_count:
        raise StudentKDDatasetError("Student KD record count does not match its manifest")
    return records, manifest


def _validate_accepted_records(records: Iterable[AcceptedRecord]) -> list[AcceptedRecord]:
    validated: list[AcceptedRecord] = []
    for position, record in enumerate(records, start=1):
        if getattr(record, "final_teacher_output", None) is None:
            raise StudentKDDatasetError(
                f"Accepted Teacher record at position {position} lacks final_teacher_output"
            )
        try:
            validated.append(AcceptedRecord.model_validate(record))
        except ValidationError as exc:
            raise StudentKDDatasetError(
                f"Malformed accepted Teacher record at position {position}: {exc}"
            ) from exc
    return validated


def _reject_duplicates(ids: list[str], label: str) -> None:
    duplicates = sorted(item for item, count in Counter(ids).items() if count > 1)
    if duplicates:
        raise StudentKDDatasetError(f"Duplicate IDs in {label}: {duplicates[:5]}")
