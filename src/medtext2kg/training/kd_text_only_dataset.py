"""Deterministic R2-08 text-only KD ablation dataset derivation."""

import json
from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from medtext2kg.student.io import (
    atomic_write_bytes,
    atomic_write_json,
    bytes_sha256,
    file_sha256,
    jsonl_bytes,
    stable_json,
)
from medtext2kg.student.kd_prompts import STUDENT_KD_PROMPT_VERSION
from medtext2kg.student.kd_text_only_models import (
    StudentKDTextOnlyDatasetManifest,
    StudentKDTextOnlyDatasetPreparation,
)
from medtext2kg.student.kd_text_only_prompts import (
    STUDENT_KD_TEXT_ONLY_FORMATTER_VERSION,
    STUDENT_KD_TEXT_ONLY_PROMPT_VERSION,
    build_student_kd_text_only_messages,
)
from medtext2kg.student.models import SourceDatasetReference, StudentMessage, StudentSFTRecord
from medtext2kg.student.parser import StudentOutputError, parse_student_graph
from medtext2kg.training.kd_dataset import load_student_kd_jsonl

FROZEN_R2_07_KD_SHA256 = "656da837aa7b768714ac67e2ad1f7ce94bb0160bbaabad287bbb2644cc4dbce2"
EXPECTED_TEXT_ONLY_KD_COUNT = 1588
_MEDICAL_TEXT_PREFIX = "Medical text:\n"
_ONTOLOGY_CONTEXT_SEPARATOR = "\n\nOntology schema context"


class StudentKDTextOnlyDatasetError(ValueError):
    """Text-only KD derivation would violate frozen source or target identity."""


def build_student_kd_text_only_records(
    source_records: Iterable[StudentSFTRecord],
) -> list[StudentSFTRecord]:
    """Remove only ontology context while preserving source order and target text."""
    source = [StudentSFTRecord.model_validate(record) for record in source_records]
    if not source:
        raise StudentKDTextOnlyDatasetError("At least one frozen R2-07 record is required")
    ids = [record.sample_id for record in source]
    duplicates = sorted(item for item, count in Counter(ids).items() if count > 1)
    if duplicates:
        raise StudentKDTextOnlyDatasetError(f"Duplicate source sample IDs: {duplicates[:5]}")

    output: list[StudentSFTRecord] = []
    for record in source:
        if record.prompt_version != STUDENT_KD_PROMPT_VERSION:
            raise StudentKDTextOnlyDatasetError(
                f"Unexpected source prompt version for {record.sample_id!r}"
            )
        medical_text = _extract_medical_text(record)
        target_text = record.messages[2].content
        try:
            target = parse_student_graph(target_text)
        except StudentOutputError as exc:
            raise StudentKDTextOnlyDatasetError(
                f"Malformed frozen Teacher target for {record.sample_id!r}: {exc}"
            ) from exc
        if target.document_id is not None:
            raise StudentKDTextOnlyDatasetError(
                f"Frozen Teacher target document_id is not null for {record.sample_id!r}"
            )
        messages = build_student_kd_text_only_messages(medical_text)
        messages.append(StudentMessage(role="assistant", content=target_text))
        row = StudentSFTRecord(
            sample_id=record.sample_id,
            prompt_version=STUDENT_KD_TEXT_ONLY_PROMPT_VERSION,
            messages=messages,
        )
        if row.messages[2].content != target_text:
            raise StudentKDTextOnlyDatasetError(
                f"Teacher target changed for source record {record.sample_id!r}"
            )
        output.append(row)
    return output


def prepare_student_kd_text_only_dataset(
    *,
    source_dataset_path: str | Path,
    source_manifest_path: str | Path,
    output_path: str | Path,
    manifest_output_path: str | Path,
    timestamp: datetime | None = None,
) -> StudentKDTextOnlyDatasetPreparation:
    source_path = Path(source_dataset_path)
    source_manifest = Path(source_manifest_path)
    output = Path(output_path)
    manifest_output = Path(manifest_output_path)
    if output.resolve() in {source_path.resolve(), source_manifest.resolve()} or (
        manifest_output.resolve()
        in {
            source_path.resolve(),
            source_manifest.resolve(),
            output.resolve(),
        }
    ):
        raise StudentKDTextOnlyDatasetError("Text-only outputs must not overwrite frozen sources")
    source_sha = file_sha256(source_path)
    if source_sha != FROZEN_R2_07_KD_SHA256:
        raise StudentKDTextOnlyDatasetError(
            f"Frozen R2-07 KD SHA mismatch: {source_sha}; expected {FROZEN_R2_07_KD_SHA256}"
        )
    try:
        source_manifest_payload = json.loads(source_manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise StudentKDTextOnlyDatasetError(f"Invalid frozen R2-07 manifest: {exc}") from exc
    if source_manifest_payload.get("output_sha256") != source_sha:
        raise StudentKDTextOnlyDatasetError("Frozen R2-07 manifest does not identify its dataset")

    source_records = list(load_student_kd_jsonl(source_path))
    if len(source_records) != EXPECTED_TEXT_ONLY_KD_COUNT:
        raise StudentKDTextOnlyDatasetError(
            f"Expected {EXPECTED_TEXT_ONLY_KD_COUNT} frozen records; received {len(source_records)}"
        )
    records = build_student_kd_text_only_records(source_records)
    content = jsonl_bytes(records)
    output_sha = bytes_sha256(content)
    sample_ids = [record.sample_id for record in records]
    manifest = StudentKDTextOnlyDatasetManifest(
        formatter_version=STUDENT_KD_TEXT_ONLY_FORMATTER_VERSION,
        source_kd_dataset=SourceDatasetReference(path=str(source_path), sha256=source_sha),
        source_kd_manifest=SourceDatasetReference(
            path=str(source_manifest), sha256=file_sha256(source_manifest)
        ),
        sample_count=len(records),
        ordered_sample_ids_sha256=bytes_sha256(stable_json(sample_ids).encode("utf-8")),
        teacher_target_preserved_count=sum(
            source.messages[2].content == derived.messages[2].content
            for source, derived in zip(source_records, records, strict=True)
        ),
        output_path=str(output),
        output_sha256=output_sha,
        created_at=timestamp or datetime.now(timezone.utc),
    )
    if file_sha256(source_path) != source_sha:
        raise StudentKDTextOnlyDatasetError("Frozen R2-07 KD dataset changed during derivation")
    atomic_write_bytes(output, content)
    atomic_write_json(manifest_output, manifest)
    return StudentKDTextOnlyDatasetPreparation(records=tuple(records), manifest=manifest)


def load_student_kd_text_only_jsonl(path: str | Path) -> Iterator[StudentSFTRecord]:
    dataset_path = Path(path)
    with dataset_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = StudentSFTRecord.model_validate_json(line)
            except ValidationError as exc:
                raise StudentKDTextOnlyDatasetError(
                    f"Invalid text-only KD record at {dataset_path}:{line_number}: {exc}"
                ) from exc
            if record.prompt_version != STUDENT_KD_TEXT_ONLY_PROMPT_VERSION:
                raise StudentKDTextOnlyDatasetError(
                    f"Unexpected text-only KD prompt at {dataset_path}:{line_number}"
                )
            yield record


def verify_prepared_student_kd_text_only_dataset(
    dataset_path: str | Path,
    manifest_path: str | Path,
) -> tuple[list[StudentSFTRecord], StudentKDTextOnlyDatasetManifest]:
    try:
        manifest = StudentKDTextOnlyDatasetManifest.model_validate_json(
            Path(manifest_path).read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, ValidationError) as exc:
        raise StudentKDTextOnlyDatasetError(f"Invalid text-only KD manifest: {exc}") from exc
    if file_sha256(dataset_path) != manifest.output_sha256:
        raise StudentKDTextOnlyDatasetError("Text-only KD dataset checksum mismatch")
    records = list(load_student_kd_text_only_jsonl(dataset_path))
    if len(records) != manifest.sample_count:
        raise StudentKDTextOnlyDatasetError("Text-only KD record count mismatch")
    digest = bytes_sha256(stable_json([record.sample_id for record in records]).encode("utf-8"))
    if digest != manifest.ordered_sample_ids_sha256:
        raise StudentKDTextOnlyDatasetError("Text-only KD sample order digest mismatch")
    return records, manifest


def _extract_medical_text(record: StudentSFTRecord) -> str:
    user_content = record.messages[1].content
    if not user_content.startswith(_MEDICAL_TEXT_PREFIX):
        raise StudentKDTextOnlyDatasetError(
            f"Frozen KD user message lacks medical-text prefix for {record.sample_id!r}"
        )
    payload = user_content[len(_MEDICAL_TEXT_PREFIX) :]
    try:
        medical_text, _context = payload.split(_ONTOLOGY_CONTEXT_SEPARATOR, maxsplit=1)
    except ValueError as exc:
        raise StudentKDTextOnlyDatasetError(
            f"Frozen KD user message lacks ontology boundary for {record.sample_id!r}"
        ) from exc
    if not medical_text:
        raise StudentKDTextOnlyDatasetError(
            f"Frozen KD medical text is empty for {record.sample_id!r}"
        )
    return medical_text
