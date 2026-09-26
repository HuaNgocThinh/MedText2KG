"""Crash-safe JSONL checkpoints for distillation generation."""

import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

from pydantic import ValidationError

from medtext2kg.distillation.models import DistillationRecord, GenerationStatistics


class DistillationStoreError(ValueError):
    """An existing checkpoint is malformed or ambiguous."""


class DistillationRecordStore:
    """Maintain exactly one active record per sample ID using atomic snapshots."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._records = self._load()

    def _load(self) -> dict[str, DistillationRecord]:
        if not self.path.exists():
            return {}
        records: dict[str, DistillationRecord] = {}
        try:
            with self.path.open("r", encoding="utf-8") as source:
                for line_number, line in enumerate(source, start=1):
                    if not line.strip():
                        continue
                    record = DistillationRecord.model_validate_json(line)
                    if record.sample_id in records:
                        raise DistillationStoreError(
                            f"Duplicate sample_id {record.sample_id!r} in {self.path}:{line_number}"
                        )
                    records[record.sample_id] = record
        except DistillationStoreError:
            raise
        except (OSError, UnicodeError, ValidationError) as exc:
            raise DistillationStoreError(
                f"Unable to load distillation checkpoint from {self.path}: {exc}"
            ) from exc
        return records

    def __len__(self) -> int:
        return len(self._records)

    def get(self, sample_id: str) -> DistillationRecord | None:
        return self._records.get(sample_id)

    def records(self) -> list[DistillationRecord]:
        return list(self._records.values())

    def upsert(self, record: DistillationRecord) -> None:
        """Atomically add or replace one record without exposing partial JSONL."""
        validated = DistillationRecord.model_validate(record)
        next_records = dict(self._records)
        next_records[validated.sample_id] = validated
        _atomic_write_jsonl(next_records.values(), self.path)
        self._records = next_records


def _atomic_write_jsonl(records: Iterable[DistillationRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as output:
            for record in records:
                output.write(record.model_dump_json(exclude_none=False))
                output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def write_generation_statistics(
    statistics: GenerationStatistics,
    path: str | Path,
) -> None:
    """Atomically update statistics alongside the durable record checkpoint."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as output:
            output.write(statistics.model_dump_json(indent=2, exclude_none=True))
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, output_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
