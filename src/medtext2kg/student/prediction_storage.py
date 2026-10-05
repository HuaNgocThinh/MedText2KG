"""Fail-closed, ordered, atomic checkpoints for R2-06 Student predictions."""

from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from pydantic import ValidationError

from medtext2kg.student.io import atomic_write_bytes, jsonl_bytes
from medtext2kg.student.models import StudentPrediction


class StudentPredictionCheckpointError(ValueError):
    """An existing Student prediction checkpoint is malformed or ambiguous."""


class StudentPredictionStore:
    """Maintain one prediction per requested sample in canonical input order."""

    def __init__(
        self,
        path: str | Path,
        sample_ids: Iterable[str],
        *,
        resume: bool,
    ) -> None:
        self.path = Path(path)
        self._sample_ids = tuple(sample_ids)
        duplicates = sorted(
            sample_id for sample_id, count in Counter(self._sample_ids).items() if count > 1
        )
        if duplicates:
            raise StudentPredictionCheckpointError(
                f"Inference input contains duplicate sample_id values: {duplicates[:5]}"
            )
        self._sample_id_set = set(self._sample_ids)
        self._records = self._load() if resume else {}

    def _load(self) -> dict[str, StudentPrediction]:
        if not self.path.exists():
            return {}
        records: dict[str, StudentPrediction] = {}
        try:
            with self.path.open("r", encoding="utf-8") as source:
                for line_number, line in enumerate(source, start=1):
                    if not line.strip():
                        continue
                    record = StudentPrediction.model_validate_json(line)
                    if record.sample_id in records:
                        raise StudentPredictionCheckpointError(
                            f"Duplicate sample_id {record.sample_id!r} in {self.path}:{line_number}"
                        )
                    if record.sample_id not in self._sample_id_set:
                        raise StudentPredictionCheckpointError(
                            f"Unknown sample_id {record.sample_id!r} in {self.path}:{line_number}"
                        )
                    records[record.sample_id] = record
        except StudentPredictionCheckpointError:
            raise
        except (OSError, UnicodeError, ValidationError) as exc:
            raise StudentPredictionCheckpointError(
                f"Unable to load Student prediction checkpoint from {self.path}: {exc}"
            ) from exc
        return records

    def __len__(self) -> int:
        return len(self._records)

    def contains(self, sample_id: str) -> bool:
        return sample_id in self._records

    def ordered_predictions(self) -> list[StudentPrediction]:
        return [
            self._records[sample_id] for sample_id in self._sample_ids if sample_id in self._records
        ]

    def reset(self) -> None:
        """Start a fresh run with an atomically written empty checkpoint."""
        atomic_write_bytes(self.path, b"")
        self._records = {}

    def checkpoint(self, prediction: StudentPrediction) -> None:
        """Atomically add one completed prediction without overwriting an existing one."""
        validated = StudentPrediction.model_validate(prediction)
        if validated.sample_id not in self._sample_id_set:
            raise StudentPredictionCheckpointError(
                f"Prediction sample_id {validated.sample_id!r} is not in the requested input"
            )
        if validated.sample_id in self._records:
            raise StudentPredictionCheckpointError(
                f"Prediction sample_id {validated.sample_id!r} is already checkpointed"
            )
        next_records = dict(self._records)
        next_records[validated.sample_id] = validated
        ordered = [
            next_records[sample_id] for sample_id in self._sample_ids if sample_id in next_records
        ]
        atomic_write_bytes(self.path, jsonl_bytes(ordered))
        self._records = next_records
