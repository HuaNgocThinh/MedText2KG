"""Atomic output writers for R2-05 accepted, rejected, and statistics files."""

import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel

from medtext2kg.distillation.filtering_models import (
    FilteringRunResult,
    FilteringStatistics,
)


def write_filtering_result(
    result: FilteringRunResult,
    *,
    accepted_path: str | Path,
    rejected_path: str | Path,
    statistics_path: str | Path,
) -> None:
    """Write complete typed outputs while enforcing one decision per sample ID."""
    accepted_ids = [record.sample_id for record in result.accepted]
    rejected_ids = [record.sample_id for record in result.rejected]
    all_ids = [*accepted_ids, *rejected_ids]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("a sample_id appears more than once across filtering outputs")
    _atomic_write_jsonl(result.accepted, Path(accepted_path))
    _atomic_write_jsonl(result.rejected, Path(rejected_path))
    _atomic_write_statistics(result.statistics, Path(statistics_path))


def _atomic_write_jsonl(records: Iterable[BaseModel], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            for record in records:
                output.write(record.model_dump_json(exclude_none=False))
                output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _atomic_write_statistics(statistics: FilteringStatistics, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            output.write(statistics.model_dump_json(indent=2, exclude_none=False))
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
