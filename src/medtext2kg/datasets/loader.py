"""Manifest and canonical JSONL input/output helpers."""

from collections.abc import Iterable, Iterator
from pathlib import Path

import yaml
from pydantic import ValidationError

from medtext2kg.datasets.models import DatasetManifest, DatasetSample


class DatasetManifestLoadError(ValueError):
    """A manifest could not be read or did not satisfy its typed contract."""


def load_dataset_manifest(path: str | Path) -> DatasetManifest:
    manifest_path = Path(path)
    try:
        payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        return DatasetManifest.model_validate(payload)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise DatasetManifestLoadError(
            f"Unable to load dataset manifest from {manifest_path}: {exc}"
        ) from exc


def write_dataset_jsonl(samples: Iterable[DatasetSample], path: str | Path) -> int:
    """Validate and write one canonical sample per UTF-8 JSONL line."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as output:
        for sample in samples:
            validated = DatasetSample.model_validate(sample)
            output.write(validated.model_dump_json(exclude_none=False))
            output.write("\n")
            written += 1
    return written


def load_dataset_jsonl(path: str | Path) -> Iterator[DatasetSample]:
    """Read canonical samples and identify malformed JSONL by line number."""
    input_path = Path(path)
    with input_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                yield DatasetSample.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid canonical dataset JSONL at {input_path}:{line_number}: {exc}"
                ) from exc
