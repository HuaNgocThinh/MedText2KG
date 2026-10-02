"""Frozen-input preparation for the deterministic R2-06 Student SFT dataset."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from medtext2kg.datasets.loader import load_dataset_jsonl
from medtext2kg.datasets.models import DatasetSample
from medtext2kg.distillation.filtering_models import AcceptedRecord
from medtext2kg.student.formatter import (
    StudentDatasetError,
    audit_student_records,
    build_student_records,
)
from medtext2kg.student.io import (
    atomic_write_bytes,
    atomic_write_json,
    bytes_sha256,
    file_sha256,
    jsonl_bytes,
)
from medtext2kg.student.models import (
    DatasetAuditResult,
    SourceDatasetReference,
    StudentDatasetManifest,
    StudentSFTRecord,
    TargetSanitizationPolicy,
)
from medtext2kg.student.prompts import STUDENT_SFT_PROMPT_VERSION

OFFICIAL_TRAIN_COUNT = 1588
OFFICIAL_VALIDATION_COUNT = 208
OFFICIAL_TEST_COUNT = 204


class FrozenFileDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class FrozenFileSet(BaseModel):
    model_config = ConfigDict(extra="allow")

    accepted_records: FrozenFileDefinition


class FrozenPolicy(BaseModel):
    model_config = ConfigDict(extra="allow")

    status: str
    do_not_overwrite: bool


class FrozenDistillationManifest(BaseModel):
    model_config = ConfigDict(extra="allow")

    split: str
    sample_count: int = Field(gt=0)
    accepted_count: int = Field(gt=0)
    files: FrozenFileSet
    freeze: FrozenPolicy


@dataclass(frozen=True)
class StudentDatasetPreparation:
    records: tuple[StudentSFTRecord, ...]
    audit: DatasetAuditResult
    manifest: StudentDatasetManifest


def load_frozen_manifest(path: str | Path) -> FrozenDistillationManifest:
    manifest_path = Path(path)
    try:
        payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        manifest = FrozenDistillationManifest.model_validate(payload)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise StudentDatasetError(f"Unable to load frozen manifest {manifest_path}: {exc}") from exc
    if manifest.split != "train":
        raise StudentDatasetError("Frozen distillation manifest must describe the train split")
    if manifest.freeze.status != "frozen" or not manifest.freeze.do_not_overwrite:
        raise StudentDatasetError("Distillation manifest is not marked frozen and read-only")
    if manifest.sample_count != manifest.accepted_count:
        raise StudentDatasetError("Frozen sample_count and accepted_count must match")
    return manifest


def load_accepted_jsonl(path: str | Path) -> Iterator[AcceptedRecord]:
    accepted_path = Path(path)
    with accepted_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                yield AcceptedRecord.model_validate_json(line)
            except ValidationError as exc:
                raise StudentDatasetError(
                    f"Invalid accepted record at {accepted_path}:{line_number}: {exc}"
                ) from exc


def load_student_jsonl(path: str | Path) -> Iterator[StudentSFTRecord]:
    dataset_path = Path(path)
    with dataset_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                yield StudentSFTRecord.model_validate_json(line)
            except ValidationError as exc:
                raise StudentDatasetError(
                    f"Invalid Student SFT record at {dataset_path}:{line_number}: {exc}"
                ) from exc


def prepare_student_dataset(
    *,
    train_path: str | Path,
    accepted_path: str | Path,
    frozen_manifest_path: str | Path,
    validation_path: str | Path,
    test_path: str | Path,
    output_path: str | Path,
    manifest_output_path: str | Path,
    verify_only: bool = False,
    enforce_official_counts: bool = True,
    timestamp: Callable[[], datetime] | None = None,
) -> StudentDatasetPreparation:
    """Validate frozen inputs, derive text-only rows, audit, and atomically write outputs."""
    paths = [
        Path(train_path),
        Path(accepted_path),
        Path(frozen_manifest_path),
        Path(validation_path),
        Path(test_path),
    ]
    output_paths = [Path(output_path), Path(manifest_output_path)]
    if {path.resolve() for path in paths} & {path.resolve() for path in output_paths}:
        raise StudentDatasetError("Student outputs must not overwrite source or frozen files")

    frozen = load_frozen_manifest(frozen_manifest_path)
    accepted_hash = file_sha256(accepted_path)
    if accepted_hash != frozen.files.accepted_records.sha256:
        raise StudentDatasetError(
            "Accepted dataset SHA-256 does not match the frozen distillation manifest"
        )

    train_hash = file_sha256(train_path)
    validation_hash = file_sha256(validation_path)
    test_hash = file_sha256(test_path)
    frozen_manifest_hash = file_sha256(frozen_manifest_path)
    train = list(load_dataset_jsonl(train_path))
    validation = list(load_dataset_jsonl(validation_path))
    test = list(load_dataset_jsonl(test_path))
    accepted = list(load_accepted_jsonl(accepted_path))

    _require_split(train, "train")
    _require_split(validation, "validation")
    _require_split(test, "test")
    if len(train) != frozen.sample_count or len(accepted) != frozen.accepted_count:
        raise StudentDatasetError(
            f"Train and accepted counts must match the frozen manifest count {frozen.sample_count}"
        )
    if enforce_official_counts:
        counts = (len(train), len(validation), len(test))
        expected = (OFFICIAL_TRAIN_COUNT, OFFICIAL_VALIDATION_COUNT, OFFICIAL_TEST_COUNT)
        if counts != expected:
            raise StudentDatasetError(
                f"Official split counts must be train/validation/test={expected}, received {counts}"
            )

    records = build_student_records(train, accepted)
    audit = audit_student_records(
        records,
        train_ids={sample.id for sample in train},
        validation_ids={sample.id for sample in validation},
        test_ids={sample.id for sample in test},
        expected_count=frozen.sample_count,
    )
    content = jsonl_bytes(records)
    derived_hash = bytes_sha256(content)
    now = timestamp or (lambda: datetime.now(timezone.utc))
    manifest = StudentDatasetManifest(
        dataset_count=len(records),
        input_accepted_sha256=accepted_hash,
        derived_dataset_sha256=derived_hash,
        prompt_version=STUDENT_SFT_PROMPT_VERSION,
        source_train=SourceDatasetReference(path=str(train_path), sha256=train_hash),
        frozen_manifest=SourceDatasetReference(
            path=str(frozen_manifest_path), sha256=frozen_manifest_hash
        ),
        validation_dataset=SourceDatasetReference(
            path=str(validation_path), sha256=validation_hash
        ),
        test_dataset=SourceDatasetReference(path=str(test_path), sha256=test_hash),
        created_at=now(),
        target_sanitization=TargetSanitizationPolicy(),
    )

    if file_sha256(accepted_path) != accepted_hash:
        raise StudentDatasetError("Frozen accepted dataset changed during preparation")
    if file_sha256(train_path) != train_hash:
        raise StudentDatasetError("Authoritative train dataset changed during preparation")
    if not verify_only:
        atomic_write_bytes(output_path, content)
        atomic_write_json(manifest_output_path, manifest)
    return StudentDatasetPreparation(records=tuple(records), audit=audit, manifest=manifest)


def verify_prepared_dataset(
    dataset_path: str | Path,
    manifest_path: str | Path,
) -> tuple[list[StudentSFTRecord], StudentDatasetManifest]:
    try:
        manifest = StudentDatasetManifest.model_validate_json(
            Path(manifest_path).read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, ValidationError) as exc:
        raise StudentDatasetError(f"Invalid Student dataset manifest: {exc}") from exc
    actual_hash = file_sha256(dataset_path)
    if actual_hash != manifest.derived_dataset_sha256:
        raise StudentDatasetError("Prepared Student dataset checksum does not match its manifest")
    records = list(load_student_jsonl(dataset_path))
    if len(records) != manifest.dataset_count:
        raise StudentDatasetError("Prepared Student dataset count does not match its manifest")
    if manifest.prompt_version != STUDENT_SFT_PROMPT_VERSION:
        raise StudentDatasetError("Prepared Student dataset prompt version is not student_sft_v1")
    return records, manifest


def _require_split(samples: list[DatasetSample], expected: str) -> None:
    if any(sample.split != expected for sample in samples):
        raise StudentDatasetError(f"Every sample in {expected}.jsonl must use split={expected!r}")
