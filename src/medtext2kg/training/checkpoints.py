"""Crash-safe checkpoint discovery and compatibility for R2-06 Student SFT."""

import json
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from medtext2kg.student.io import atomic_write_json

CHECKPOINT_DIRECTORY_NAME = "checkpoints"
RUN_MANIFEST_FILENAME = "training_run_manifest.json"
_CHECKPOINT_PATTERN = re.compile(r"^checkpoint-(\d+)$")
_ADAPTER_WEIGHT_FILENAMES = ("adapter_model.safetensors", "adapter_model.bin")


class TrainingCheckpointError(RuntimeError):
    """Existing training state is incomplete, malformed, or incompatible."""


class TrainingRunManifest(BaseModel):
    """Immutable identity of a training run, written before its first optimizer step."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    experiment_id: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    requested_model_revision: str | None = None
    resolved_model_revision: str | None = None
    tokenizer_revision: str | None = None
    prompt_version: str = Field(min_length=1)
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    selected_sample_ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    seed: int
    sample_count: int = Field(gt=0)
    max_train_samples: int | None = Field(default=None, gt=0)
    max_seq_length: int = Field(gt=0)
    num_train_epochs: float = Field(gt=0)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    warmup_ratio: float = Field(ge=0, lt=1)
    per_device_train_batch_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    gradient_checkpointing: bool
    max_grad_norm: float = Field(gt=0)
    optimizer: str = Field(min_length=1)
    lora_r: int = Field(gt=0)
    lora_alpha: int = Field(gt=0)
    lora_dropout: float = Field(ge=0, lt=1)
    lora_target_modules: list[str] = Field(min_length=1)
    quantization_enabled: bool
    quantization_bits: Literal[4]
    quantization_type: Literal["nf4"]
    double_quant: bool
    compute_dtype_policy: Literal["auto", "bf16", "fp16"]
    resolved_runtime_dtype: str = Field(min_length=1)
    output_directory: str = Field(min_length=1)
    checkpoint_save_strategy: Literal["steps"]
    checkpoint_save_steps: int = Field(gt=0)
    checkpoint_save_total_limit: int = Field(ge=2)
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value

    @model_validator(mode="after")
    def validate_selected_sample_count(self) -> Self:
        if self.max_train_samples is not None and self.sample_count > self.max_train_samples:
            raise ValueError("sample_count cannot exceed max_train_samples")
        return self


@dataclass(frozen=True)
class TrainingCheckpoint:
    """Validated state for one numerically named Trainer checkpoint."""

    path: Path
    step: int | None
    complete: bool
    problems: tuple[str, ...] = ()


@dataclass(frozen=True)
class CheckpointDiscovery:
    """All discovered checkpoint directories and the newest complete one."""

    checkpoints: tuple[TrainingCheckpoint, ...]

    @property
    def complete(self) -> tuple[TrainingCheckpoint, ...]:
        return tuple(checkpoint for checkpoint in self.checkpoints if checkpoint.complete)

    @property
    def incomplete(self) -> tuple[TrainingCheckpoint, ...]:
        return tuple(checkpoint for checkpoint in self.checkpoints if not checkpoint.complete)

    @property
    def latest_complete(self) -> TrainingCheckpoint | None:
        valid = self.complete
        return max(valid, key=lambda checkpoint: checkpoint.step or -1) if valid else None


@dataclass(frozen=True)
class TrainingResumeState:
    """Previously written run identity and its newest complete checkpoint."""

    manifest: TrainingRunManifest
    checkpoint: TrainingCheckpoint


def prepare_training_resume(
    output_dir: str | Path,
    *,
    resume: bool,
    progress: Callable[[str], None] | None = None,
) -> TrainingResumeState | None:
    """Fail closed on prior state and resolve a native Trainer resume checkpoint."""
    output_path = Path(output_dir)
    entries = _directory_entries(output_path)
    if not resume:
        if _contains_prior_training_state(output_path):
            raise TrainingCheckpointError(
                f"Output directory contains prior training state: {output_path}. "
                "Use --resume for the same run or choose a new output directory."
            )
        _emit(progress, "Starting fresh Student SFT run")
        return None

    if not entries:
        _emit(progress, "Resume requested: no existing checkpoint found; starting fresh.")
        return None

    _emit(progress, "Resume requested")
    manifest_path = output_path / RUN_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise TrainingCheckpointError(
            f"Non-empty resume output is missing {RUN_MANIFEST_FILENAME}: {output_path}"
        )
    manifest = load_training_run_manifest(manifest_path)
    discovery = discover_training_checkpoints(
        output_path,
        require_scaler=manifest.resolved_runtime_dtype == "float16",
    )
    _emit(progress, f"Found checkpoints: {len(discovery.checkpoints)}")
    if not discovery.checkpoints:
        raise TrainingCheckpointError(
            f"Prior run metadata exists but no Trainer checkpoints were found under "
            f"{output_path / CHECKPOINT_DIRECTORY_NAME}"
        )
    for checkpoint in discovery.incomplete:
        _emit(progress, f"Ignoring incomplete checkpoint: {checkpoint.path.name}")
    checkpoint = discovery.latest_complete
    if checkpoint is None:
        details = "; ".join(
            f"{candidate.path.name}: {', '.join(candidate.problems)}"
            for candidate in discovery.incomplete
        )
        raise TrainingCheckpointError(
            "All discovered Trainer checkpoints are incomplete; refusing to restart from zero. "
            + details
        )
    _emit(progress, f"Latest valid checkpoint: {checkpoint.path.name}")
    return TrainingResumeState(manifest=manifest, checkpoint=checkpoint)


def inspect_training_checkpoint(
    path: str | Path,
    *,
    require_scaler: bool,
) -> TrainingCheckpoint:
    """Validate the files needed by the current single-process HF Trainer stack."""
    checkpoint_path = Path(path)
    match = _CHECKPOINT_PATTERN.fullmatch(checkpoint_path.name)
    step = int(match.group(1)) if match is not None else None
    problems: list[str] = []
    if step is None or step <= 0:
        problems.append("checkpoint directory name must end in a positive numeric step")

    required_files = ("adapter_config.json", "trainer_state.json")
    for filename in required_files:
        if not _is_nonempty_file(checkpoint_path / filename):
            problems.append(f"missing or empty {filename}")

    adapter_path = next(
        (
            checkpoint_path / name
            for name in _ADAPTER_WEIGHT_FILENAMES
            if _is_nonempty_file(checkpoint_path / name)
        ),
        None,
    )
    if adapter_path is None:
        problems.append("missing or empty adapter model weights")
    elif adapter_path.suffix == ".safetensors":
        _validate_safetensors(adapter_path, problems)
    else:
        _validate_torch_archive(adapter_path, problems)

    for filename in ("training_args.bin", "optimizer.pt", "scheduler.pt"):
        state_path = checkpoint_path / filename
        if not _is_nonempty_file(state_path):
            problems.append(f"missing or empty {filename}")
        else:
            _validate_torch_archive(state_path, problems)

    rng_paths = [
        candidate
        for candidate in (
            checkpoint_path / "rng_state.pth",
            *checkpoint_path.glob("rng_state_*.pth"),
        )
        if _is_nonempty_file(candidate)
    ]
    if not rng_paths:
        problems.append("missing or empty RNG state")
    else:
        for rng_path in rng_paths:
            _validate_torch_archive(rng_path, problems)
    if require_scaler:
        scaler_path = checkpoint_path / "scaler.pt"
        if not _is_nonempty_file(scaler_path):
            problems.append("missing or empty scaler.pt for FP16 training")
        else:
            _validate_torch_archive(scaler_path, problems)

    _validate_json_object(checkpoint_path / "adapter_config.json", "adapter_config.json", problems)
    trainer_state = _validate_json_object(
        checkpoint_path / "trainer_state.json", "trainer_state.json", problems
    )
    if trainer_state is not None:
        global_step = trainer_state.get("global_step")
        if isinstance(global_step, bool) or not isinstance(global_step, int):
            problems.append("trainer_state.json global_step must be an integer")
        elif step is not None and global_step != step:
            problems.append(
                f"trainer_state.json global_step {global_step} does not match directory step {step}"
            )

    return TrainingCheckpoint(
        path=checkpoint_path,
        step=step,
        complete=not problems,
        problems=tuple(problems),
    )


def discover_training_checkpoints(
    output_dir: str | Path,
    *,
    require_scaler: bool,
) -> CheckpointDiscovery:
    """Inspect every checkpoint directory without deleting incomplete state."""
    checkpoint_root = Path(output_dir) / CHECKPOINT_DIRECTORY_NAME
    if not checkpoint_root.is_dir():
        return CheckpointDiscovery(checkpoints=())
    candidates = sorted(
        (
            path
            for path in checkpoint_root.iterdir()
            if path.is_dir() and path.name.startswith("checkpoint-")
        ),
        key=lambda path: path.name,
    )
    checkpoints = tuple(
        inspect_training_checkpoint(path, require_scaler=require_scaler) for path in candidates
    )
    complete_steps = [checkpoint.step for checkpoint in checkpoints if checkpoint.complete]
    if len(complete_steps) != len(set(complete_steps)):
        raise TrainingCheckpointError("Multiple complete checkpoints have the same global step")
    return CheckpointDiscovery(checkpoints=checkpoints)


def load_training_run_manifest(path: str | Path) -> TrainingRunManifest:
    manifest_path = Path(path)
    try:
        return TrainingRunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValidationError) as exc:
        raise TrainingCheckpointError(
            f"Unable to load training run manifest {manifest_path}: {exc}"
        ) from exc


def write_training_run_manifest(path: str | Path, manifest: TrainingRunManifest) -> None:
    """Durably publish run identity using same-directory atomic replacement."""
    atomic_write_json(path, manifest)


def validate_training_run_compatibility(
    existing: TrainingRunManifest,
    requested: TrainingRunManifest,
) -> None:
    """Reject any immutable run identity mismatch and name every differing field."""
    existing_values = existing.model_dump(mode="json", exclude={"created_at"})
    requested_values = requested.model_dump(mode="json", exclude={"created_at"})
    mismatches = sorted(
        field for field, value in existing_values.items() if value != requested_values[field]
    )
    if mismatches:
        descriptions = ", ".join(
            f"{field} (existing={existing_values[field]!r}, requested={requested_values[field]!r})"
            for field in mismatches
        )
        raise TrainingCheckpointError(
            "Resume configuration is incompatible with the existing training run manifest: "
            + descriptions
        )


def _is_nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _validate_json_object(path: Path, label: str, problems: list[str]) -> dict[str, object] | None:
    if not _is_nonempty_file(path):
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        problems.append(f"invalid {label}: {exc}")
        return None
    if not isinstance(value, dict):
        problems.append(f"invalid {label}: expected a JSON object")
        return None
    return value


def _validate_torch_archive(path: Path, problems: list[str]) -> None:
    """Check the current torch.save ZIP container without deserializing pickle payloads."""
    try:
        with zipfile.ZipFile(path) as archive:
            filenames = archive.namelist()
            if not filenames or not any(name.endswith("/data.pkl") for name in filenames):
                problems.append(f"invalid {path.name}: missing torch data.pkl")
    except (OSError, zipfile.BadZipFile) as exc:
        problems.append(f"invalid {path.name}: incomplete torch archive ({exc})")


def _validate_safetensors(path: Path, problems: list[str]) -> None:
    """Validate Safetensors header and data bounds without materializing tensor data."""
    try:
        file_size = path.stat().st_size
        with path.open("rb") as source:
            header_length_bytes = source.read(8)
            if len(header_length_bytes) != 8:
                raise ValueError("missing 8-byte header length")
            header_length = int.from_bytes(header_length_bytes, byteorder="little")
            if header_length <= 0 or header_length > file_size - 8:
                raise ValueError("header length exceeds file size")
            header = json.loads(source.read(header_length).decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError("header is not a JSON object")
        tensors = [value for key, value in header.items() if key != "__metadata__"]
        if not tensors:
            raise ValueError("header contains no tensors")
        data_size = file_size - 8 - header_length
        for tensor in tensors:
            if not isinstance(tensor, dict):
                raise ValueError("tensor metadata is not an object")
            offsets = tensor.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or any(
                    isinstance(offset, bool) or not isinstance(offset, int) for offset in offsets
                )
                or offsets[0] < 0
                or offsets[1] < offsets[0]
                or offsets[1] > data_size
            ):
                raise ValueError("tensor data offsets exceed file size")
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        problems.append(f"invalid {path.name}: incomplete Safetensors file ({exc})")


def _directory_entries(path: Path) -> tuple[Path, ...]:
    if not path.exists():
        return ()
    if not path.is_dir():
        raise TrainingCheckpointError(f"Training output path is not a directory: {path}")
    try:
        return tuple(path.iterdir())
    except OSError as exc:
        raise TrainingCheckpointError(f"Unable to inspect training output {path}: {exc}") from exc


def _contains_prior_training_state(output_path: Path) -> bool:
    markers = (
        RUN_MANIFEST_FILENAME,
        CHECKPOINT_DIRECTORY_NAME,
        "adapter",
        "training_statistics.json",
        "resolved_config.json",
        "experiment_manifest.json",
    )
    return any((output_path / marker).exists() for marker in markers)


def _emit(progress: Callable[[str], None] | None, message: str) -> None:
    if progress is not None:
        progress(message)
