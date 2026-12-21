"""Portable artifact-manifest helpers for the hardened evaluation package."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class ArtifactManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    relative_path: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    category: str = Field(min_length=1)
    required: bool
    producer_or_derivation: str = Field(min_length=1)
    contract_version: str = Field(min_length=1)


class ArtifactManifest(BaseModel):
    """Non-self-referential manifest for one reproducibility payload."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_version: str = "r5_sci05c_artifact_manifest_v1"
    root_mode: Literal["relative_paths_only"] = "relative_paths_only"
    entries: tuple[ArtifactManifestEntry, ...] = ()
    manifest_payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ArtifactVerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["verified", "missing", "hash_mismatch", "unexpected_files", "invalid"]
    missing_required: tuple[str, ...] = ()
    hash_mismatches: tuple[str, ...] = ()
    unexpected_files: tuple[str, ...] = ()
    checked_entries: int = Field(ge=0)
    limitations: tuple[str, ...] = ()


def _safe_relative_path(value: str) -> str:
    if not value or "\x00" in value:
        raise ValueError("artifact paths must be non-empty and NUL-free")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("artifact paths must be relative and cannot escape the package root")
    normalized = path.as_posix()
    if normalized in {"", "."}:
        raise ValueError("artifact path cannot be the package root")
    return normalized


def safe_archive_member(name: str) -> str:
    """Validate a ZIP member before extraction."""

    return _safe_relative_path(name.replace("\\", "/"))


def _manifest_payload(entries: Iterable[ArtifactManifestEntry]) -> bytes:
    payload = {
        "manifest_version": "r5_sci05c_artifact_manifest_v1",
        "root_mode": "relative_paths_only",
        "entries": [entry.model_dump(mode="json") for entry in entries],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )


def build_artifact_manifest(
    root: Path,
    paths: Iterable[str | Path],
    *,
    contract_version: str,
    category: str = "review_artifact",
    required: bool = True,
    producer_or_derivation: str = "hardened_evaluation",
) -> ArtifactManifest:
    """Build an ordered manifest using only safe relative paths."""

    root = root.resolve()
    entries: list[ArtifactManifestEntry] = []
    for raw_path in paths:
        relative = _safe_relative_path(str(raw_path).replace(os.sep, "/"))
        absolute = (root / relative).resolve()
        if root not in absolute.parents or not absolute.is_file() or absolute.is_symlink():
            raise FileNotFoundError(relative)
        payload = absolute.read_bytes()
        entries.append(
            ArtifactManifestEntry(
                relative_path=relative,
                size_bytes=len(payload),
                sha256=_sha256_bytes(payload),
                category=category,
                required=required,
                producer_or_derivation=producer_or_derivation,
                contract_version=contract_version,
            )
        )
    entries.sort(key=lambda entry: entry.relative_path)
    return ArtifactManifest(
        entries=tuple(entries),
        manifest_payload_sha256=_sha256_bytes(_manifest_payload(entries)),
    )


def verify_artifact_manifest(
    root: Path,
    manifest: ArtifactManifest,
    *,
    reject_unexpected: bool = True,
) -> ArtifactVerificationResult:
    """Verify required entries and, optionally, reject extra files."""

    root = root.resolve()
    missing: list[str] = []
    mismatches: list[str] = []
    expected = {entry.relative_path: entry for entry in manifest.entries}
    for relative, entry in sorted(expected.items()):
        absolute = root / relative
        if not absolute.is_file() or absolute.is_symlink():
            if entry.required:
                missing.append(relative)
            continue
        payload = absolute.read_bytes()
        if len(payload) != entry.size_bytes or _sha256_bytes(payload) != entry.sha256:
            mismatches.append(relative)
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and not path.is_symlink()
    }
    unexpected = sorted(actual - set(expected)) if reject_unexpected else []
    if missing:
        status = "missing"
    elif mismatches:
        status = "hash_mismatch"
    elif unexpected:
        status = "unexpected_files"
    else:
        status = "verified"
    return ArtifactVerificationResult(
        status=status,
        missing_required=tuple(missing),
        hash_mismatches=tuple(mismatches),
        unexpected_files=tuple(unexpected),
        checked_entries=len(manifest.entries),
    )


def compare_replay_payloads(
    first: Mapping[str, object],
    second: Mapping[str, object],
    *,
    excluded_keys: frozenset[str] = frozenset(
        {"run_timestamp", "execution_duration_seconds", "temporary_path"}
    ),
) -> dict[str, object]:
    """Compare scientific payloads while excluding only declared metadata keys."""

    def scrub(value: object) -> object:
        if isinstance(value, Mapping):
            return {
                str(key): scrub(item)
                for key, item in sorted(value.items(), key=lambda item: str(item[0]))
                if str(key) not in excluded_keys
            }
        if isinstance(value, list):
            return [scrub(item) for item in value]
        return value

    left = scrub(first)
    right = scrub(second)
    return {
        "scientific_payload_equal": left == right,
        "excluded_keys": sorted(excluded_keys),
        "first_payload_sha256": _sha256_bytes(
            json.dumps(left, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ),
        "second_payload_sha256": _sha256_bytes(
            json.dumps(right, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ),
    }


__all__ = [
    "ArtifactManifest",
    "ArtifactManifestEntry",
    "ArtifactVerificationResult",
    "build_artifact_manifest",
    "compare_replay_payloads",
    "safe_archive_member",
    "verify_artifact_manifest",
]
