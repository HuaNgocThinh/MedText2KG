#!/usr/bin/env python3
"""Run the reproducible, non-sealed Release 5 acceptance workflow.

The workflow is intentionally archive-first.  A source archive, its SHA-256,
the expected commit and an independent Git repository are required for a real
run.  The archive is extracted into a temporary directory, all test caches are
kept outside that directory, and the extracted tree is verified again after
the tests complete. Authorized external artifacts are copied into a private
snapshot, verified before and after tests, and removed with the temporary
source. This script never passes ``--allow-sealed-test`` and never opens the
sealed evaluation split.

Use ``--dry-run`` to inspect the exact commands without extracting an archive
or starting services.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "scripts"))
    sys.path.insert(0, str(project_root / "src"))

from r5_04_e2e_runner import (  # noqa: E402
    IsolationError,
    _discover_test_relevant_paths,
    _source_manifest_hash,
    verify_archive_provenance,
)

from medtext2kg.artifact_contract import (  # noqa: E402
    ArtifactContractError,
    ArtifactDefinition,
    build_artifact_physical_registry,
    load_artifact_contract,
    preflight_artifacts,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
ACCEPTANCE_VERSION = "r5-acceptance-v1"
DEFAULT_ARTIFACT_CONTRACT = Path("configs/artifacts/r5_artifact_contract_v1.yaml")
MIN_NODE_VERSION = (22, 12, 0)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


class AcceptanceError(RuntimeError):
    """Raised when the acceptance harness cannot preserve its invariants."""


@dataclass(frozen=True)
class CheckSpec:
    """A command in the acceptance workflow."""

    name: str
    argv: tuple[str, ...]
    environment: dict[str, str] | None = None


@dataclass(frozen=True)
class CheckResult:
    """Machine-readable result for one acceptance check."""

    name: str
    status: str
    returncode: int | None
    command: tuple[str, ...]
    duration_seconds: float
    stdout_tail: str = ""
    stderr_tail: str = ""
    detail: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "returncode": self.returncode,
            "command": list(self.command),
            "duration_seconds": round(self.duration_seconds, 3),
            "stdout_tail": self.stdout_tail,
            "stderr_tail": self.stderr_tail,
            "detail": self.detail,
        }


def _tail(value: str, limit: int = 3000) -> str:
    """Keep diagnostics bounded and redact common secret-shaped values."""
    value = re.sub(
        r"(?i)(api[_-]?key|authorization|password|token|secret)(\s*[:=]\s*)\S+",
        r"\1\2<redacted>",
        value,
    )
    return value[-limit:]


def _version_tuple(value: str) -> tuple[int, int, int] | None:
    match = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", value)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3) or 0)


def _node_requirement(package_lock: Path) -> tuple[int, int, int]:
    """Return the highest explicit ``>=x.y.z`` Node requirement in the lockfile."""
    try:
        payload = json.loads(package_lock.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AcceptanceError(f"cannot read frontend lockfile: {package_lock}") from exc
    requirements: list[tuple[int, int, int]] = []
    for package in (payload.get("packages") or {}).values():
        engine = (package or {}).get("engines", {}).get("node")
        if isinstance(engine, str):
            for match in re.finditer(r">=\s*(\d+)\.(\d+)(?:\.(\d+))?", engine):
                requirements.append(
                    (int(match.group(1)), int(match.group(2)), int(match.group(3) or 0))
                )
    return max(requirements, default=MIN_NODE_VERSION)


def check_node_compatibility(root: Path, environment: dict[str, str] | None = None) -> CheckResult:
    """Check the actual Node requirement instead of accepting engine warnings."""
    environment = environment or dict(os.environ)
    started = time.monotonic()
    required = _node_requirement(root / "frontend" / "package-lock.json")
    executable = shutil.which("node", path=environment.get("PATH"))
    if executable is None:
        return CheckResult(
            "node_engine",
            "blocked",
            None,
            ("node", "--version"),
            time.monotonic() - started,
            detail=f"Node >= {'.'.join(map(str, required))} is required but node is unavailable",
        )
    result = subprocess.run(
        [executable, "--version"],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    actual = _version_tuple(result.stdout or result.stderr)
    if result.returncode != 0 or actual is None:
        status = "blocked"
        detail = "could not determine Node version"
    elif actual < required:
        status = "blocked"
        detail = (
            f"Node {'.'.join(map(str, actual))} is below the lockfile requirement "
            f"{'.'.join(map(str, required))}; use a compatible Node runtime"
        )
    else:
        status = "passed"
        detail = f"Node {'.'.join(map(str, actual))} satisfies >= {'.'.join(map(str, required))}"
    return CheckResult(
        "node_engine",
        status,
        result.returncode,
        ("node", "--version"),
        time.monotonic() - started,
        stdout_tail=_tail(result.stdout),
        stderr_tail=_tail(result.stderr),
        detail=detail,
    )


def _tool_versions(environment: dict[str, str] | None = None) -> dict[str, str]:
    """Record executable versions without serializing the process environment."""
    environment = environment or dict(os.environ)
    versions: dict[str, str] = {}
    for executable in ("python", "uv", "node", "npm"):
        path = shutil.which(executable, path=environment.get("PATH"))
        if path is None:
            continue
        result = subprocess.run(
            [path, "--version"],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        if result.returncode == 0:
            value = (result.stdout or result.stderr).strip()
            if value:
                versions[executable] = value
    return versions


def _external_environment(cache_root: Path) -> dict[str, str]:
    """Build an environment that keeps every supported tool cache outside source."""
    cache_root = cache_root.resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    for key in (
        "PYTHONPATH",
        "UV_PROJECT_ENVIRONMENT",
        "VIRTUAL_ENV",
        "R5_ACCEPTANCE_PROTOCOL_DOCUMENT",
        "R5_ACCEPTANCE_PROTOCOL_DOCUMENT_SHA256",
        "R5_ACCEPTANCE_METRIC_MATRIX_DOCUMENT",
        "R5_ACCEPTANCE_METRIC_MATRIX_DOCUMENT_SHA256",
    ):
        environment.pop(key, None)
    environment.update(
        {
            "UV_CACHE_DIR": str(cache_root / "uv"),
            "RUFF_CACHE_DIR": str(cache_root / "ruff"),
            "npm_config_cache": str(cache_root / "npm"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "R5_ACCEPTANCE_TEST_SPLIT_ACCESSED": "false",
        }
    )
    return environment


def _resolve_external_protocol_file(
    path: Path,
    expected_sha256: str,
    *,
    source_root: Path,
    source_repository: Path | None = None,
    label: str,
) -> dict[str, str]:
    """Resolve one owner-held protocol input without copying it into the archive."""
    requested = Path(path).expanduser()
    if requested.is_symlink():
        raise AcceptanceError(f"{label} must not be a symlink")
    if not SHA256_RE.fullmatch(expected_sha256):
        raise AcceptanceError(f"{label} SHA-256 must be lowercase hexadecimal")
    try:
        resolved = requested.resolve(strict=True)
    except OSError as exc:
        raise AcceptanceError(f"{label} is not readable: {requested}") from exc
    if not resolved.is_file():
        raise AcceptanceError(f"{label} must be a regular file: {resolved}")
    if _paths_overlap(resolved, source_root.resolve()) or _paths_overlap(
        resolved, ROOT_DIR.resolve()
    ):
        raise AcceptanceError(f"{label} must remain outside both verified source trees")
    if source_repository is not None and _paths_overlap(resolved, source_repository.resolve()):
        raise AcceptanceError(f"{label} must remain outside the independent repository")
    try:
        actual_sha256 = hashlib.sha256(resolved.read_bytes()).hexdigest()
    except OSError as exc:
        raise AcceptanceError(f"{label} is not readable: {resolved}") from exc
    if actual_sha256 != expected_sha256:
        raise AcceptanceError(f"{label} SHA-256 mismatch")
    return {"path": str(resolved), "sha256": actual_sha256}


def _resolve_external_protocol_inputs(
    *,
    protocol_document: Path,
    protocol_document_sha256: str,
    metric_matrix_document: Path,
    metric_matrix_document_sha256: str,
    source_root: Path,
    source_repository: Path | None = None,
) -> dict[str, dict[str, str]]:
    """Verify the complete external protocol input set and return safe identities."""
    return {
        "protocol_document": _resolve_external_protocol_file(
            protocol_document,
            protocol_document_sha256,
            source_root=source_root,
            source_repository=source_repository,
            label="protocol document",
        ),
        "metric_matrix_document": _resolve_external_protocol_file(
            metric_matrix_document,
            metric_matrix_document_sha256,
            source_root=source_root,
            source_repository=source_repository,
            label="metric matrix document",
        ),
    }


def _paths_overlap(first: Path, second: Path) -> bool:
    """Return whether two resolved paths overlap in either direction."""
    return first == second or first.is_relative_to(second) or second.is_relative_to(first)


def _resolve_external_artifact_root(path: Path, *, source_root: Path) -> Path:
    """Resolve an explicitly authorized artifact root without trusting worktree data."""
    requested = Path(path).expanduser()
    if requested.is_symlink():
        raise AcceptanceError("artifact root must not be a symlink")
    try:
        resolved = requested.resolve(strict=True)
    except OSError as exc:
        raise AcceptanceError(f"artifact root is not readable: {requested}") from exc
    if not resolved.is_dir():
        raise AcceptanceError(f"artifact root is not a directory: {resolved}")
    source_root = source_root.resolve()
    repository_root = ROOT_DIR.resolve()
    if _paths_overlap(resolved, source_root) or _paths_overlap(resolved, repository_root):
        raise AcceptanceError(
            "artifact root must be outside both the verified source tree and the user's worktree"
        )
    return resolved


def _safe_external_artifact_path(root: Path, relative: str, *, kind: str) -> Path:
    """Resolve one declared artifact path and reject symlink/path escapes."""
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise AcceptanceError(f"{kind} path must be relative: {relative!r}")
    candidate = root / relative_path
    current = root
    for part in relative_path.parts:
        current /= part
        if current.is_symlink():
            raise AcceptanceError(f"{kind} path must not traverse a symlink: {relative!r}")
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise AcceptanceError(f"{kind} path is missing: {relative!r}") from exc
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise AcceptanceError(f"{kind} path escapes the artifact root: {relative!r}") from exc
    return candidate


def _safe_source_artifact_path(source_root: Path, relative: str) -> Path:
    """Resolve a declared destination without traversing source-tree symlinks."""
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise AcceptanceError(f"artifact destination must be relative: {relative!r}")
    destination = source_root / relative_path
    try:
        destination.relative_to(source_root)
    except ValueError as exc:
        raise AcceptanceError(
            f"artifact destination escapes the source tree: {relative!r}"
        ) from exc
    parent = destination.parent
    while parent != source_root:
        if parent.is_symlink():
            raise AcceptanceError(f"artifact destination traverses a symlink: {relative!r}")
        parent = parent.parent
    return destination


def _artifact_mode(path: Path) -> int:
    """Return permission bits without following links."""
    return stat.S_IMODE(path.stat(follow_symlinks=False).st_mode)


def _artifact_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stage_artifact_path(destination: Path, external: Path) -> None:
    """Copy one verified artifact into the isolated temporary source tree."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() or destination.exists():
        raise AcceptanceError(f"refusing to overwrite existing source path: {destination}")
    if external.is_symlink() or not external.is_file():
        raise AcceptanceError(f"artifact source is not a regular file: {external}")
    shutil.copy2(external, destination, follow_symlinks=False)
    if _artifact_mode(destination) != _artifact_mode(external):
        raise AcceptanceError(f"artifact permissions were not preserved: {destination}")
    if os.path.samestat(
        external.stat(follow_symlinks=False), destination.stat(follow_symlinks=False)
    ):
        raise AcceptanceError(f"artifact snapshot shares storage with its source: {destination}")


def _stage_artifact_directory(destination: Path, external: Path) -> int:
    """Create a private artifact directory and return its original mode."""
    if destination.is_symlink():
        raise AcceptanceError(f"artifact destination must not be a symlink: {destination}")
    if destination.exists() and not destination.is_dir():
        raise AcceptanceError(f"artifact destination is not a directory: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    return _artifact_mode(external)


def _bundle_files(directory: Path) -> set[str]:
    """List regular files in a bundle and reject links or unsupported entries."""
    files: set[str] = set()
    for path in directory.rglob("*"):
        relative = path.relative_to(directory).as_posix()
        if path.is_symlink():
            raise AcceptanceError(f"artifact bundle contains a symlink: {relative}")
        if path.is_file():
            files.add(relative)
        elif not path.is_dir():
            raise AcceptanceError(f"artifact bundle contains unsupported path: {relative}")
    return files


def _bundle_directory_modes(directory: Path, members: set[str]) -> dict[str, int]:
    """Capture modes for the bundle root and every declared member directory."""
    directories = {Path(".")}
    for member in members:
        parent = Path(member).parent
        while parent != Path("."):
            directories.add(parent)
            parent = parent.parent
    return {relative.as_posix(): _artifact_mode(directory / relative) for relative in directories}


def verify_staged_artifacts(delivery: dict[str, Any], *, phase: str) -> dict[str, Any]:
    """Verify source and isolated snapshot hashes, modes and storage separation."""
    records = delivery.get("files", [])
    for record in records:
        source = Path(record["source_path"])
        staged = Path(record["staged_path"])
        if source.is_symlink() or staged.is_symlink():
            raise AcceptanceError(f"{phase} artifact path must not be a symlink: {staged}")
        if not source.is_file() or not staged.is_file():
            raise AcceptanceError(f"{phase} artifact file is missing: {staged}")
        expected_hash = record["sha256"]
        if _artifact_sha256(source) != expected_hash:
            raise AcceptanceError(f"{phase} external artifact hash mismatch: {source}")
        if _artifact_sha256(staged) != expected_hash:
            raise AcceptanceError(f"{phase} staged artifact hash mismatch: {staged}")
        expected_mode = int(record["mode"])
        if _artifact_mode(source) != expected_mode or _artifact_mode(staged) != expected_mode:
            raise AcceptanceError(f"{phase} artifact permissions changed: {staged}")
        if os.path.samestat(source.stat(follow_symlinks=False), staged.stat(follow_symlinks=False)):
            raise AcceptanceError(
                f"{phase} artifact snapshot shares storage with its source: {staged}"
            )
    for bundle in delivery.get("bundles", []):
        source_root = Path(bundle["source_root"])
        staged_root = Path(bundle["staged_root"])
        if (
            source_root.is_symlink()
            or staged_root.is_symlink()
            or not source_root.is_dir()
            or not staged_root.is_dir()
        ):
            raise AcceptanceError(f"{phase} artifact bundle is unavailable: {staged_root}")
        for relative, expected_mode in bundle["directories"].items():
            source_directory = source_root / relative
            staged_directory = staged_root / relative
            if (
                source_directory.is_symlink()
                or staged_directory.is_symlink()
                or not source_directory.is_dir()
                or not staged_directory.is_dir()
            ):
                raise AcceptanceError(
                    f"{phase} artifact bundle directory is unavailable: {staged_directory}"
                )
            if _artifact_mode(source_directory) != int(expected_mode) or _artifact_mode(
                staged_directory
            ) != int(expected_mode):
                raise AcceptanceError(
                    f"{phase} artifact bundle permissions changed: {staged_directory}"
                )
        if os.path.samestat(
            source_root.stat(follow_symlinks=False), staged_root.stat(follow_symlinks=False)
        ):
            raise AcceptanceError(f"{phase} artifact bundle shares storage with its source")
        expected = set(bundle["files"])
        source_actual = _bundle_files(source_root)
        if source_actual != expected:
            unexpected = sorted(source_actual - expected)
            missing = sorted(expected - source_actual)
            raise AcceptanceError(
                f"{phase} external artifact bundle contents changed; "
                f"unexpected={unexpected[:3]} missing={missing[:3]}"
            )
        actual = _bundle_files(staged_root)
        if actual != expected:
            unexpected = sorted(actual - expected)
            missing = sorted(expected - actual)
            raise AcceptanceError(
                f"{phase} artifact bundle contents changed; "
                f"unexpected={unexpected[:3]} missing={missing[:3]}"
            )
    for scope in delivery.get("scopes", []):
        staged_root = Path(scope["staged_root"])
        if staged_root.is_symlink() or not staged_root.is_dir():
            raise AcceptanceError(f"{phase} artifact snapshot scope is unavailable: {staged_root}")
        expected = set(scope.get("baseline_files", [])) | set(scope["files"])
        actual = _bundle_files(staged_root)
        if actual != expected:
            unexpected = sorted(actual - expected)
            missing = sorted(expected - actual)
            raise AcceptanceError(
                f"{phase} artifact snapshot scope changed; "
                f"unexpected={unexpected[:3]} missing={missing[:3]}"
            )
    return {"phase": phase, "files_verified": len(records)}


def verify_artifact_cleanup(delivery: dict[str, Any] | None) -> dict[str, Any]:
    """Confirm that the temporary snapshot no longer exists after workspace cleanup."""
    if delivery is None:
        return {"verified": True, "files_removed": 0}
    paths = [Path(record["staged_path"]) for record in delivery.get("files", [])]
    paths.extend(Path(bundle["staged_root"]) for bundle in delivery.get("bundles", []))
    remaining = [str(path) for path in paths if os.path.lexists(path)]
    if remaining:
        raise AcceptanceError(
            "temporary artifact snapshot was not removed: " + ", ".join(remaining[:3])
        )
    return {"verified": True, "files_removed": len(paths)}


def _selected_artifacts(contract_path: Path, tier_id: str) -> tuple[ArtifactDefinition, ...]:
    """Load the contract and return only the explicitly selected non-sealed artifacts."""
    try:
        contract = load_artifact_contract(contract_path)
    except ArtifactContractError as exc:
        raise AcceptanceError(str(exc)) from exc
    tier = next((candidate for candidate in contract.test_tiers if candidate.id == tier_id), None)
    if tier is None:
        raise AcceptanceError(f"artifact contract has no tier {tier_id!r}")
    if tier.sealed:
        raise AcceptanceError("sealed artifact tiers are forbidden in R5 acceptance")
    selected = tuple(
        artifact
        for artifact in contract.artifacts
        if artifact.artifact_id in set(tier.artifact_ids)
    )
    if any(artifact.sealed for artifact in selected):
        raise AcceptanceError("sealed artifacts are forbidden in R5 acceptance")
    return selected


def stage_verified_artifacts(
    source_root: Path,
    artifact_root: Path,
    *,
    contract_path: Path | None = None,
    tier_id: str = "artifact_backed",
) -> dict[str, Any]:
    """Stage a private, contract-declared snapshot into a clean source tree."""
    source_root = source_root.resolve()
    external_root = _resolve_external_artifact_root(artifact_root, source_root=source_root)
    contract_path = contract_path or source_root / "configs/artifacts/r5_artifact_contract_v1.yaml"
    try:
        contract = load_artifact_contract(contract_path)
    except ArtifactContractError as exc:
        raise AcceptanceError(str(exc)) from exc
    preflight = preflight_artifacts(contract, root=external_root, tier_id=tier_id)
    if not preflight.valid:
        raise AcceptanceError(
            "external artifact root failed hash/metadata preflight: "
            + "; ".join(preflight.errors[:4])
        )
    try:
        physical_registry = build_artifact_physical_registry(contract, tier_id=tier_id)
    except ArtifactContractError as exc:
        raise AcceptanceError(f"artifact contract physical-path conflict: {exc}") from exc
    selected_artifacts = _selected_artifacts(contract_path, tier_id)
    # Stage bundle roots before their individually declared members.  The
    # physical registry makes duplicate declarations safe; this ordering also
    # makes staging independent of declaration order in the contract.
    artifacts = tuple(
        sorted(selected_artifacts, key=lambda artifact: artifact.kind != "index_bundle")
    )
    staged_paths: list[str] = []
    records: list[dict[str, Any]] = []
    bundles: list[dict[str, Any]] = []
    scopes: dict[str, dict[str, Any]] = {}
    copied_files: set[str] = set()
    staged_bundle_roots: set[str] = set()
    for artifact in artifacts:
        if artifact.kind == "index_bundle":
            external_directory = _safe_external_artifact_path(
                external_root, artifact.path, kind="artifact bundle"
            )
            if not external_directory.is_dir():
                raise AcceptanceError(f"artifact bundle is not a directory: {artifact.path}")
            expected_bundle_files = {Path(member).as_posix() for member in artifact.files}
            actual_bundle_files = _bundle_files(external_directory)
            if actual_bundle_files != expected_bundle_files:
                unexpected = sorted(actual_bundle_files - expected_bundle_files)
                missing = sorted(expected_bundle_files - actual_bundle_files)
                raise AcceptanceError(
                    f"artifact bundle contents are not exactly declared; "
                    f"unexpected={unexpected[:3]} missing={missing[:3]}"
                )
            source_directory = _safe_source_artifact_path(source_root, artifact.path)
            bundle_key = Path(artifact.path).as_posix()
            is_new_bundle = bundle_key not in staged_bundle_roots
            if is_new_bundle:
                bundle_mode = _stage_artifact_directory(source_directory, external_directory)
                directory_modes = _bundle_directory_modes(external_directory, expected_bundle_files)
                bundles.append(
                    {
                        "artifact_id": artifact.artifact_id,
                        "artifact_ids": list(physical_registry[bundle_key].artifact_ids),
                        "source_root": str(external_directory),
                        "staged_root": str(source_directory),
                        "mode": bundle_mode,
                        "directories": directory_modes,
                        "files": sorted(expected_bundle_files),
                    }
                )
                staged_bundle_roots.add(bundle_key)
            for member in artifact.files:
                external_file = _safe_external_artifact_path(
                    external_directory, member, kind="artifact bundle member"
                )
                if not external_file.is_file():
                    raise AcceptanceError(f"artifact bundle member is not a file: {member}")
                destination = _safe_source_artifact_path(
                    source_root, str(Path(artifact.path) / member)
                )
                physical_key = Path(artifact.path, member).as_posix()
                if physical_key not in copied_files:
                    _stage_artifact_path(destination, external_file)
                    staged_paths.append(str(destination.relative_to(source_root)))
                    records.append(
                        {
                            "artifact_id": artifact.artifact_id,
                            "artifact_ids": list(physical_registry[physical_key].artifact_ids),
                            "relative_path": physical_key,
                            "source_path": str(external_file),
                            "staged_path": str(destination),
                            "sha256": _artifact_sha256(external_file),
                            "mode": _artifact_mode(external_file),
                        }
                    )
                    copied_files.add(physical_key)
            if is_new_bundle:
                for relative in sorted(
                    directory_modes,
                    key=lambda value: len(Path(value).parts),
                ):
                    shutil.copystat(
                        external_directory / relative,
                        source_directory / relative,
                        follow_symlinks=False,
                    )
            continue

        external_file = _safe_external_artifact_path(external_root, artifact.path, kind="artifact")
        if not external_file.is_file():
            raise AcceptanceError(f"artifact is not a file: {artifact.path}")
        destination = _safe_source_artifact_path(source_root, artifact.path)
        scope_key = str(destination.parent)
        scope = scopes.setdefault(
            scope_key,
            {
                "staged_root": scope_key,
                "files": [],
                "baseline_files": sorted(_bundle_files(destination.parent))
                if destination.parent.is_dir()
                else [],
            },
        )
        physical_key = Path(artifact.path).as_posix()
        if physical_key not in copied_files:
            scope["files"].append(destination.name)
            _stage_artifact_path(destination, external_file)
            staged_paths.append(str(destination.relative_to(source_root)))
            records.append(
                {
                    "artifact_id": artifact.artifact_id,
                    "artifact_ids": list(physical_registry[physical_key].artifact_ids),
                    "relative_path": physical_key,
                    "source_path": str(external_file),
                    "staged_path": str(destination),
                    "sha256": _artifact_sha256(external_file),
                    "mode": _artifact_mode(external_file),
                }
            )
            copied_files.add(physical_key)
    post_stage_preflight = preflight_artifacts(contract, root=external_root, tier_id=tier_id)
    if not post_stage_preflight.valid:
        raise AcceptanceError(
            "external artifact changed during snapshot staging: "
            + "; ".join(post_stage_preflight.errors[:4])
        )
    delivery = {
        "mode": "verified_external_snapshot",
        "artifact_root": str(external_root),
        "source_root": str(source_root),
        "tier_id": tier_id,
        "artifact_ids": [artifact.artifact_id for artifact in selected_artifacts],
        "staged_paths": staged_paths,
        "files": records,
        "bundles": bundles,
        "scopes": list(scopes.values()),
    }
    verify_staged_artifacts(delivery, phase="pre_test")
    return delivery


def build_acceptance_commands(
    root: Path,
    *,
    cache_root: Path,
    artifact_root: Path | None = None,
    archive: Path | None = None,
    archive_sha256: str | None = None,
    commit_sha: str | None = None,
    repository: Path | None = None,
    include_artifact_tests: bool = False,
    include_e2e: bool = True,
    artifact_contract: Path = DEFAULT_ARTIFACT_CONTRACT,
    protocol_document: Path | None = None,
    protocol_document_sha256: str | None = None,
    metric_matrix_document: Path | None = None,
    metric_matrix_document_sha256: str | None = None,
) -> list[CheckSpec]:
    """Return the deterministic command plan used by a real acceptance run."""
    root = root.resolve()
    cache_root = cache_root.resolve()
    artifact_contract = Path(artifact_contract)
    if artifact_contract.is_absolute() or ".." in artifact_contract.parts:
        raise AcceptanceError("artifact contract must be a source-relative path")
    if artifact_root is not None:
        artifact_root = _resolve_external_artifact_root(artifact_root, source_root=root)
    try:
        cache_root.relative_to(root)
    except ValueError:
        pass
    else:
        raise AcceptanceError("acceptance caches must be outside the verified source tree")
    environment = _external_environment(cache_root)
    protocol_values = (
        protocol_document,
        protocol_document_sha256,
        metric_matrix_document,
        metric_matrix_document_sha256,
    )
    if any(value is not None for value in protocol_values):
        if not all(value is not None for value in protocol_values):
            raise AcceptanceError("all four external protocol input values are required together")
        protocol_inputs = _resolve_external_protocol_inputs(
            protocol_document=protocol_document,
            protocol_document_sha256=protocol_document_sha256,
            metric_matrix_document=metric_matrix_document,
            metric_matrix_document_sha256=metric_matrix_document_sha256,
            source_root=root,
            source_repository=repository,
        )
        environment.update(
            {
                "R5_ACCEPTANCE_PROTOCOL_DOCUMENT": protocol_inputs["protocol_document"]["path"],
                "R5_ACCEPTANCE_PROTOCOL_DOCUMENT_SHA256": protocol_inputs["protocol_document"][
                    "sha256"
                ],
                "R5_ACCEPTANCE_METRIC_MATRIX_DOCUMENT": protocol_inputs["metric_matrix_document"][
                    "path"
                ],
                "R5_ACCEPTANCE_METRIC_MATRIX_DOCUMENT_SHA256": protocol_inputs[
                    "metric_matrix_document"
                ]["sha256"],
            }
        )
    pytest_cache = cache_root / "pytest"
    pytest_cache.mkdir(parents=True, exist_ok=True)
    commands = [
        CheckSpec(
            "dependency_sync",
            ("uv", "sync", "--frozen"),
            environment,
        ),
        CheckSpec(
            "frontend_dependency_sync",
            ("npm", "--prefix", "frontend", "ci", "--cache", str(cache_root / "npm")),
            environment,
        ),
        CheckSpec(
            "optional_dependency_imports",
            (
                "uv",
                "run",
                "--frozen",
                "--extra",
                "retrieval",
                "--extra",
                "student",
                "python",
                "-c",
                "import faiss, sentence_transformers, torch, transformers",
            ),
            environment,
        ),
        CheckSpec(
            "optional_dependency_tests",
            (
                "uv",
                "run",
                "--frozen",
                "--extra",
                "retrieval",
                "--extra",
                "student",
                "pytest",
                "tests/test_ontology_index.py::"
                "test_real_faiss_backend_build_search_save_and_reload_when_installed",
                "tests/test_student_kd_training.py::test_padding_labels_are_always_ignored",
                "-q",
                "-o",
                f"cache_dir={pytest_cache}",
            ),
            environment,
        ),
        CheckSpec(
            "pytest_tier_inventory",
            (
                "uv",
                "run",
                "--frozen",
                "python",
                "scripts/pytest_tier_inventory.py",
                "tests",
                "--output",
                str(cache_root / "pytest-tier-inventory.json"),
            ),
            environment,
        ),
        CheckSpec(
            "hermetic_pytest",
            (
                "uv",
                "run",
                "--frozen",
                "pytest",
                "tests",
                "-m",
                "not integration and not artifact and not sealed",
                "-o",
                f"cache_dir={pytest_cache}",
            ),
            environment,
        ),
        CheckSpec("ruff_check", ("uv", "run", "--frozen", "ruff", "check", "."), environment),
        CheckSpec(
            "ruff_format",
            ("uv", "run", "--frozen", "ruff", "format", "--check", "."),
            environment,
        ),
        CheckSpec(
            "frontend_vitest",
            ("npm", "--prefix", "frontend", "run", "test", "--", "--run"),
            environment,
        ),
        CheckSpec(
            "frontend_typecheck",
            (
                "npm",
                "--prefix",
                "frontend",
                "run",
                "type-check",
                "--",
                "--incremental",
                "false",
            ),
            environment,
        ),
        CheckSpec("frontend_build", ("npm", "--prefix", "frontend", "run", "build"), environment),
        CheckSpec(
            "artifact_preflight",
            (
                "uv",
                "run",
                "--frozen",
                "python",
                "scripts/preflight_artifacts.py",
                "--contract",
                str(artifact_contract),
                "--root",
                str(artifact_root or root),
                "--tier",
                "artifact_backed",
            ),
            environment,
        ),
        CheckSpec(
            "artifact_test_inventory",
            (
                "uv",
                "run",
                "--frozen",
                "pytest",
                "tests",
                "--collect-only",
                "-q",
                "-m",
                "artifact and not sealed",
                "-o",
                f"cache_dir={pytest_cache}",
            ),
            environment,
        ),
    ]
    if include_artifact_tests:
        commands.append(
            CheckSpec(
                "artifact_pytest",
                (
                    "uv",
                    "run",
                    "--frozen",
                    "pytest",
                    "tests",
                    "-m",
                    "artifact and not sealed",
                    "-o",
                    f"cache_dir={pytest_cache}",
                ),
                environment,
            )
        )
    if include_e2e:
        if not all(
            value is not None for value in (archive, archive_sha256, commit_sha, repository)
        ):
            raise AcceptanceError(
                "archive, archive SHA-256, commit SHA and independent repository are required "
                "for E2E acceptance"
            )
        commands.append(
            CheckSpec(
                "isolated_backend_and_playwright",
                (
                    sys.executable,
                    "scripts/r5_04_e2e_runner.py",
                    "--source-archive",
                    str(archive.resolve()),
                    "--source-archive-sha256",
                    str(archive_sha256),
                    "--source-commit-sha",
                    str(commit_sha),
                    "--source-repository",
                    str(repository.resolve()),
                    "--run-backend-integration",
                    "--pytest-cache-dir",
                    str(pytest_cache),
                ),
                environment,
            )
        )
    return commands


def _safe_extract(archive: Path, destination: Path) -> Path:
    """Extract a regular-file-only archive and return its project root."""
    destination.mkdir(parents=True, exist_ok=True)
    try:
        handle = tarfile.open(archive, mode="r:*")
    except (OSError, tarfile.TarError) as exc:
        raise AcceptanceError(f"source archive is not readable: {archive}") from exc
    with handle:
        for member in handle.getmembers():
            if member.issym() or member.islnk() or not (member.isdir() or member.isfile()):
                raise AcceptanceError(f"source archive contains an unsafe member: {member.name!r}")
            parts = Path(member.name).parts
            if Path(member.name).is_absolute() or ".." in parts:
                raise AcceptanceError(f"source archive contains an unsafe path: {member.name!r}")
            target = destination.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if member.isdir():
                target.mkdir(exist_ok=True)
                continue
            source = handle.extractfile(member)
            if source is None:
                raise AcceptanceError(f"source archive member is unreadable: {member.name!r}")
            with source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
    if (destination / "pyproject.toml").is_file():
        return destination
    roots = [path for path in destination.iterdir() if path.is_dir()]
    candidates = [path for path in roots if (path / "pyproject.toml").is_file()]
    if len(candidates) != 1:
        raise AcceptanceError("source archive must contain one project root with pyproject.toml")
    return candidates[0]


def _run_check(spec: CheckSpec, *, cwd: Path) -> CheckResult:
    started = time.monotonic()
    forbidden = {"--allow-sealed-test", "sealed_final_evaluation"}
    if forbidden.intersection(spec.argv):
        return CheckResult(
            spec.name,
            "error",
            None,
            spec.argv,
            0.0,
            detail="sealed evaluation authorization is forbidden in the R5 acceptance workflow",
        )
    try:
        completed = subprocess.run(
            list(spec.argv),
            cwd=cwd,
            env=spec.environment,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return CheckResult(
            spec.name,
            "error",
            None,
            spec.argv,
            time.monotonic() - started,
            detail=str(exc),
        )
    status = "passed" if completed.returncode == 0 else "failed"
    return CheckResult(
        spec.name,
        status,
        completed.returncode,
        spec.argv,
        time.monotonic() - started,
        stdout_tail=_tail(completed.stdout),
        stderr_tail=_tail(completed.stderr),
    )


def _result_status_for_artifact(result: CheckResult) -> CheckResult:
    """Classify artifact availability and owner metadata without treating either as a pass."""
    if result.name != "artifact_preflight" or result.status == "passed":
        return result
    combined = f"{result.stdout_tail}\n{result.stderr_tail}\n{result.detail or ''}"
    normalized = combined.lower()
    missing = any(
        marker in normalized
        for marker in ("missing file", "missing directory", "missing bundle file")
    )
    invalid = any(
        marker in normalized
        for marker in (
            "sha-256 mismatch",
            "bundle sha-256 mismatch",
            "size mismatch",
            "record count mismatch",
            "ordered sample digest mismatch",
            "contract_invalid",
            "unable to read metadata",
        )
    )
    owner_required = "owner-required fields unresolved" in normalized
    if missing:
        status = "artifact_missing"
        detail = "required artifact files are missing"
        if owner_required:
            detail += "; owner-required metadata is also unresolved"
    elif invalid or owner_required:
        status = "artifact_invalid" if invalid else "owner_required"
        detail = (
            "artifact files or contract metadata failed verification"
            if invalid
            else "artifact contract metadata requires owner resolution"
        )
    else:
        status = "artifact_invalid"
        detail = "artifact preflight failed without a recognized safe category"
    return CheckResult(
        result.name,
        status,
        result.returncode,
        result.command,
        result.duration_seconds,
        result.stdout_tail,
        result.stderr_tail,
        detail,
    )


def _write_results(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "r5-acceptance.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# R5 acceptance result",
        "",
        f"- verdict: `{payload['verdict']}`",
        f"- test_split_accessed: `{payload['test_split_accessed']}`",
        f"- source: `{payload['source']['provenance']['source']}`",
        f"- commit: `{payload['source']['commit_sha']}`",
        "",
        "| Check | Status | Return code |",
        "| --- | --- | ---: |",
    ]
    for result in payload["checks"]:
        lines.append(f"| {result['name']} | {result['status']} | {result['returncode']} |")
    lines.extend(["", "This report excludes sealed evaluation and contains no credentials.\n"])
    (output_dir / "r5-acceptance.md").write_text("\n".join(lines), encoding="utf-8")


def _verdict(results: Iterable[CheckResult]) -> str:
    values = list(results)
    quality_names = {"ruff_check", "ruff_format", "node_engine"}
    if any(
        result.name in quality_names and result.status in {"failed", "error", "blocked"}
        for result in values
    ):
        return "R5_BLOCKED_BY_QUALITY_GATE"
    if any(result.status in {"failed", "error"} for result in values):
        return "R5_BLOCKED_BY_CONFIRMED_DEFECT"
    if any(
        result.status
        in {
            "artifact_missing",
            "artifact_invalid",
            "artifact_delivery_failed",
            "artifact_mutated",
            "artifact_cleanup_failed",
        }
        for result in values
    ):
        return "R5_BLOCKED_BY_ARTIFACT_PROVENANCE"
    if any(result.status == "owner_required" for result in values):
        return "R5_BLOCKED_BY_ARTIFACT_PROVENANCE"
    if any(result.status in {"blocked", "not_run"} for result in values):
        return "R5_BLOCKED_BY_OWNER_DECISION"
    return "R5_READY_FOR_MERGE"


def _blockers(results: Iterable[CheckResult]) -> list[dict[str, str]]:
    """Report independent blocker categories even when the verdict has one headline."""
    findings: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    test_checks = {
        "optional_dependency_tests",
        "hermetic_pytest",
        "artifact_pytest",
        "frontend_vitest",
        "frontend_typecheck",
        "frontend_build",
        "isolated_backend_and_playwright",
    }

    def add(category: str, result: CheckResult) -> None:
        key = (category, result.name)
        if key in seen:
            return
        seen.add(key)
        findings.append(
            {
                "category": category,
                "check": result.name,
                "status": result.status,
                "detail": result.detail or "",
            }
        )

    for result in results:
        combined = f"{result.stdout_tail}\n{result.stderr_tail}\n{result.detail or ''}".lower()
        if result.name == "node_engine" and result.status != "passed":
            add("node_runtime_incompatible", result)
        if result.name == "artifact_preflight":
            if result.status == "artifact_missing" or "missing file" in combined:
                add("artifact_files_missing", result)
            if result.status == "artifact_invalid" or "mismatch" in combined:
                add("artifact_files_invalid", result)
            if "owner-required fields unresolved" in combined:
                add("owner_required_metadata", result)
        if result.name == "post_run_provenance" and result.status != "passed":
            add("source_provenance_failure", result)
        if result.name == "artifact_delivery" and result.status != "passed":
            add("artifact_delivery_failure", result)
        if result.name == "artifact_integrity" and result.status != "passed":
            add("artifact_mutation_detected", result)
        if result.name == "artifact_cleanup" and result.status != "passed":
            add("artifact_cleanup_failure", result)
        if result.name in test_checks and result.status in {"failed", "error"}:
            add("test_failure", result)
        if result.status in {"failed", "error"} and result.name not in test_checks:
            add("check_failure", result)
        if result.status == "not_run":
            add("required_check_not_run", result)
    return findings


def run_acceptance(args: argparse.Namespace) -> int:
    """Execute the workflow and persist machine/human results outside source."""
    if args.dry_run:
        cache_root = Path(args.cache_dir or tempfile.gettempdir()) / "medtext2kg-r5-acceptance"
        commands = build_acceptance_commands(
            ROOT_DIR,
            cache_root=cache_root,
            artifact_root=args.artifact_root,
            include_e2e=False,
            artifact_contract=args.artifact_contract,
        )
        print(
            json.dumps(
                {"version": ACCEPTANCE_VERSION, "commands": [list(c.argv) for c in commands]},
                indent=2,
            )
        )
        return 0
    values = (
        args.source_archive,
        args.source_archive_sha256,
        args.source_commit_sha,
        args.source_repository,
    )
    if not all(value is not None for value in values):
        raise AcceptanceError(
            "real acceptance requires --source-archive, --source-archive-sha256, "
            "--source-commit-sha and --source-repository"
        )
    if not SHA256_RE.fullmatch(args.source_archive_sha256):
        raise AcceptanceError("source archive SHA-256 must be lowercase hexadecimal")
    if not COMMIT_RE.fullmatch(args.source_commit_sha):
        raise AcceptanceError("source commit SHA must be a 40-character hexadecimal SHA")
    protocol_values = (
        args.protocol_document,
        args.protocol_document_sha256,
        args.metric_matrix_document,
        args.metric_matrix_document_sha256,
    )
    if not all(value is not None for value in protocol_values):
        raise AcceptanceError(
            "real acceptance requires explicit external protocol and metric-matrix paths "
            "with their SHA-256 values"
        )
    archive = Path(args.source_archive).expanduser().resolve()
    repository = Path(args.source_repository).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    cache_parent = Path(args.cache_dir).expanduser().resolve() if args.cache_dir else None
    checks: list[CheckResult] = []
    started = time.monotonic()
    workspace_path_for_cleanup: Path | None = None
    source_manifest_sha256 = ""
    provenance: dict[str, Any] = {}
    final_provenance: dict[str, Any] = {}
    cache_root: Path | None = None
    commands: list[CheckSpec] = []
    artifact_root: Path | None = None
    artifact_delivery: dict[str, Any] | None = None
    protocol_inputs: dict[str, dict[str, str]] | None = None
    artifact_contract = Path(args.artifact_contract)
    if artifact_contract.is_absolute() or ".." in artifact_contract.parts:
        raise AcceptanceError("artifact contract must be a source-relative path")
    with tempfile.TemporaryDirectory(
        prefix="medtext2kg-r5-source-", ignore_cleanup_errors=True
    ) as workspace:
        workspace_path = Path(workspace)
        workspace_path_for_cleanup = workspace_path
        source_root = _safe_extract(archive, workspace_path / "source")
        protocol_inputs = _resolve_external_protocol_inputs(
            protocol_document=args.protocol_document,
            protocol_document_sha256=args.protocol_document_sha256,
            metric_matrix_document=args.metric_matrix_document,
            metric_matrix_document_sha256=args.metric_matrix_document_sha256,
            source_root=source_root,
            source_repository=repository,
        )
        checks.append(
            CheckResult(
                "protocol_input_preflight",
                "passed",
                0,
                ("verify_external_protocol_inputs",),
                0.0,
                detail="protocol and metric matrix SHA-256 values verified",
            )
        )
        provenance = verify_archive_provenance(
            archive,
            expected_sha256=args.source_archive_sha256,
            commit_sha=args.source_commit_sha,
            repository=repository,
            extracted_root=source_root,
        )
        relevant_paths = _discover_test_relevant_paths(source_root)
        source_manifest_sha256 = _source_manifest_hash(source_root, relevant_paths)
        cache_root = cache_parent or workspace_path / "caches"
        cache_root.mkdir(parents=True, exist_ok=True)
        if args.artifact_root is not None:
            artifact_root = _resolve_external_artifact_root(
                args.artifact_root, source_root=source_root
            )
        checks.append(check_node_compatibility(source_root))
        commands = build_acceptance_commands(
            source_root,
            cache_root=cache_root,
            artifact_root=artifact_root,
            archive=archive,
            archive_sha256=args.source_archive_sha256,
            commit_sha=args.source_commit_sha,
            repository=repository,
            include_artifact_tests=True,
            include_e2e=True,
            artifact_contract=artifact_contract,
            protocol_document=Path(protocol_inputs["protocol_document"]["path"]),
            protocol_document_sha256=protocol_inputs["protocol_document"]["sha256"],
            metric_matrix_document=Path(protocol_inputs["metric_matrix_document"]["path"]),
            metric_matrix_document_sha256=protocol_inputs["metric_matrix_document"]["sha256"],
        )
        artifact_ready = False
        artifact_block_reason = "artifact preflight did not verify all required artifacts"
        for spec in commands:
            if spec.name in {"artifact_test_inventory", "artifact_pytest"} and not artifact_ready:
                checks.append(
                    CheckResult(
                        spec.name,
                        "not_run",
                        None,
                        spec.argv,
                        0.0,
                        detail=artifact_block_reason,
                    )
                )
                continue
            result = _result_status_for_artifact(_run_check(spec, cwd=source_root))
            checks.append(result)
            if spec.name == "artifact_preflight":
                artifact_ready = result.status == "passed"
                if artifact_ready and artifact_root is not None:
                    try:
                        artifact_delivery = stage_verified_artifacts(
                            source_root,
                            artifact_root,
                            contract_path=source_root / artifact_contract,
                            tier_id="artifact_backed",
                        )
                    except (AcceptanceError, ArtifactContractError, OSError) as exc:
                        artifact_ready = False
                        artifact_block_reason = f"artifact delivery failed safely: {exc}"
                        checks.append(
                            CheckResult(
                                "artifact_delivery",
                                "artifact_delivery_failed",
                                None,
                                ("verified_external_artifact_delivery",),
                                0.0,
                                detail=str(exc),
                            )
                        )
                    else:
                        checks.append(
                            CheckResult(
                                "artifact_delivery",
                                "passed",
                                0,
                                ("verified_external_artifact_delivery",),
                                0.0,
                                detail=(
                                    f"staged {len(artifact_delivery['staged_paths'])} declared "
                                    "artifact paths into an isolated snapshot"
                                ),
                            )
                        )
                elif not artifact_ready:
                    artifact_block_reason = result.detail or artifact_block_reason
        if artifact_ready:
            integrity_started = time.monotonic()
            try:
                if artifact_delivery is not None:
                    integrity_detail = verify_staged_artifacts(artifact_delivery, phase="post_test")
                else:
                    contract = load_artifact_contract(source_root / artifact_contract)
                    post_test_preflight = preflight_artifacts(
                        contract, root=source_root, tier_id="artifact_backed"
                    )
                    if not post_test_preflight.valid:
                        raise AcceptanceError(
                            "source artifact changed during tests: "
                            + "; ".join(post_test_preflight.errors[:4])
                        )
                    integrity_detail = {
                        "phase": "post_test",
                        "files_verified": len(post_test_preflight.selected_artifact_ids),
                    }
            except (AcceptanceError, ArtifactContractError, OSError) as exc:
                checks.append(
                    CheckResult(
                        "artifact_integrity",
                        "artifact_mutated",
                        None,
                        ("verified_artifact_postcheck",),
                        time.monotonic() - integrity_started,
                        detail=str(exc),
                    )
                )
            else:
                checks.append(
                    CheckResult(
                        "artifact_integrity",
                        "passed",
                        0,
                        ("verified_artifact_postcheck",),
                        time.monotonic() - integrity_started,
                        detail=(
                            f"verified {integrity_detail['files_verified']} artifact files "
                            "after tests"
                        ),
                    )
                )
        post_started = time.monotonic()
        try:
            _resolve_external_protocol_inputs(
                protocol_document=Path(protocol_inputs["protocol_document"]["path"]),
                protocol_document_sha256=protocol_inputs["protocol_document"]["sha256"],
                metric_matrix_document=Path(protocol_inputs["metric_matrix_document"]["path"]),
                metric_matrix_document_sha256=protocol_inputs["metric_matrix_document"]["sha256"],
                source_root=source_root,
                source_repository=repository,
            )
        except (AcceptanceError, OSError) as exc:
            checks.append(
                CheckResult(
                    "protocol_input_integrity",
                    "failed",
                    None,
                    ("verify_external_protocol_inputs_after_tests",),
                    time.monotonic() - post_started,
                    detail=str(exc),
                )
            )
        else:
            checks.append(
                CheckResult(
                    "protocol_input_integrity",
                    "passed",
                    0,
                    ("verify_external_protocol_inputs_after_tests",),
                    time.monotonic() - post_started,
                    detail="protocol and metric matrix remained unchanged during acceptance",
                )
            )
        try:
            final_provenance = verify_archive_provenance(
                archive,
                expected_sha256=args.source_archive_sha256,
                commit_sha=args.source_commit_sha,
                repository=repository,
                extracted_root=source_root,
            )
        except (IsolationError, OSError) as exc:
            final_provenance = provenance
            checks.append(
                CheckResult(
                    "post_run_provenance",
                    "failed",
                    None,
                    ("archive_provenance_verification",),
                    time.monotonic() - post_started,
                    detail=str(exc),
                )
            )
        else:
            checks.append(
                CheckResult(
                    "post_run_provenance",
                    "passed",
                    0,
                    ("archive_provenance_verification",),
                    time.monotonic() - post_started,
                )
            )
    cleanup_started = time.monotonic()
    cleanup_error: str | None = None
    cleanup_result: dict[str, Any] = {"verified": False, "files_removed": 0}
    try:
        cleanup_result = verify_artifact_cleanup(artifact_delivery)
        if workspace_path_for_cleanup is None or os.path.lexists(workspace_path_for_cleanup):
            raise AcceptanceError("temporary acceptance workspace was not removed")
    except AcceptanceError as exc:
        cleanup_error = str(exc)
    checks.append(
        CheckResult(
            "artifact_cleanup",
            "artifact_cleanup_failed" if cleanup_error else "passed",
            None if cleanup_error else 0,
            ("verified_temporary_artifact_cleanup",),
            time.monotonic() - cleanup_started,
            detail=cleanup_error
            or f"removed {cleanup_result['files_removed']} staged artifact paths",
        )
    )
    payload = {
        "acceptance_version": ACCEPTANCE_VERSION,
        "started_at_epoch": started,
        "duration_seconds": round(time.monotonic() - started, 3),
        "verdict": _verdict(checks),
        "test_split_accessed": False,
        "source": {
            "commit_sha": args.source_commit_sha,
            "working_tree_dirty": False,
            "source_manifest_sha256": source_manifest_sha256,
            "relevant_paths": relevant_paths,
            "provenance": provenance,
            "post_run_provenance": final_provenance,
        },
        "cache_root": str(cache_root),
        "tool_versions": _tool_versions(
            commands[0].environment if commands and commands[0].environment else None
        ),
        "checks": [result.as_dict() for result in checks],
        "blockers": _blockers(checks),
        "artifact_delivery": artifact_delivery,
        "artifact_root": str(artifact_root) if artifact_root is not None else None,
        "artifact_contract": str(artifact_contract),
        "protocol_inputs": protocol_inputs,
        "sealed_evaluation": {"authorized": False, "accessed": False},
        "cleanup": {
            "temporary_source_removed": workspace_path_for_cleanup is not None
            and not os.path.lexists(workspace_path_for_cleanup),
            "artifact_snapshot_removed": cleanup_result["verified"],
            "artifact_snapshot_paths_removed": cleanup_result["files_removed"],
            "disposable_services": "delegated_to_runner",
        },
    }
    _write_results(output_dir, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if payload["verdict"] == "R5_READY_FOR_MERGE" else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-archive", type=Path)
    parser.add_argument("--source-archive-sha256")
    parser.add_argument("--source-commit-sha")
    parser.add_argument("--source-repository", type=Path)
    parser.add_argument("--protocol-document", type=Path)
    parser.add_argument("--protocol-document-sha256")
    parser.add_argument("--metric-matrix-document", type=Path)
    parser.add_argument("--metric-matrix-document-sha256")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/r5-acceptance"))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        help=(
            "Explicit external root containing contract-declared artifact files. It must be "
            "outside the repository and verified before private snapshot staging."
        ),
    )
    parser.add_argument(
        "--artifact-contract",
        type=Path,
        default=DEFAULT_ARTIFACT_CONTRACT,
        help="Source-relative artifact contract to use for this acceptance run",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return run_acceptance(build_parser().parse_args(argv))
    except (AcceptanceError, IsolationError, OSError, subprocess.SubprocessError) as exc:
        print(f"R5 acceptance blocked safely: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
