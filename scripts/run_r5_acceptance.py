#!/usr/bin/env python3
"""Run the reproducible, non-sealed Release 5 acceptance workflow.

The workflow is intentionally archive-first.  A source archive, its SHA-256,
the expected commit and an independent Git repository are required for a real
run.  The archive is extracted into a temporary directory, all test caches are
kept outside that directory, and the extracted tree is verified again after
the tests complete.  This script never passes ``--allow-sealed-test`` and
never opens the sealed evaluation split.

Use ``--dry-run`` to inspect the exact commands without extracting an archive
or starting services.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from r5_04_e2e_runner import (  # noqa: E402
    IsolationError,
    _discover_test_relevant_paths,
    _source_manifest_hash,
    verify_archive_provenance,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
ACCEPTANCE_VERSION = "r5-acceptance-v1"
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


def build_acceptance_commands(
    root: Path,
    *,
    cache_root: Path,
    archive: Path | None = None,
    archive_sha256: str | None = None,
    commit_sha: str | None = None,
    repository: Path | None = None,
    include_artifact_tests: bool = False,
    include_e2e: bool = True,
) -> list[CheckSpec]:
    """Return the deterministic command plan used by a real acceptance run."""
    root = root.resolve()
    cache_root = cache_root.resolve()
    try:
        cache_root.relative_to(root)
    except ValueError:
        pass
    else:
        raise AcceptanceError("acceptance caches must be outside the verified source tree")
    environment = _external_environment(cache_root)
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
                "configs/artifacts/r5_artifact_contract_v1.yaml",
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
    """Classify the known owner-metadata gap without treating it as a test pass."""
    if result.name != "artifact_preflight" or result.status == "passed":
        return result
    combined = f"{result.stdout_tail}\n{result.stderr_tail}"
    if "owner-required fields unresolved" in combined:
        return CheckResult(
            result.name,
            "owner_required",
            result.returncode,
            result.command,
            result.duration_seconds,
            result.stdout_tail,
            result.stderr_tail,
            "artifact contract metadata requires owner resolution",
        )
    return result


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
    if any(result.status == "owner_required" for result in values):
        return "R5_BLOCKED_BY_ARTIFACT_PROVENANCE"
    if any(result.status in {"blocked", "not_run"} for result in values):
        return "R5_BLOCKED_BY_OWNER_DECISION"
    return "R5_READY_FOR_MERGE"


def run_acceptance(args: argparse.Namespace) -> int:
    """Execute the workflow and persist machine/human results outside source."""
    if args.dry_run:
        cache_root = Path(args.cache_dir or tempfile.gettempdir()) / "medtext2kg-r5-acceptance"
        commands = build_acceptance_commands(
            ROOT_DIR,
            cache_root=cache_root,
            include_e2e=False,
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
    archive = Path(args.source_archive).expanduser().resolve()
    repository = Path(args.source_repository).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    cache_parent = Path(args.cache_dir).expanduser().resolve() if args.cache_dir else None
    checks: list[CheckResult] = []
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="medtext2kg-r5-source-") as workspace:
        workspace_path = Path(workspace)
        source_root = _safe_extract(archive, workspace_path / "source")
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
        checks.append(check_node_compatibility(source_root))
        commands = build_acceptance_commands(
            source_root,
            cache_root=cache_root,
            archive=archive,
            archive_sha256=args.source_archive_sha256,
            commit_sha=args.source_commit_sha,
            repository=repository,
            include_artifact_tests=True,
            include_e2e=True,
        )
        artifact_ready = False
        for spec in commands:
            if spec.name in {"artifact_test_inventory", "artifact_pytest"} and not artifact_ready:
                checks.append(
                    CheckResult(
                        spec.name,
                        "not_run",
                        None,
                        spec.argv,
                        0.0,
                        detail="artifact preflight did not resolve required metadata",
                    )
                )
                continue
            result = _result_status_for_artifact(_run_check(spec, cwd=source_root))
            checks.append(result)
            if spec.name == "artifact_preflight":
                artifact_ready = result.status == "passed"
        post_started = time.monotonic()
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
            "tool_versions": _tool_versions(),
            "checks": [result.as_dict() for result in checks],
            "sealed_evaluation": {"authorized": False, "accessed": False},
            "cleanup": {
                "temporary_source_removed": True,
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
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/r5-acceptance"))
    parser.add_argument("--cache-dir", type=Path)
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
