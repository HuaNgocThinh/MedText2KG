"""Regression tests for the archive-first R5 acceptance harness."""

from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import run_r5_acceptance as acceptance  # noqa: E402


def test_acceptance_plan_externalizes_caches_and_disables_ts_incremental(tmp_path):
    cache = tmp_path / "cache"
    commands = acceptance.build_acceptance_commands(
        Path("."),
        cache_root=cache,
        include_e2e=False,
    )

    assert commands
    assert all(
        command.environment["UV_CACHE_DIR"].startswith(str(cache))
        for command in commands
        if command.environment is not None
    )
    pytest_command = next(command for command in commands if command.name == "hermetic_pytest")
    assert any(argument.startswith("cache_dir=") for argument in pytest_command.argv)
    typecheck = next(command for command in commands if command.name == "frontend_typecheck")
    assert "--incremental" in typecheck.argv
    assert "false" in typecheck.argv
    assert all("--allow-sealed-test" not in command.argv for command in commands)


def test_acceptance_plan_requires_verified_archive_for_e2e(tmp_path):
    with pytest.raises(acceptance.AcceptanceError, match="archive.*SHA-256"):
        acceptance.build_acceptance_commands(Path("."), cache_root=tmp_path, include_e2e=True)


def test_acceptance_plan_rejects_cache_inside_source_tree(tmp_path):
    with pytest.raises(acceptance.AcceptanceError, match="outside"):
        acceptance.build_acceptance_commands(
            tmp_path,
            cache_root=tmp_path / ".pytest_cache",
            include_e2e=False,
        )


def test_acceptance_extracts_regular_archive_and_rejects_links(tmp_path):
    archive = tmp_path / "source.tar"
    with tarfile.open(archive, "w") as handle:
        payload = b"[project]\nname='fixture'\nversion='0.0.0'\n"
        info = tarfile.TarInfo("fixture/pyproject.toml")
        info.size = len(payload)
        handle.addfile(info, io.BytesIO(payload))
    root = acceptance._safe_extract(archive, tmp_path / "extract")
    assert root.name == "fixture"
    assert (root / "pyproject.toml").read_bytes() == payload

    unsafe = tmp_path / "unsafe.tar"
    with tarfile.open(unsafe, "w") as handle:
        info = tarfile.TarInfo("fixture/link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        handle.addfile(info)
    with pytest.raises(acceptance.AcceptanceError, match="unsafe"):
        acceptance._safe_extract(unsafe, tmp_path / "unsafe")


def test_acceptance_node_requirement_comes_from_lockfile(tmp_path):
    lockfile = tmp_path / "package-lock.json"
    lockfile.write_text(
        json.dumps(
            {
                "packages": {
                    "": {},
                    "node_modules/a": {"engines": {"node": ">=20.9.0"}},
                    "node_modules/b": {"engines": {"node": ">=22.12.0"}},
                }
            }
        ),
        encoding="utf-8",
    )
    assert acceptance._node_requirement(lockfile) == (22, 12, 0)


def test_acceptance_verdict_keeps_owner_metadata_blocked():
    result = acceptance.CheckResult("artifact_preflight", "owner_required", 3, (), 0.0)
    assert acceptance._verdict([result]) == "R5_BLOCKED_BY_ARTIFACT_PROVENANCE"


def test_acceptance_verdict_classifies_quality_failure():
    result = acceptance.CheckResult("ruff_check", "failed", 1, (), 0.0)
    assert acceptance._verdict([result]) == "R5_BLOCKED_BY_QUALITY_GATE"


def test_acceptance_verdict_classifies_unsupported_node_as_quality_gate():
    result = acceptance.CheckResult("node_engine", "blocked", 0, (), 0.0)
    assert acceptance._verdict([result]) == "R5_BLOCKED_BY_QUALITY_GATE"


def test_acceptance_runner_rejects_sealed_authorization():
    result = acceptance._run_check(
        acceptance.CheckSpec("bad", ("pytest", "--allow-sealed-test")),
        cwd=Path("."),
    )
    assert result.status == "error"
    assert "sealed" in (result.detail or "")
