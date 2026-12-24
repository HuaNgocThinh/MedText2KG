"""CLI routing and version-gate regression tests for the R6-05 package tool."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from medtext2kg.datasets import r6_05_pilot as pilot

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = REPOSITORY_ROOT / "scripts" / "prepare_r6_05_pilot_annotation_package.py"
CLI_SPEC = importlib.util.spec_from_file_location("r605_pilot_package_cli", CLI_PATH)
assert CLI_SPEC is not None and CLI_SPEC.loader is not None
cli: ModuleType = importlib.util.module_from_spec(CLI_SPEC)
CLI_SPEC.loader.exec_module(cli)


@pytest.mark.parametrize(
    ("command", "builder_name", "protocol_path", "guideline_path", "root_attribute"),
    [
        (
            "prepare",
            "prepare_r605_artifacts",
            pilot.R605_PROTOCOL_V2_PATH,
            REPOSITORY_ROOT / "configs/benchmarks/r6_05_pilot_annotation_guideline_v1.md",
            "R605_V3_OUTPUT_ROOT",
        ),
        (
            "prepare-v4",
            "prepare_r605_artifacts_v4",
            pilot.R605_PROTOCOL_V3_PATH,
            pilot.R605_GUIDELINE_V2_PATH,
            "R605_V4_OUTPUT_ROOT",
        ),
    ],
)
def test_prepare_commands_route_to_versioned_builder_and_policy(
    command: str,
    builder_name: str,
    protocol_path: Path,
    guideline_path: Path,
    root_attribute: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_root = tmp_path / command
    monkeypatch.setattr(cli, root_attribute, output_root)
    calls: list[dict[str, object]] = []

    def builder(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        return {"valid": True, "artifact_version": "v3" if command == "prepare" else "v4"}

    monkeypatch.setattr(cli, builder_name, builder)

    assert cli.main([command]) == 0
    capsys.readouterr()

    assert calls == [
        {
            "output_root": output_root,
            "repository_root": cli.REPOSITORY_ROOT,
            "protocol_path": protocol_path,
            "guideline_path": guideline_path,
        }
    ]


def _prepare_temporary_v3_v4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path]:
    v3_root = tmp_path / "artifact-v3"
    v4_root = tmp_path / "artifact-v4"
    monkeypatch.setattr(pilot, "R605_V3_OUTPUT_ROOT", v3_root)
    monkeypatch.setattr(pilot, "R605_V4_OUTPUT_ROOT", v4_root)
    monkeypatch.setattr(cli, "R605_V3_OUTPUT_ROOT", v3_root)
    monkeypatch.setattr(cli, "R605_V4_OUTPUT_ROOT", v4_root)
    pilot.prepare_r605_artifacts(
        output_root=v3_root,
        repository_root=REPOSITORY_ROOT,
        protocol_path=pilot.R605_PROTOCOL_V2_PATH,
        guideline_path=REPOSITORY_ROOT
        / "configs/benchmarks/r6_05_pilot_annotation_guideline_v1.md",
    )
    pilot.prepare_r605_artifacts_v4(output_root=v4_root, repository_root=REPOSITORY_ROOT)
    return v3_root, v4_root


def test_generic_verify_accepts_v3_and_v4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    v3_root, v4_root = _prepare_temporary_v3_v4(tmp_path, monkeypatch)

    assert cli.main(["verify", "--output-root", str(v3_root)]) == 0
    assert cli.main(["verify", "--output-root", str(v4_root)]) == 0
    capsys.readouterr()

    assert cli.main(["verify-v4", "--output-root", str(v3_root)]) == 1
    assert "requires artifact version v4" in capsys.readouterr().err
    assert cli.main(["verify-v4", "--output-root", str(v4_root)]) == 0
    capsys.readouterr()


def test_verify_commands_use_versioned_default_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    v3_root = tmp_path / "default-v3"
    v4_root = tmp_path / "default-v4"
    monkeypatch.setattr(cli, "R605_V3_OUTPUT_ROOT", v3_root)
    monkeypatch.setattr(cli, "R605_V4_OUTPUT_ROOT", v4_root)
    calls: list[Path] = []

    def verifier(output_root: Path, *, repository_root: Path) -> dict[str, object]:
        assert repository_root == cli.REPOSITORY_ROOT
        calls.append(output_root)
        version = "v4" if output_root == v4_root else "v3"
        return {"valid": True, "artifact_version": version}

    monkeypatch.setattr(cli, "verify_r605_artifacts", verifier)

    assert cli.main(["verify"]) == 0
    assert cli.main(["verify-v4"]) == 0
    capsys.readouterr()
    assert calls == [v3_root, v4_root]

    assert cli.main(["verify-v4", "--output-root", str(v3_root)]) == 1
    assert "requires artifact version v4" in capsys.readouterr().err
    assert cli.main(["verify-v4", "--output-root", str(v4_root)]) == 0
    capsys.readouterr()


@pytest.mark.parametrize(
    ("command", "version", "root_attribute"),
    [
        ("prepare", "v3", "R605_V3_OUTPUT_ROOT"),
        ("prepare-v4", "v4", "R605_V4_OUTPUT_ROOT"),
    ],
)
def test_prepare_commands_refuse_existing_roots_without_modifying_them(
    command: str,
    version: str,
    root_attribute: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_root = tmp_path / f"existing-{version}"
    output_root.mkdir()
    sentinel = output_root / "existing.txt"
    sentinel.write_text("preserve this existing directory", encoding="utf-8")
    monkeypatch.setattr(pilot, root_attribute, output_root)
    monkeypatch.setattr(cli, root_attribute, output_root)

    assert cli.main([command]) == 1
    assert "refusing overwrite" in capsys.readouterr().err
    assert sentinel.read_text(encoding="utf-8") == "preserve this existing directory"
