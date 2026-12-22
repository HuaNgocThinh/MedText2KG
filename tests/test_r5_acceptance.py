"""Regression tests for the archive-first R5 acceptance harness."""

from __future__ import annotations

import hashlib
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
    optional_tests = next(
        command for command in commands if command.name == "optional_dependency_tests"
    )
    assert (
        "tests/test_ontology_index.py::"
        "test_real_faiss_backend_build_search_save_and_reload_when_installed"
    ) in optional_tests.argv
    assert (
        "tests/test_student_kd_training.py::test_padding_labels_are_always_ignored"
        in optional_tests.argv
    )
    assert all("--allow-sealed-test" not in command.argv for command in commands)


def test_acceptance_environment_does_not_leak_active_project_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", "/user/worktree/src")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/user/worktree/.venv")
    monkeypatch.setenv("VIRTUAL_ENV", "/user/worktree/.venv")
    monkeypatch.setenv("R5_ACCEPTANCE_PROTOCOL_DOCUMENT", "/unverified/protocol.md")
    monkeypatch.setenv("R5_ACCEPTANCE_PROTOCOL_DOCUMENT_SHA256", "a" * 64)

    environment = acceptance._external_environment(tmp_path / "cache")

    assert "PYTHONPATH" not in environment
    assert "UV_PROJECT_ENVIRONMENT" not in environment
    assert "VIRTUAL_ENV" not in environment
    assert "R5_ACCEPTANCE_PROTOCOL_DOCUMENT" not in environment
    assert "R5_ACCEPTANCE_PROTOCOL_DOCUMENT_SHA256" not in environment


def test_acceptance_plan_uses_explicit_external_artifact_root(tmp_path):
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    commands = acceptance.build_acceptance_commands(
        tmp_path / "source",
        cache_root=tmp_path / "cache",
        artifact_root=artifact_root,
        include_e2e=False,
    )

    preflight = next(command for command in commands if command.name == "artifact_preflight")
    assert preflight.argv[preflight.argv.index("--root") + 1] == str(artifact_root.resolve())


def test_acceptance_plan_passes_checksum_pinned_external_protocol_inputs(tmp_path):
    protocol = tmp_path / "protocol.md"
    matrix = tmp_path / "metric-matrix.md"
    protocol.write_text("protocol", encoding="utf-8")
    matrix.write_text("matrix", encoding="utf-8")
    protocol_sha = hashlib.sha256(protocol.read_bytes()).hexdigest()
    matrix_sha = hashlib.sha256(matrix.read_bytes()).hexdigest()

    commands = acceptance.build_acceptance_commands(
        tmp_path / "source",
        cache_root=tmp_path / "cache",
        include_e2e=False,
        protocol_document=protocol,
        protocol_document_sha256=protocol_sha,
        metric_matrix_document=matrix,
        metric_matrix_document_sha256=matrix_sha,
    )

    pytest_command = next(command for command in commands if command.name == "hermetic_pytest")
    assert pytest_command.environment["R5_ACCEPTANCE_PROTOCOL_DOCUMENT"] == str(protocol.resolve())
    assert pytest_command.environment["R5_ACCEPTANCE_PROTOCOL_DOCUMENT_SHA256"] == protocol_sha
    assert pytest_command.environment["R5_ACCEPTANCE_METRIC_MATRIX_DOCUMENT"] == str(
        matrix.resolve()
    )
    assert pytest_command.environment["R5_ACCEPTANCE_METRIC_MATRIX_DOCUMENT_SHA256"] == matrix_sha


def test_acceptance_rejects_external_protocol_checksum_mismatch(tmp_path):
    protocol = tmp_path / "protocol.md"
    protocol.write_text("protocol", encoding="utf-8")

    with pytest.raises(acceptance.AcceptanceError, match="SHA-256 mismatch"):
        acceptance._resolve_external_protocol_file(
            protocol,
            "0" * 64,
            source_root=tmp_path / "source",
            label="protocol document",
        )


def test_acceptance_rejects_protocol_input_inside_independent_repository(tmp_path):
    repository = tmp_path / "independent-repository"
    repository.mkdir()
    protocol = repository / "protocol.md"
    protocol.write_text("protocol", encoding="utf-8")
    digest = hashlib.sha256(protocol.read_bytes()).hexdigest()

    with pytest.raises(acceptance.AcceptanceError, match="independent repository"):
        acceptance._resolve_external_protocol_file(
            protocol,
            digest,
            source_root=tmp_path / "source",
            source_repository=repository,
            label="protocol document",
        )


def test_acceptance_requires_all_external_protocol_inputs_together(tmp_path):
    protocol = tmp_path / "protocol.md"
    protocol.write_text("protocol", encoding="utf-8")

    with pytest.raises(acceptance.AcceptanceError, match="all four"):
        acceptance.build_acceptance_commands(
            tmp_path / "source",
            cache_root=tmp_path / "cache",
            include_e2e=False,
            protocol_document=protocol,
        )


def test_acceptance_rejects_artifact_root_overlapping_worktree(tmp_path):
    with pytest.raises(acceptance.AcceptanceError, match="outside"):
        acceptance._resolve_external_artifact_root(acceptance.ROOT_DIR, source_root=tmp_path)


def test_stage_verified_artifacts_copies_only_declared_files(tmp_path):
    source_root = tmp_path / "source"
    external_root = tmp_path / "external"
    source_root.mkdir()
    external_root.mkdir()
    source_bytes = b"declared artifact\n"
    source_path = external_root / "data/raw/source.txt"
    source_path.parent.mkdir(parents=True)
    source_path.write_bytes(source_bytes)
    source_path.chmod(0o640)
    bundle = external_root / "data/processed/index"
    bundle.mkdir(parents=True)
    (bundle / "entities.faiss").write_bytes(b"index")
    (bundle / "metadata.json").write_text("{}", encoding="utf-8")
    bundle_digest = hashlib.sha256()
    for name in ("entities.faiss", "metadata.json"):
        member = bundle / name
        member_digest = hashlib.sha256(member.read_bytes()).hexdigest()
        bundle_digest.update(name.encode("utf-8"))
        bundle_digest.update(b"\0")
        bundle_digest.update(member_digest.encode("ascii"))
        bundle_digest.update(b"\n")
    contract_path = source_root / "configs/artifacts/r5_artifact_contract_v1.yaml"
    contract_path.parent.mkdir(parents=True)
    sha256 = hashlib.sha256(source_bytes).hexdigest()
    contract_path.write_text(
        "\n".join(
            [
                "contract_id: fixture",
                "contract_version: 1",
                "description: fixture contract",
                "test_tiers:",
                "  - id: artifact_backed",
                "    description: fixture artifacts",
                "    requires_preflight: true",
                "    sealed: false",
                "    artifact_ids: [source, index, index_entities, index_metadata]",
                "artifacts:",
                "  - artifact_id: source",
                "    version: v1",
                "    path: data/raw/source.txt",
                "    kind: generated_frozen_dataset",
                "    required: true",
                "    verification_status: verified",
                f"    sha256: {sha256}",
                "    record_format: none",
                "  - artifact_id: index_entities",
                "    version: v1",
                "    path: data/processed/index/entities.faiss",
                "    kind: generated_index_file",
                "    verification_status: verified",
                f"    sha256: {hashlib.sha256(b'index').hexdigest()}",
                "    record_format: none",
                "  - artifact_id: index_metadata",
                "    version: v1",
                "    path: data/processed/index/metadata.json",
                "    kind: generated_index_metadata",
                "    verification_status: verified",
                f"    sha256: {hashlib.sha256(b'{}').hexdigest()}",
                "    record_format: none",
                "  - artifact_id: index",
                "    version: v1",
                "    path: data/processed/index",
                "    kind: index_bundle",
                "    required: true",
                "    verification_status: verified",
                f"    bundle_sha256: {bundle_digest.hexdigest()}",
                "    files: [entities.faiss, metadata.json]",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    delivery = acceptance.stage_verified_artifacts(
        source_root,
        external_root,
        contract_path=contract_path,
    )

    assert delivery["mode"] == "verified_external_snapshot"
    assert (source_root / "data/raw/source.txt").is_file()
    assert not (source_root / "data/raw/source.txt").is_symlink()
    assert (source_root / "data/raw/source.txt").read_bytes() == source_bytes
    assert (source_root / "data/raw/source.txt").stat().st_mode & 0o777 == 0o640
    assert (source_root / "data/processed/index/entities.faiss").is_file()
    assert not (source_root / "data/processed/index/entities.faiss").is_symlink()
    assert source_path.read_bytes() == source_bytes


def test_staged_bundle_detects_external_addition_after_snapshot(tmp_path):
    source_root = tmp_path / "source"
    external_root = tmp_path / "external"
    source_root.mkdir()
    bundle = external_root / "data/processed/index"
    bundle.mkdir(parents=True)
    (bundle / "entities.faiss").write_bytes(b"index")
    (bundle / "metadata.json").write_text("{}", encoding="utf-8")
    digest = hashlib.sha256()
    for name in ("entities.faiss", "metadata.json"):
        member = bundle / name
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(member.read_bytes()).hexdigest().encode())
        digest.update(b"\n")
    contract_path = source_root / "contract.yaml"
    contract_path.write_text(
        "\n".join(
            [
                "contract_id: fixture",
                "contract_version: 1",
                "description: fixture",
                "test_tiers:",
                "  - id: artifact_backed",
                "    description: selected",
                "    artifact_ids: [index]",
                "artifacts:",
                "  - artifact_id: index",
                "    version: v1",
                "    path: data/processed/index",
                "    kind: index_bundle",
                "    verification_status: verified",
                f"    bundle_sha256: {digest.hexdigest()}",
                "    files: [entities.faiss, metadata.json]",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    delivery = acceptance.stage_verified_artifacts(
        source_root,
        external_root,
        contract_path=contract_path,
    )
    (bundle / "unexpected.bin").write_bytes(b"unexpected")

    with pytest.raises(acceptance.AcceptanceError, match="external artifact bundle contents"):
        acceptance.verify_staged_artifacts(delivery, phase="post_test")


def test_staged_scope_detects_added_file_when_source_directory_preexists(tmp_path):
    source_root = tmp_path / "source"
    external_root = tmp_path / "external"
    source_root.mkdir()
    external_root.mkdir()
    (source_root / "data/raw").mkdir(parents=True)
    (source_root / "data/raw/.gitkeep").write_text("", encoding="utf-8")
    artifact = external_root / "data/raw/source.txt"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("artifact", encoding="utf-8")
    contract_path = source_root / "contract.yaml"
    contract_path.write_text(
        "\n".join(
            [
                "contract_id: fixture",
                "contract_version: 1",
                "description: fixture",
                "test_tiers:",
                "  - id: artifact_backed",
                "    description: selected",
                "    artifact_ids: [artifact]",
                "artifacts:",
                "  - artifact_id: artifact",
                "    version: v1",
                "    path: data/raw/source.txt",
                "    kind: generated_frozen_dataset",
                "    verification_status: verified",
                f"    sha256: {hashlib.sha256(b'artifact').hexdigest()}",
                "    record_format: none",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    delivery = acceptance.stage_verified_artifacts(
        source_root,
        external_root,
        contract_path=contract_path,
    )
    (source_root / "data/raw/added-after-stage.txt").write_text("unexpected", encoding="utf-8")

    with pytest.raises(acceptance.AcceptanceError, match="scope changed"):
        acceptance.verify_staged_artifacts(delivery, phase="post_test")


def test_stage_verified_artifacts_rejects_unexpected_bundle_path(tmp_path):
    source_root = tmp_path / "source"
    external_root = tmp_path / "external"
    source_root.mkdir()
    bundle = external_root / "data/processed/index"
    bundle.mkdir(parents=True)
    (bundle / "declared.bin").write_bytes(b"declared")
    (bundle / "metadata.json").write_text("{}", encoding="utf-8")
    (bundle / "unexpected.bin").write_bytes(b"unexpected")
    contract_path = source_root / "configs/artifacts/r5_artifact_contract_v1.yaml"
    contract_path.parent.mkdir(parents=True)
    digest = hashlib.sha256()
    for name, value in (("declared.bin", b"declared"), ("metadata.json", b"{}")):
        member_hash = hashlib.sha256(value).hexdigest()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(member_hash.encode("ascii"))
        digest.update(b"\n")
    contract_path.write_text(
        "\n".join(
            [
                "contract_id: fixture",
                "contract_version: 1",
                "description: fixture contract",
                "test_tiers:",
                "  - id: artifact_backed",
                "    description: fixture artifacts",
                "    artifact_ids: [index]",
                "artifacts:",
                "  - artifact_id: index",
                "    version: v1",
                "    path: data/processed/index",
                "    kind: index_bundle",
                "    verification_status: verified",
                f"    bundle_sha256: {digest.hexdigest()}",
                "    files: [declared.bin, metadata.json]",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(acceptance.AcceptanceError, match="unexpected"):
        acceptance.stage_verified_artifacts(
            source_root,
            external_root,
            contract_path=contract_path,
        )


def test_stage_verified_artifacts_refuses_existing_destination(tmp_path):
    source_root = tmp_path / "source"
    external_root = tmp_path / "external"
    source_root.mkdir()
    external_root.mkdir()
    external_file = external_root / "artifact.txt"
    external_file.write_text("external", encoding="utf-8")
    destination = source_root / "artifact.txt"
    destination.write_text("tracked", encoding="utf-8")
    contract_path = source_root / "contract.yaml"
    contract_path.write_text(
        "\n".join(
            [
                "contract_id: fixture",
                "contract_version: 1",
                "description: fixture",
                "test_tiers:",
                "  - id: artifact_backed",
                "    description: fixture",
                "    artifact_ids: [artifact]",
                "artifacts:",
                "  - artifact_id: artifact",
                "    version: v1",
                "    path: artifact.txt",
                "    kind: generated_frozen_dataset",
                "    verification_status: optional",
                "    record_format: none",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(acceptance.AcceptanceError, match="overwrite"):
        acceptance.stage_verified_artifacts(
            source_root,
            external_root,
            contract_path=contract_path,
        )


def test_stage_verified_artifacts_rechecks_hash_before_staging(tmp_path):
    source_root = tmp_path / "source"
    external_root = tmp_path / "external"
    source_root.mkdir()
    external_root.mkdir()
    (external_root / "artifact.txt").write_text("actual", encoding="utf-8")
    contract_path = source_root / "contract.yaml"
    contract_path.write_text(
        "\n".join(
            [
                "contract_id: fixture",
                "contract_version: 1",
                "description: fixture",
                "test_tiers:",
                "  - id: artifact_backed",
                "    description: fixture",
                "    artifact_ids: [artifact]",
                "artifacts:",
                "  - artifact_id: artifact",
                "    version: v1",
                "    path: artifact.txt",
                "    kind: generated_frozen_dataset",
                "    verification_status: verified",
                f"    sha256: '{'0' * 64}'",
                "    record_format: none",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(acceptance.AcceptanceError, match="preflight"):
        acceptance.stage_verified_artifacts(
            source_root,
            external_root,
            contract_path=contract_path,
        )
    assert not (source_root / "artifact.txt").exists()


def test_stage_verified_artifacts_rejects_missing_owner_metadata(tmp_path):
    source_root = tmp_path / "source"
    external_root = tmp_path / "external"
    source_root.mkdir()
    external_root.mkdir()
    (external_root / "artifact.txt").write_text("artifact", encoding="utf-8")
    contract_path = source_root / "contract.yaml"
    contract_path.write_text(
        "\n".join(
            [
                "contract_id: fixture",
                "contract_version: 1",
                "description: fixture contract",
                "test_tiers:",
                "  - id: artifact_backed",
                "    description: fixture artifacts",
                "    artifact_ids: [artifact]",
                "artifacts:",
                "  - artifact_id: artifact",
                "    version: v1",
                "    path: artifact.txt",
                "    kind: generated_frozen_dataset",
                "    required: true",
                "    verification_status: owner_required",
                "    owner_required: [resolved_model_revision]",
                "    record_format: none",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(acceptance.AcceptanceError, match="preflight"):
        acceptance.stage_verified_artifacts(
            source_root,
            external_root,
            contract_path=contract_path,
        )


def test_stage_verified_artifacts_rejects_missing_file(tmp_path):
    source_root = tmp_path / "source"
    external_root = tmp_path / "external"
    source_root.mkdir()
    external_root.mkdir()
    contract_path = source_root / "contract.yaml"
    contract_path.write_text(
        "\n".join(
            [
                "contract_id: fixture",
                "contract_version: 1",
                "description: fixture contract",
                "test_tiers:",
                "  - id: artifact_backed",
                "    description: fixture artifacts",
                "    artifact_ids: [artifact]",
                "artifacts:",
                "  - artifact_id: artifact",
                "    version: v1",
                "    path: missing.txt",
                "    kind: generated_frozen_dataset",
                "    required: true",
                "    verification_status: verified",
                f"    sha256: '{'0' * 64}'",
                "    record_format: none",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(acceptance.AcceptanceError, match="preflight"):
        acceptance.stage_verified_artifacts(
            source_root,
            external_root,
            contract_path=contract_path,
        )


def _write_acceptance_fixture_archive(tmp_path: Path) -> tuple[Path, Path, str]:
    """Create a minimal archive/authorized artifact pair for orchestration tests."""
    archive = tmp_path / "source.tar"
    artifact_bytes = b"fixture artifact\n"
    artifact_sha256 = hashlib.sha256(artifact_bytes).hexdigest()
    contract_lines = [
        "contract_id: fixture",
        "contract_version: 1",
        "description: fixture contract",
        "test_tiers:",
        "  - id: artifact_backed",
        "    description: fixture artifacts",
        "    requires_preflight: true",
        "    sealed: false",
        "    artifact_ids: [artifact]",
        "artifacts:",
        "  - artifact_id: artifact",
        "    version: v1",
        "    path: data/raw/source.txt",
        "    kind: generated_frozen_dataset",
        "    required: true",
        "    verification_status: verified",
        f"    sha256: {artifact_sha256}",
        "    record_format: none",
    ]
    contract = ("\n".join(contract_lines) + "\n").encode()
    with tarfile.open(archive, "w") as handle:
        files = {
            "fixture/pyproject.toml": b"[project]\nname='fixture'\nversion='0.0.0'\n",
            "fixture/configs/artifacts/r5_artifact_contract_v1.yaml": contract,
        }
        for name, payload in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            handle.addfile(info, io.BytesIO(payload))
    artifact_root = tmp_path / "authorized-artifacts"
    artifact_path = artifact_root / "data/raw/source.txt"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_bytes(artifact_bytes)
    return archive, artifact_root, hashlib.sha256(archive.read_bytes()).hexdigest()


def _stub_archive_provenance(archive_sha256: str):
    return lambda *args, **kwargs: {
        "source": "verified_archive_git_bound",
        "archive_sha256": archive_sha256,
        "commit_sha": "a" * 40,
        "source_tree_sha256": "b" * 64,
        "git_tree_sha256": "c" * 64,
    }


def _acceptance_fixture_args(
    archive: Path,
    archive_sha256: str,
    repository: Path,
    artifact_root: Path,
    output_dir: Path,
    cache_dir: Path,
):
    protocol = cache_dir.parent / "protocol.md"
    matrix = cache_dir.parent / "metric-matrix.md"
    protocol.write_text("protocol test input", encoding="utf-8")
    matrix.write_text("matrix test input", encoding="utf-8")
    return acceptance.build_parser().parse_args(
        [
            "--source-archive",
            str(archive),
            "--source-archive-sha256",
            archive_sha256,
            "--source-commit-sha",
            "a" * 40,
            "--source-repository",
            str(repository),
            "--protocol-document",
            str(protocol),
            "--protocol-document-sha256",
            hashlib.sha256(protocol.read_bytes()).hexdigest(),
            "--metric-matrix-document",
            str(matrix),
            "--metric-matrix-document-sha256",
            hashlib.sha256(matrix.read_bytes()).hexdigest(),
            "--artifact-root",
            str(artifact_root),
            "--output-dir",
            str(output_dir),
            "--cache-dir",
            str(cache_dir),
        ]
    )


def test_acceptance_orchestrator_delivers_verified_artifacts(monkeypatch, tmp_path):
    archive, artifact_root, archive_sha256 = _write_acceptance_fixture_archive(tmp_path)
    repository = tmp_path / "independent-repository"
    repository.mkdir()
    output_dir = tmp_path / "results"
    monkeypatch.setattr(
        acceptance, "verify_archive_provenance", _stub_archive_provenance(archive_sha256)
    )
    monkeypatch.setattr(
        acceptance,
        "check_node_compatibility",
        lambda root: acceptance.CheckResult("node_engine", "passed", 0, ("node",), 0.0),
    )
    monkeypatch.setattr(
        acceptance,
        "_run_check",
        lambda spec, *, cwd: acceptance.CheckResult(spec.name, "passed", 0, spec.argv, 0.0),
    )

    args = _acceptance_fixture_args(
        archive,
        archive_sha256,
        repository,
        artifact_root,
        output_dir,
        tmp_path / "cache",
    )

    assert acceptance.run_acceptance(args) == 0
    result = json.loads((output_dir / "r5-acceptance.json").read_text(encoding="utf-8"))
    assert result["verdict"] == "R5_READY_FOR_MERGE"
    assert result["artifact_delivery"]["mode"] == "verified_external_snapshot"
    assert result["cleanup"]["artifact_snapshot_removed"] is True
    assert (
        next(item for item in result["checks"] if item["name"] == "artifact_delivery")["status"]
        == "passed"
    )


def test_acceptance_orchestrator_blocks_artifact_tests_on_preflight_failure(monkeypatch, tmp_path):
    archive, artifact_root, archive_sha256 = _write_acceptance_fixture_archive(tmp_path)
    repository = tmp_path / "independent-repository"
    repository.mkdir()
    output_dir = tmp_path / "results"
    monkeypatch.setattr(
        acceptance, "verify_archive_provenance", _stub_archive_provenance(archive_sha256)
    )
    monkeypatch.setattr(
        acceptance,
        "check_node_compatibility",
        lambda root: acceptance.CheckResult("node_engine", "passed", 0, ("node",), 0.0),
    )

    def fake_run_check(spec, *, cwd):
        if spec.name == "artifact_preflight":
            return acceptance.CheckResult(
                spec.name,
                "failed",
                3,
                spec.argv,
                0.0,
                stdout_tail='{"errors":["artifact: missing file"]}',
            )
        return acceptance.CheckResult(spec.name, "passed", 0, spec.argv, 0.0)

    monkeypatch.setattr(acceptance, "_run_check", fake_run_check)
    args = _acceptance_fixture_args(
        archive,
        archive_sha256,
        repository,
        artifact_root,
        output_dir,
        tmp_path / "cache",
    )

    assert acceptance.run_acceptance(args) == 2
    result = json.loads((output_dir / "r5-acceptance.json").read_text(encoding="utf-8"))
    assert result["verdict"] == "R5_BLOCKED_BY_ARTIFACT_PROVENANCE"
    assert result["artifact_delivery"] is None
    assert {item["category"] for item in result["blockers"]} >= {
        "artifact_files_missing",
        "required_check_not_run",
    }


def test_acceptance_detects_staged_mutation_without_touching_original(monkeypatch, tmp_path):
    archive, artifact_root, archive_sha256 = _write_acceptance_fixture_archive(tmp_path)
    repository = tmp_path / "independent-repository"
    repository.mkdir()
    output_dir = tmp_path / "results"
    original = (artifact_root / "data/raw/source.txt").read_bytes()
    original_mode = (artifact_root / "data/raw/source.txt").stat().st_mode & 0o777
    monkeypatch.setattr(
        acceptance, "verify_archive_provenance", _stub_archive_provenance(archive_sha256)
    )
    monkeypatch.setattr(
        acceptance,
        "check_node_compatibility",
        lambda root: acceptance.CheckResult("node_engine", "passed", 0, ("node",), 0.0),
    )

    def fake_run_check(spec, *, cwd):
        if spec.name == "artifact_pytest":
            (cwd / "data/raw/source.txt").write_bytes(b"test mutation")
        return acceptance.CheckResult(spec.name, "passed", 0, spec.argv, 0.0)

    monkeypatch.setattr(acceptance, "_run_check", fake_run_check)
    args = _acceptance_fixture_args(
        archive,
        archive_sha256,
        repository,
        artifact_root,
        output_dir,
        tmp_path / "cache",
    )

    assert acceptance.run_acceptance(args) == 2
    result = json.loads((output_dir / "r5-acceptance.json").read_text(encoding="utf-8"))
    assert result["verdict"] == "R5_BLOCKED_BY_ARTIFACT_PROVENANCE"
    integrity = next(item for item in result["checks"] if item["name"] == "artifact_integrity")
    assert integrity["status"] == "artifact_mutated"
    assert result["cleanup"]["temporary_source_removed"] is True
    assert result["cleanup"]["artifact_snapshot_removed"] is True
    assert (artifact_root / "data/raw/source.txt").read_bytes() == original
    assert (artifact_root / "data/raw/source.txt").stat().st_mode & 0o777 == original_mode


def test_stage_verified_artifacts_rejects_symlinked_external_path(tmp_path):
    source_root = tmp_path / "source"
    external_root = tmp_path / "external"
    outside = tmp_path / "outside"
    source_root.mkdir()
    external_root.mkdir()
    outside.mkdir()
    (outside / "source.txt").write_text("outside", encoding="utf-8")
    (external_root / "data").symlink_to(outside, target_is_directory=True)
    contract_path = source_root / "contract.yaml"
    contract_path.write_text(
        "\n".join(
            [
                "contract_id: fixture",
                "contract_version: 1",
                "description: fixture contract",
                "test_tiers:",
                "  - id: artifact_backed",
                "    description: fixture artifacts",
                "    artifact_ids: [artifact]",
                "artifacts:",
                "  - artifact_id: artifact",
                "    version: v1",
                "    path: data/source.txt",
                "    kind: generated_frozen_dataset",
                "    verification_status: verified",
                f"    sha256: {hashlib.sha256(b'outside').hexdigest()}",
                "    record_format: none",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(acceptance.AcceptanceError, match="symlink"):
        acceptance.stage_verified_artifacts(
            source_root,
            external_root,
            contract_path=contract_path,
        )


def test_artifact_cleanup_rejects_remaining_snapshot(tmp_path):
    staged = tmp_path / "snapshot.bin"
    staged.write_bytes(b"still present")
    delivery = {
        "files": [{"staged_path": str(staged)}],
        "bundles": [],
    }

    with pytest.raises(acceptance.AcceptanceError, match="not removed"):
        acceptance.verify_artifact_cleanup(delivery)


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


def test_acceptance_verdict_distinguishes_missing_artifacts_from_owner_metadata():
    result = acceptance._result_status_for_artifact(
        acceptance.CheckResult(
            "artifact_preflight",
            "failed",
            3,
            (),
            0.0,
            stdout_tail='{"errors":["dataset: missing file"]}',
        )
    )
    assert result.status == "artifact_missing"
    assert acceptance._verdict([result]) == "R5_BLOCKED_BY_ARTIFACT_PROVENANCE"

    owner = acceptance._result_status_for_artifact(
        acceptance.CheckResult(
            "artifact_preflight",
            "failed",
            3,
            (),
            0.0,
            stdout_tail='{"errors":["index: owner-required fields unresolved: revision"]}',
        )
    )
    assert owner.status == "owner_required"


def test_acceptance_reports_independent_artifact_and_tier_blockers():
    blockers = acceptance._blockers(
        [
            acceptance.CheckResult(
                "artifact_preflight",
                "artifact_missing",
                3,
                (),
                0.0,
                stdout_tail=(
                    '{"errors":["dataset: missing file", '
                    '"index: owner-required fields unresolved: revision"]}'
                ),
            ),
            acceptance.CheckResult(
                "artifact_pytest",
                "not_run",
                None,
                (),
                0.0,
            ),
        ]
    )
    categories = {item["category"] for item in blockers}
    assert categories == {
        "artifact_files_missing",
        "owner_required_metadata",
        "required_check_not_run",
    }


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
