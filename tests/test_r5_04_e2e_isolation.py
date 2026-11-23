"""Regression tests for the disposable R5-04 E2E runner safety gates."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import r5_04_e2e_runner as runner  # noqa: E402
from r5_04_e2e_runner import (  # noqa: E402
    DockerDaemon,
    IsolationError,
    RunnerInterrupted,
    _assert_name_free,
    _assert_owned_container,
    _source_manifest_hash,
    _validate_docker_endpoint,
    assert_port_available,
    choose_available_port,
    parse_loopback_endpoint,
    resolve_docker_daemon,
    validate_external_endpoint_overrides,
    validate_frontend_dependencies,
    verify_archive_provenance,
)


@pytest.mark.parametrize(
    "value",
    [
        "http://example.com:18000",
        "http://127.0.0.1.evil:18000",
        "http://localhost:18000",
        "http://user:password@127.0.0.1:18000",
    ],
)
def test_runner_rejects_non_owned_or_ambiguous_endpoints(value):
    with pytest.raises(IsolationError):
        parse_loopback_endpoint(value, name="endpoint", schemes=("http",))


def test_runner_accepts_exact_loopback_only():
    endpoint = parse_loopback_endpoint("http://127.0.0.1:18000", name="endpoint", schemes=("http",))
    assert endpoint.url == "http://127.0.0.1:18000"


def test_runner_rejects_occupied_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        port = occupied.getsockname()[1]
        with pytest.raises(IsolationError, match="occupied"):
            assert_port_available(port)


def test_runner_allocates_distinct_available_ports():
    reserved = set()
    ports = {choose_available_port(None, reserved=reserved) for _ in range(4)}
    assert len(ports) == 4
    assert ports == reserved


def test_runner_rejects_external_service_overrides():
    with pytest.raises(IsolationError, match="externally-owned"):
        validate_external_endpoint_overrides({"R5_E2E_NEO4J_URI": "bolt://127.0.0.1:17687"})


def test_runner_rejects_symlinked_frontend_dependencies(tmp_path):
    frontend = tmp_path / "frontend"
    frontend.mkdir()
    (frontend / "package-lock.json").write_text("{}", encoding="utf-8")
    (frontend / "node_modules").symlink_to(
        tmp_path / "external-node-modules", target_is_directory=True
    )
    with pytest.raises(IsolationError, match="must belong to this source environment"):
        validate_frontend_dependencies(tmp_path)


def test_runner_requires_lockfile_backed_frontend_dependencies(tmp_path):
    frontend = tmp_path / "frontend"
    frontend.mkdir()
    (frontend / "package-lock.json").write_text("{}", encoding="utf-8")
    with pytest.raises(IsolationError, match="node_modules is missing"):
        validate_frontend_dependencies(tmp_path)


def test_backend_integration_cache_must_be_external(tmp_path):
    with pytest.raises(IsolationError, match="outside the source tree"):
        runner._validated_external_cache_dir(runner.ROOT_DIR / ".pytest_cache")
    cache_dir = runner._validated_external_cache_dir(tmp_path / "pytest-cache")
    assert cache_dir.is_dir()


def test_runner_refuses_preexisting_container(monkeypatch):
    def fake_run(*_args, **_kwargs):
        return subprocess.CompletedProcess(args=["docker"], returncode=0, stdout="", stderr="")

    monkeypatch.setattr("r5_04_e2e_runner._run", fake_run)
    with pytest.raises(IsolationError, match="pre-existing container"):
        _assert_name_free("shared-neo4j")


def test_docker_endpoint_accepts_local_unix_socket_and_rejects_remote_transports():
    daemon = _validate_docker_endpoint(
        "unix:///Users/test/.docker/run/docker.sock",
        context="desktop-linux",
        source="docker_context",
    )
    assert daemon == DockerDaemon(
        context="desktop-linux",
        endpoint="unix:///Users/test/.docker/run/docker.sock",
        source="docker_context",
    )
    for endpoint in ("tcp://127.0.0.1:2375", "ssh://user@example.com"):
        with pytest.raises(IsolationError, match="non-local"):
            _validate_docker_endpoint(endpoint, context="remote", source="docker_context")


def test_docker_host_local_unix_override_is_accepted():
    daemon = resolve_docker_daemon({"DOCKER_HOST": "unix:///var/run/docker.sock"})
    assert daemon.context == "<DOCKER_HOST>"
    assert daemon.endpoint == "unix:///var/run/docker.sock"


def test_docker_context_resolution_rejects_remote_context(monkeypatch):
    def fake_run(args, **_kwargs):
        if args[-2:] == ["context", "show"]:
            return subprocess.CompletedProcess(args, 0, stdout="remote\n", stderr="")
        return subprocess.CompletedProcess(
            args,
            0,
            stdout=json.dumps([{"Endpoints": {"docker": {"Host": "ssh://user@example.com"}}}]),
            stderr="",
        )

    monkeypatch.setattr(runner, "_run", fake_run)
    with pytest.raises(IsolationError, match="non-local"):
        resolve_docker_daemon({})


def test_docker_host_remote_override_is_rejected_without_daemon_access():
    with pytest.raises(IsolationError, match="non-local"):
        resolve_docker_daemon({"DOCKER_HOST": "tcp://docker.example.test:2376"})


def test_owned_container_requires_expected_loopback_port_binding(monkeypatch):
    monkeypatch.setattr(
        runner,
        "_docker_json",
        lambda _args: {
            "Name": "/runner-neo4j",
            "Config": {"Labels": {runner.OWNER_LABEL: "owner", runner.ROLE_LABEL: "neo4j"}},
            "State": {"Running": True},
            "HostConfig": {
                "Tmpfs": {"/data": "rw"},
                "Binds": [],
                "PortBindings": {"7687/tcp": [{"HostIp": "127.0.0.1", "HostPort": "12345"}]},
            },
        },
    )
    _assert_owned_container(
        "container-id",
        owner="owner",
        role="neo4j",
        expected_name="runner-neo4j",
        expected_host_port=12345,
        expected_container_port=7687,
    )
    with pytest.raises(IsolationError, match="port binding"):
        _assert_owned_container(
            "container-id",
            owner="owner",
            role="neo4j",
            expected_name="runner-neo4j",
            expected_host_port=12346,
            expected_container_port=7687,
        )


@pytest.mark.parametrize(
    ("image", "image_id", "message"),
    [
        ("redis:7-alpine", "sha256:expected", "image reference"),
        ("neo4j:5.26-community", "sha256:unexpected", "resolved image"),
    ],
)
def test_owned_container_rejects_unexpected_image_identity(monkeypatch, image, image_id, message):
    monkeypatch.setattr(
        runner,
        "_docker_json",
        lambda _args: {
            "Name": "/runner-service",
            "Image": "sha256:actual",
            "Config": {
                "Image": "neo4j:5.26-community",
                "Labels": {runner.OWNER_LABEL: "owner", runner.ROLE_LABEL: "neo4j"},
            },
            "State": {"Running": True},
            "HostConfig": {
                "Tmpfs": {"/data": "rw"},
                "Binds": [],
                "PortBindings": {"7687/tcp": [{"HostIp": "127.0.0.1", "HostPort": "12345"}]},
            },
        },
    )
    with pytest.raises(IsolationError, match=message):
        _assert_owned_container(
            "container-id",
            owner="owner",
            role="neo4j",
            expected_name="runner-service",
            expected_image=image,
            expected_image_id=image_id,
            expected_host_port=12345,
            expected_container_port=7687,
        )


def test_owned_container_accepts_expected_image_reference_and_id(monkeypatch):
    monkeypatch.setattr(
        runner,
        "_docker_json",
        lambda _args: {
            "Name": "/runner-service",
            "Image": "sha256:expected",
            "Config": {
                "Image": "neo4j:5.26-community",
                "Labels": {runner.OWNER_LABEL: "owner", runner.ROLE_LABEL: "neo4j"},
            },
            "State": {"Running": True},
            "HostConfig": {
                "Tmpfs": {"/data": "rw"},
                "Binds": [],
                "PortBindings": {"7687/tcp": [{"HostIp": "127.0.0.1", "HostPort": "12345"}]},
            },
        },
    )
    _assert_owned_container(
        "container-id",
        owner="owner",
        role="neo4j",
        expected_name="runner-service",
        expected_image="neo4j:5.26-community",
        expected_image_id="sha256:expected",
        expected_host_port=12345,
        expected_container_port=7687,
    )


def test_cleanup_refuses_container_when_image_id_resolution_fails(monkeypatch):
    monkeypatch.setattr(
        runner,
        "_docker_json",
        lambda _args: {
            "Name": "/runner-service",
            "Image": "sha256:actual",
            "Config": {
                "Image": "neo4j:5.26-community",
                "Labels": {runner.OWNER_LABEL: "owner", runner.ROLE_LABEL: "neo4j"},
            },
            "State": {"Running": False},
            "HostConfig": {
                "Tmpfs": {"/data": "rw"},
                "Binds": [],
                "PortBindings": {"7687/tcp": [{"HostIp": "127.0.0.1", "HostPort": "12345"}]},
            },
        },
    )
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(runner, "_run", fake_run)
    runner._cleanup_owned(
        {
            "container-id": (
                "runner-service",
                "neo4j",
                12345,
                7687,
                "neo4j:5.26-community",
                None,
            )
        },
        "owner",
    )

    assert not any(args[:3] == ["docker", "rm", "--force"] for args in calls)


def test_image_id_resolution_failure_is_fail_closed(monkeypatch):
    monkeypatch.setattr(
        runner,
        "_run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            args=["docker", "image", "inspect"],
            returncode=1,
            stdout="",
            stderr="image unavailable",
        ),
    )
    with pytest.raises(IsolationError, match="could not resolve Docker image"):
        runner._docker_image_id("neo4j:5.26-community")


def test_runner_signal_handler_is_controlled_for_cleanup():
    with pytest.raises(RunnerInterrupted) as interruption:
        runner._signal_handler(15, None)
    assert interruption.value.signal_number == 15


def test_signal_is_deferred_until_container_registration_section_finishes():
    with pytest.raises(RunnerInterrupted) as interruption:
        with runner._defer_signals():
            runner._signal_handler(15, None)
    assert interruption.value.signal_number == 15


def test_source_manifest_hash_changes_for_backend_frontend_and_e2e_files(tmp_path):
    paths = [
        "src/service.py",
        "frontend/src/app.ts",
        "tests/unit/test_service.py",
        "tests/integration/test_service.py",
        "tests/e2e/spec.js",
    ]
    for path in paths:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("initial\n", encoding="utf-8")

    original = _source_manifest_hash(tmp_path, paths)
    for path in paths:
        target = tmp_path / path
        target.write_text("changed\n", encoding="utf-8")
        assert _source_manifest_hash(tmp_path, paths) != original
        target.write_text("initial\n", encoding="utf-8")


def test_source_manifest_does_not_include_environment_secrets(tmp_path):
    source = tmp_path / "src" / "service.py"
    source.parent.mkdir(parents=True)
    source.write_text("safe\n", encoding="utf-8")
    secret = tmp_path / ".env"
    secret.write_text("NEO4J_PASSWORD=do-not-hash\n", encoding="utf-8")

    discovered = runner._discover_test_relevant_paths(tmp_path)
    safe_hash = _source_manifest_hash(tmp_path, ["src/service.py", ".env"])
    secret.write_text("NEO4J_PASSWORD=changed-secret\n", encoding="utf-8")

    assert "src/service.py" in discovered
    assert ".env" not in discovered
    assert _source_manifest_hash(tmp_path, ["src/service.py", ".env"]) == safe_hash


def test_source_manifest_excludes_credential_files_and_key_material(tmp_path):
    source = tmp_path / "src" / "service.py"
    source.parent.mkdir(parents=True)
    source.write_text("safe\n", encoding="utf-8")
    secret_paths = ("src/credentials.json", "src/client.pem", "configs/server.key")
    for name in secret_paths:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("secret material\n", encoding="utf-8")

    discovered = runner._discover_test_relevant_paths(tmp_path)
    assert "src/service.py" in discovered
    assert all(name not in discovered for name in secret_paths)


def test_source_manifest_discovers_backend_unit_and_integration_tests(tmp_path):
    for path in ("tests/unit/test_service.py", "tests/integration/test_service.py"):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("initial\n", encoding="utf-8")

    discovered = runner._discover_test_relevant_paths(tmp_path)
    assert "tests/unit/test_service.py" in discovered
    assert "tests/integration/test_service.py" in discovered


def test_source_manifest_includes_actual_frontend_runtime_config(tmp_path):
    config = tmp_path / "frontend" / "next.config.mjs"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("export default {};\n", encoding="utf-8")

    assert "frontend/next.config.mjs" in runner._discover_test_relevant_paths(tmp_path)


@pytest.mark.parametrize(
    "relative",
    (
        "src/service.py",
        "tests/unit/test_service.py",
        "tests/e2e/startup.spec.js",
        "frontend/tests/api-client.test.ts",
        "frontend/vitest.config.ts",
        "frontend/vitest.setup.ts",
        "frontend/postcss.config.mjs",
        "frontend/tailwind.config.ts",
    ),
)
def test_source_manifest_covers_frontend_test_and_tooling_inputs(tmp_path, relative):
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("initial\n", encoding="utf-8")

    discovered = runner._discover_test_relevant_paths(tmp_path)
    assert relative in discovered
    original = runner._source_manifest_hash(tmp_path, discovered)
    target.write_text("changed\n", encoding="utf-8")
    assert runner._source_manifest_hash(tmp_path, discovered) != original


def test_source_manifest_discovers_tracked_configuration(tmp_path):
    config = tmp_path / "configs" / "acceptance.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("tier: hermetic\n", encoding="utf-8")

    discovered = runner._discover_test_relevant_paths(tmp_path)
    assert "configs/acceptance.yaml" in discovered


def test_source_manifest_discovers_test_runner_scripts_and_container_config(tmp_path):
    for relative in ("scripts/helper.py", "Dockerfile", "docker-compose.yml"):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("safe\n", encoding="utf-8")
    discovered = runner._discover_test_relevant_paths(tmp_path)
    assert "scripts/helper.py" in discovered
    assert "Dockerfile" in discovered
    assert "docker-compose.yml" in discovered


def _git_commit(repo: Path, content: str) -> str:
    target = repo / "tracked.txt"
    target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "tracked.txt"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "fixture",
        ],
        check=True,
    )
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _git_archive_fixture(tmp_path: Path) -> tuple[Path, Path, str, str]:
    repo = tmp_path / "source-repository"
    repo.mkdir()
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
    first_commit = _git_commit(repo, "first\n")
    archive = tmp_path / "source.tar"
    subprocess.run(
        ["git", "-C", str(repo), "archive", "--format=tar", first_commit, "-o", str(archive)],
        check=True,
    )
    extracted = tmp_path / "extracted"
    extracted.mkdir()
    with tarfile.open(archive, "r") as handle:
        handle.extractall(extracted, filter="data")
    second_commit = _git_commit(repo, "second\n")
    return archive, extracted, first_commit, second_commit


def test_archive_provenance_requires_independent_commit_binding(tmp_path):
    archive, extracted, first_commit, _ = _git_archive_fixture(tmp_path)
    expected = runner._file_sha256(archive)
    provenance = verify_archive_provenance(
        archive,
        expected_sha256=expected,
        commit_sha=first_commit,
        repository=tmp_path / "source-repository",
        extracted_root=extracted,
    )
    assert provenance["source"] == "verified_archive_git_bound"
    assert provenance["archive_sha256"] == expected
    assert provenance["commit_sha"] == first_commit
    assert len(provenance["source_tree_sha256"]) == 64

    with pytest.raises(IsolationError, match="independent Git repository"):
        verify_archive_provenance(archive, expected_sha256=expected, commit_sha=first_commit)

    with pytest.raises(IsolationError, match="SHA-256 mismatch"):
        verify_archive_provenance(
            archive,
            expected_sha256="0" * 64,
            commit_sha=first_commit,
        )
    with pytest.raises(IsolationError, match="commit SHA"):
        verify_archive_provenance(
            archive,
            expected_sha256=expected,
            commit_sha="not-a-commit",
        )


def test_archive_provenance_rejects_valid_but_unrelated_commit(tmp_path):
    archive, extracted, _first_commit, second_commit = _git_archive_fixture(tmp_path)
    with pytest.raises(IsolationError, match="do not match"):
        verify_archive_provenance(
            archive,
            expected_sha256=runner._file_sha256(archive),
            commit_sha=second_commit,
            repository=tmp_path / "source-repository",
            extracted_root=extracted,
        )


def test_archive_metadata_requires_explicit_git_bound_provenance():
    with pytest.raises(IsolationError, match="git_bound"):
        runner._git_metadata(
            relevant_paths=[],
            archive_provenance={
                "source": "verified_archive",
                "archive_sha256": "a" * 64,
                "commit_sha": "b" * 40,
            },
        )
    metadata = runner._git_metadata(
        relevant_paths=[],
        archive_provenance={
            "source": "verified_archive_git_bound",
            "archive_sha256": "a" * 64,
            "commit_sha": "b" * 40,
            "source_tree_sha256": "c" * 64,
        },
    )
    assert metadata["working_tree_dirty"] is False
    assert metadata["provenance"] == {
        "source": "verified_archive_git_bound",
        "archive_sha256": "a" * 64,
        "commit_sha": "b" * 40,
        "source_tree_sha256": "c" * 64,
    }
