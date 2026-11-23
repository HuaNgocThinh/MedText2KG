#!/usr/bin/env python3
"""Own disposable services and run the complete R5-04 browser acceptance suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

ROOT_DIR = Path(__file__).resolve().parents[1]
OWNER_LABEL = "com.medtext2kg.r5-04.runner"
ROLE_LABEL = "com.medtext2kg.r5-04.role"
RUNNER_VERSION = "r5-04-isolated-v2"
_SHA256_RE = r"^[0-9a-f]{64}$"
_COMMIT_SHA_RE = r"^[0-9a-f]{40}$"


class IsolationError(RuntimeError):
    """Raised when the runner cannot prove local service isolation."""


class RunnerInterrupted(RuntimeError):
    """Raised by the controlled signal handler so cleanup still runs."""

    def __init__(self, signal_number: int) -> None:
        self.signal_number = signal_number
        super().__init__(f"runner interrupted by signal {signal_number}")


_signal_defer_depth = 0
_deferred_signal: int | None = None


@contextmanager
def _defer_signals():
    """Defer controlled interruption while a created resource is registered."""
    global _signal_defer_depth, _deferred_signal
    if _signal_defer_depth == 0:
        _deferred_signal = None
    _signal_defer_depth += 1
    try:
        yield
    finally:
        _signal_defer_depth -= 1
        if _signal_defer_depth == 0 and _deferred_signal is not None:
            signal_number = _deferred_signal
            _deferred_signal = None
            raise RunnerInterrupted(signal_number)


@dataclass(frozen=True)
class DockerDaemon:
    """Resolved Docker daemon endpoint after local-only validation."""

    context: str
    endpoint: str
    source: str


@dataclass(frozen=True)
class LoopbackEndpoint:
    """A parsed endpoint whose host is the exact IPv4 loopback address."""

    name: str
    scheme: str
    port: int
    path: str = ""

    @property
    def url(self) -> str:
        return f"{self.scheme}://127.0.0.1:{self.port}{self.path}"


def parse_loopback_endpoint(
    value: str,
    *,
    name: str,
    schemes: tuple[str, ...],
    allow_path: bool = False,
) -> LoopbackEndpoint:
    """Parse and strictly validate an endpoint used by the isolated runner."""
    try:
        parsed = urlsplit(value)
    except ValueError as exc:
        raise IsolationError(f"{name} is malformed") from exc
    if parsed.scheme not in schemes:
        raise IsolationError(f"{name} must use one of {schemes!r}")
    if parsed.hostname != "127.0.0.1":
        raise IsolationError(f"{name} must use exact loopback host 127.0.0.1")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise IsolationError(f"{name} must not contain credentials, query, or fragment")
    if parsed.path and not allow_path:
        raise IsolationError(f"{name} must not contain a path")
    try:
        port = parsed.port
    except ValueError as exc:
        raise IsolationError(f"{name} has an invalid port") from exc
    if port is None or not 1 <= port <= 65535:
        raise IsolationError(f"{name} must contain a valid TCP port")
    return LoopbackEndpoint(name=name, scheme=parsed.scheme, port=port, path=parsed.path)


def assert_port_available(port: int, *, host: str = "127.0.0.1") -> None:
    """Fail if another local process currently owns a service port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError as exc:
            raise IsolationError(f"port {port} is already occupied") from exc


def choose_available_port(requested: str | None, *, reserved: set[int]) -> int:
    """Choose a free loopback port, honoring an explicit test override."""
    if requested is not None:
        try:
            port = int(requested)
        except ValueError as exc:
            raise IsolationError(f"invalid configured port: {requested!r}") from exc
        if not 1024 <= port <= 65535:
            raise IsolationError("configured ports must be between 1024 and 65535")
        if port in reserved:
            raise IsolationError(f"duplicate configured port: {port}")
        assert_port_available(port)
        reserved.add(port)
        return port

    for _ in range(20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", 0))
            except OSError as exc:
                raise IsolationError("could not allocate a loopback port") from exc
            port = int(sock.getsockname()[1])
        if port not in reserved:
            reserved.add(port)
            return port
    raise IsolationError("could not allocate a free loopback port")


def validate_external_endpoint_overrides(environment: dict[str, str]) -> None:
    """Reject endpoint overrides because the runner must own every dependency."""
    forbidden = (
        "R5_E2E_NEO4J_URI",
        "R5_E2E_REDIS_URL",
        "R5_E2E_API_URL",
        "R5_E2E_FRONTEND_URL",
    )
    configured = [name for name in forbidden if environment.get(name)]
    if configured:
        raise IsolationError(
            "isolated runner does not accept externally-owned endpoints: " + ", ".join(configured)
        )


def validate_frontend_dependencies(root: Path = ROOT_DIR) -> None:
    """Require a real lockfile-backed dependency tree, never a developer symlink."""
    lockfile = root / "frontend" / "package-lock.json"
    node_modules = root / "frontend" / "node_modules"
    if not lockfile.is_file():
        raise IsolationError("frontend/package-lock.json is required for isolated E2E")
    if node_modules.is_symlink():
        raise IsolationError(
            "frontend/node_modules must belong to this source environment; "
            "run npm ci instead of using a symlink"
        )
    if not node_modules.is_dir():
        raise IsolationError(
            "frontend/node_modules is missing; run npm ci in the clean source environment"
        )


def _run(
    args: list[str],
    *,
    env: dict[str, str] | None = None,
    check: bool = True,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=ROOT_DIR,
        env=env,
        check=check,
        text=True,
        capture_output=capture_output,
    )


def _validate_docker_endpoint(endpoint: str, *, context: str, source: str) -> DockerDaemon:
    """Allow only local Unix-socket Docker endpoints."""
    try:
        parsed = urlsplit(endpoint)
    except ValueError as exc:
        raise IsolationError("Docker endpoint is malformed") from exc
    if parsed.scheme != "unix" or parsed.netloc or not parsed.path:
        raise IsolationError(
            f"Docker context {context!r} resolves to a non-local endpoint; "
            "only Unix-socket Docker endpoints are allowed"
        )
    return DockerDaemon(context=context, endpoint=endpoint, source=source)


def _context_endpoint(environment: dict[str, str], context: str) -> DockerDaemon:
    result = _run(
        ["docker", "context", "inspect", context],
        env=environment,
        capture_output=True,
    )
    try:
        rows = json.loads(result.stdout)
        endpoint = rows[0]["Endpoints"]["docker"]["Host"]
    except (IndexError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise IsolationError(f"could not resolve Docker context {context!r}") from exc
    return _validate_docker_endpoint(str(endpoint), context=context, source="docker_context")


def resolve_docker_daemon(environment: dict[str, str]) -> DockerDaemon:
    """Resolve Docker's effective context/host and reject remote daemons."""
    context_override = environment.get("DOCKER_CONTEXT")
    host_override = environment.get("DOCKER_HOST")

    if context_override:
        context_info = _context_endpoint(environment, context_override)
        if host_override:
            # Docker contexts take precedence over DOCKER_HOST. Validate both
            # values so a hidden remote override can never be accepted.
            host_info = _validate_docker_endpoint(
                host_override,
                context=context_override,
                source="DOCKER_HOST",
            )
            if host_info.endpoint != context_info.endpoint:
                raise IsolationError(
                    "DOCKER_HOST and DOCKER_CONTEXT resolve to different Docker endpoints"
                )
        return context_info

    if host_override:
        return _validate_docker_endpoint(
            host_override,
            context="<DOCKER_HOST>",
            source="DOCKER_HOST",
        )

    result = _run(["docker", "context", "show"], env=environment, capture_output=True)
    context = result.stdout.strip()
    if not context:
        raise IsolationError("Docker did not report an active context")
    return _context_endpoint(environment, context)


def _assert_docker_available(environment: dict[str, str] | None = None) -> DockerDaemon:
    environment = environment or dict(os.environ)
    if shutil.which("docker") is None:
        raise IsolationError("docker executable is required for isolated E2E")
    daemon = resolve_docker_daemon(environment)
    try:
        _run(["docker", "info"], env=environment, capture_output=True)
    except subprocess.CalledProcessError as exc:
        raise IsolationError("Docker daemon is unavailable") from exc
    return daemon


def _docker_json(args: list[str]) -> dict[str, object]:
    result = _run(["docker", "inspect", *args], capture_output=True)
    try:
        rows = json.loads(result.stdout)
        return rows[0]
    except (IndexError, json.JSONDecodeError) as exc:
        raise IsolationError("docker inspect returned invalid metadata") from exc


def _docker_image_id(image: str) -> str:
    """Resolve the immutable local image ID for an image reference."""
    result = _run(
        ["docker", "image", "inspect", image, "--format", "{{.Id}}"],
        check=False,
        capture_output=True,
    )
    image_id = (result.stdout or "").strip()
    if result.returncode != 0 or not image_id:
        detail = (result.stderr or "").strip()
        raise IsolationError(f"could not resolve Docker image {image!r}: {detail}")
    return image_id


def _assert_name_free(name: str) -> None:
    result = _run(["docker", "container", "inspect", name], check=False, capture_output=True)
    if result.returncode == 0:
        raise IsolationError(f"refusing to reuse pre-existing container {name}")


def _assert_owned_container(
    container_id: str,
    *,
    owner: str,
    role: str,
    expected_name: str | None = None,
    expected_image: str | None = None,
    expected_image_id: str | None = None,
    expected_host_port: int | None = None,
    expected_container_port: int | None = None,
    require_running: bool = True,
) -> dict[str, object]:
    metadata = _docker_json([container_id])
    config = metadata.get("Config") or {}
    labels = config.get("Labels") or {}
    if labels.get(OWNER_LABEL) != owner or labels.get(ROLE_LABEL) != role:
        raise IsolationError(f"container {container_id} is not owned by this runner")
    if expected_name is not None and str(metadata.get("Name", "")).lstrip("/") != expected_name:
        raise IsolationError(f"container {container_id} has an unexpected identity")
    if expected_image is not None:
        actual_image = str(config.get("Image", ""))
        if actual_image != expected_image:
            raise IsolationError(
                f"owned {role} container uses unexpected image reference {actual_image!r}"
            )
    if expected_image_id is not None and str(metadata.get("Image", "")) != expected_image_id:
        raise IsolationError(f"owned {role} container uses an unexpected resolved image")
    state = metadata.get("State") or {}
    if require_running and not state.get("Running"):
        raise IsolationError(f"owned {role} container is not running")
    host_config = metadata.get("HostConfig") or {}
    tmpfs = host_config.get("Tmpfs") or {}
    if "/data" not in tmpfs:
        raise IsolationError(f"owned {role} container lacks temporary /data storage")
    if host_config.get("Binds"):
        raise IsolationError(f"owned {role} container has non-temporary storage bindings")
    if (expected_host_port is None) != (expected_container_port is None):
        raise IsolationError("expected Docker port binding must specify both ports")
    if expected_host_port is not None and expected_container_port is not None:
        port_key = f"{expected_container_port}/tcp"
        bindings = host_config.get("PortBindings") or {}
        entries = bindings.get(port_key) or []
        if len(entries) != 1:
            raise IsolationError(f"owned {role} container has an unexpected port binding")
        binding = entries[0] or {}
        if binding.get("HostIp") != "127.0.0.1" or str(binding.get("HostPort")) != str(
            expected_host_port
        ):
            raise IsolationError(f"owned {role} container has an unexpected port binding")
    return metadata


def _start_container(
    *,
    name: str,
    role: str,
    owner: str,
    image: str,
    host_port: int,
    container_port: int,
    extra_args: list[str],
    command_args: list[str] | None = None,
) -> str:
    _assert_name_free(name)
    command = [
        "docker",
        "run",
        "--detach",
        "--name",
        name,
        "--label",
        f"{OWNER_LABEL}={owner}",
        "--label",
        f"{ROLE_LABEL}={role}",
        "--label",
        f"com.medtext2kg.r5-04.version={RUNNER_VERSION}",
        "--publish",
        f"127.0.0.1:{host_port}:{container_port}",
        "--tmpfs",
        "/data:rw,size=1g",
        *extra_args,
        image,
        *(command_args or []),
    ]
    try:
        result = _run(command, capture_output=True)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip()
        raise IsolationError(f"docker could not start {role}: {detail}") from exc
    container_id = result.stdout.strip()
    if not container_id:
        raise IsolationError(f"docker did not return an ID for {role}")
    return container_id


def _cleanup_owned(
    containers: dict[str, tuple[str, str, int, int, str, str | None]], owner: str
) -> None:
    for container_id, (
        name,
        role,
        host_port,
        container_port,
        image,
        image_id,
    ) in containers.items():
        if image_id is None:
            print(
                f"refusing cleanup of unverified container {name} ({container_id}): "
                "immutable image ID is unavailable",
                file=sys.stderr,
            )
            continue
        try:
            _assert_owned_container(
                container_id,
                owner=owner,
                role=role,
                expected_name=name,
                expected_image=image,
                expected_image_id=image_id,
                expected_host_port=host_port,
                expected_container_port=container_port,
                require_running=False,
            )
        except (IsolationError, subprocess.CalledProcessError):
            print(
                f"refusing cleanup of unverified container {name} ({container_id})", file=sys.stderr
            )
            continue
        _run(["docker", "rm", "--force", container_id], check=False, capture_output=True)


def _wait_for_redis(
    container_id: str,
    *,
    owner: str,
    role: str,
    expected_name: str,
    host_port: int,
    container_port: int,
) -> None:
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        metadata = _assert_owned_container(
            container_id,
            owner=owner,
            role=role,
            expected_name=expected_name,
            expected_host_port=host_port,
            expected_container_port=container_port,
            require_running=False,
        )
        if not (metadata.get("State") or {}).get("Running"):
            if (metadata.get("State") or {}).get("Status") == "exited":
                raise IsolationError("disposable Redis exited during startup")
            time.sleep(1)
            continue
        result = _run(
            ["docker", "exec", container_id, "redis-cli", "ping"],
            check=False,
            capture_output=True,
        )
        if result.returncode == 0 and "PONG" in result.stdout:
            return
        time.sleep(1)
    raise IsolationError("disposable Redis did not become ready")


def _wait_for_neo4j(
    env: dict[str, str],
    *,
    owner: str,
    role: str,
    container_id: str,
    expected_name: str,
    host_port: int,
    container_port: int,
) -> None:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        metadata = _assert_owned_container(
            container_id,
            owner=owner,
            role=role,
            expected_name=expected_name,
            expected_host_port=host_port,
            expected_container_port=container_port,
            require_running=False,
        )
        if not (metadata.get("State") or {}).get("Running"):
            if (metadata.get("State") or {}).get("Status") == "exited":
                raise IsolationError("disposable Neo4j exited during startup")
            time.sleep(1)
            continue
        result = _run(
            ["uv", "run", "--frozen", "python", "scripts/bootstrap_neo4j_schema.py", "--json"],
            env=env,
            check=False,
            capture_output=True,
        )
        if result.returncode == 0:
            return
        time.sleep(2)
    raise IsolationError("disposable Neo4j did not become ready")


def _signal_handler(signal_number: int, _frame: object) -> None:
    global _deferred_signal
    if _signal_defer_depth:
        _deferred_signal = signal_number
        return
    raise RunnerInterrupted(signal_number)


def _install_signal_handlers() -> dict[int, signal.Handlers]:
    previous: dict[int, signal.Handlers] = {}
    for signal_number in (signal.SIGINT, signal.SIGTERM):
        previous[signal_number] = signal.getsignal(signal_number)
        signal.signal(signal_number, _signal_handler)
    return previous


def _restore_signal_handlers(previous: dict[int, signal.Handlers]) -> None:
    for signal_number, handler in previous.items():
        signal.signal(signal_number, handler)


def _source_manifest_hash(root: Path, relevant_paths: list[str]) -> str:
    manifest_hash = hashlib.sha256()
    for relative_path in sorted(set(relevant_paths)):
        relative = Path(relative_path)
        if _manifest_path_excluded(relative):
            continue
        path = root / relative
        if path.is_file():
            manifest_hash.update(relative.as_posix().encode())
            manifest_hash.update(b"\0")
            manifest_hash.update(path.read_bytes())
            manifest_hash.update(b"\n")
    return manifest_hash.hexdigest()


def _git_command(repository: Path, arguments: list[str]) -> subprocess.CompletedProcess[bytes]:
    """Run a read-only Git command against an independently supplied repository."""
    result = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise IsolationError(f"Git provenance check failed: {detail or 'unknown error'}")
    return result


def _archive_file_hashes(archive: Path) -> dict[str, str]:
    """Read regular archive members without extracting or following links."""
    files: dict[str, str] = {}
    try:
        with tarfile.open(archive, mode="r:*") as handle:
            for member in handle.getmembers():
                if member.issym() or member.islnk():
                    raise IsolationError(f"source archive contains a link member: {member.name!r}")
                if member.isdir():
                    continue
                if not member.isfile():
                    raise IsolationError(
                        f"source archive contains unsupported member: {member.name!r}"
                    )
                path = PurePosixPath(member.name)
                if path.is_absolute() or ".." in path.parts:
                    raise IsolationError(f"source archive contains an unsafe path: {member.name!r}")
                name = "/".join(part for part in path.parts if part not in ("", "."))
                if not name or name in files:
                    raise IsolationError(f"source archive contains duplicate path: {name!r}")
                extracted = handle.extractfile(member)
                if extracted is None:
                    raise IsolationError(f"source archive member is unreadable: {name!r}")
                digest = hashlib.sha256()
                for chunk in iter(lambda: extracted.read(1024 * 1024), b""):
                    digest.update(chunk)
                files[name] = digest.hexdigest()
    except (OSError, tarfile.TarError) as exc:
        raise IsolationError(f"source archive is not a readable tar archive: {exc}") from exc
    return files


def _git_file_hashes(repository: Path, commit_sha: str) -> dict[str, str]:
    """Resolve every regular tracked file in a commit to a content digest."""
    if not repository.is_dir():
        raise IsolationError(f"source Git repository does not exist: {repository}")
    _git_command(repository, ["cat-file", "-e", f"{commit_sha}^{{commit}}"])
    listing = _git_command(repository, ["ls-tree", "-r", "-z", "--full-tree", commit_sha]).stdout
    files: dict[str, str] = {}
    for record in listing.split(b"\0"):
        if not record:
            continue
        try:
            metadata, raw_path = record.split(b"\t", 1)
            mode, object_type, _object_id = metadata.split(b" ", 2)
            path = raw_path.decode("utf-8")
        except (ValueError, UnicodeDecodeError) as exc:
            raise IsolationError("Git provenance tree is malformed") from exc
        if object_type != b"blob":
            continue
        if mode == b"120000":
            raise IsolationError(f"source commit contains unsupported symlink: {path!r}")
        content = _git_command(repository, ["show", f"{commit_sha}:{path}"]).stdout
        files[path] = hashlib.sha256(content).hexdigest()
    return files


def _align_archive_paths(
    archive_files: dict[str, str], git_files: dict[str, str]
) -> dict[str, str]:
    """Map archive paths to commit paths, allowing one Git-archive prefix."""
    if set(archive_files) == set(git_files):
        return {name: name for name in archive_files}
    prefixes = sorted({name.split("/", 1)[0] for name in archive_files})
    for prefix in prefixes:
        mapping: dict[str, str] = {}
        for name in archive_files:
            if not name.startswith(prefix + "/"):
                break
            mapping[name] = name[len(prefix) + 1 :]
        else:
            if set(mapping.values()) == set(git_files) and len(mapping) == len(git_files):
                return mapping
    raise IsolationError("source archive file tree does not match the claimed Git commit")


def _verify_extracted_tree(
    root: Path, archive_files: dict[str, str], archive_to_git: dict[str, str]
) -> None:
    """Check extracted source files against archive content without hashing dependencies."""
    if not root.is_dir():
        raise IsolationError(f"extracted source root does not exist: {root}")
    root = root.resolve()
    expected_paths = set(archive_to_git.values())
    for archive_name, expected_hash in archive_files.items():
        path = root / archive_to_git[archive_name]
        try:
            path.resolve().relative_to(root)
        except ValueError as exc:
            raise IsolationError(f"extracted source escapes archive root: {path}") from exc
        if path.is_symlink() or not path.is_file():
            raise IsolationError(f"extracted source does not match archive: {path}")
        if _file_sha256(path) != expected_hash:
            raise IsolationError(f"extracted source does not match archive: {path}")
    actual_paths = set()
    for path in root.rglob("*"):
        if not path.is_file() or _manifest_path_excluded(path.relative_to(root)):
            continue
        actual_paths.add(path.relative_to(root).as_posix())
    unexpected = sorted(actual_paths - expected_paths)
    if unexpected:
        raise IsolationError(
            "extracted source contains files outside the verified archive: "
            + ", ".join(unexpected[:5])
        )


def _tree_digest(files: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(files[name].encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def verify_archive_provenance(
    archive_path: str | Path,
    *,
    expected_sha256: str,
    commit_sha: str,
    repository: str | Path | None = None,
    extracted_root: str | Path | None = None,
) -> dict[str, str]:
    """Verify archive bytes, Git commit correspondence, and optional extraction.

    A claimed commit SHA is never sufficient by itself.  The independent Git
    repository is required so the tree can be compared to the archive before
    the archive is allowed to label an acceptance run.
    """
    import re

    archive = Path(archive_path).expanduser().resolve()
    if not re.fullmatch(_SHA256_RE, expected_sha256):
        raise IsolationError("source archive SHA-256 must be 64 lowercase hexadecimal characters")
    if not re.fullmatch(_COMMIT_SHA_RE, commit_sha):
        raise IsolationError("source archive commit SHA must be a 40-character hexadecimal SHA")
    if not archive.is_file():
        raise IsolationError(f"source archive does not exist: {archive}")
    actual_sha256 = _file_sha256(archive)
    if actual_sha256 != expected_sha256:
        raise IsolationError(
            f"source archive SHA-256 mismatch: expected {expected_sha256}, received {actual_sha256}"
        )
    if repository is None:
        raise IsolationError(
            "an independent Git repository is required to bind the source archive to commit"
        )
    repository_path = Path(repository).expanduser().resolve()
    archive_files = _archive_file_hashes(archive)
    git_files = _git_file_hashes(repository_path, commit_sha)
    archive_to_git = _align_archive_paths(archive_files, git_files)
    if any(archive_files[name] != git_files[path] for name, path in archive_to_git.items()):
        raise IsolationError("source archive contents do not match the claimed Git commit")
    if extracted_root is not None:
        _verify_extracted_tree(
            Path(extracted_root).expanduser().resolve(), archive_files, archive_to_git
        )
    return {
        "source": "verified_archive_git_bound",
        "archive_sha256": actual_sha256,
        "commit_sha": commit_sha,
        "source_tree_sha256": _tree_digest(archive_files),
        "git_tree_sha256": _tree_digest(git_files),
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_MANIFEST_EXCLUDED_PARTS = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".next",
        "node_modules",
        "test-results",
        "artifacts",
        "data",
        "checkpoints",
        "models",
    }
)
_MANIFEST_EXCLUDED_NAMES = frozenset(
    {
        ".env",
        ".env.local",
        ".env.test",
        ".env.production",
        "credentials.json",
        "credentials.yaml",
        "secrets.yaml",
    }
)
_MANIFEST_EXCLUDED_SUFFIXES = frozenset(
    {
        ".db",
        ".sqlite",
        ".sqlite3",
        ".ckpt",
        ".onnx",
        ".pt",
        ".pth",
        ".safetensors",
        ".pem",
        ".key",
        ".crt",
        ".p12",
        ".jks",
    }
)


def _manifest_path_excluded(relative_path: Path) -> bool:
    return (
        any(part in _MANIFEST_EXCLUDED_PARTS for part in relative_path.parts)
        or relative_path.name in _MANIFEST_EXCLUDED_NAMES
        or relative_path.name.startswith(".env.")
        or relative_path.suffix.lower() in _MANIFEST_EXCLUDED_SUFFIXES
    )


def _discover_test_relevant_paths(root: Path = ROOT_DIR) -> list[str]:
    """Discover source/config files that can affect the isolated acceptance run."""
    roots = (
        root / "src",
        root / "configs",
        root / "scripts",
        root / "frontend" / "src",
        root / "frontend" / "public",
        root / "tests",
        root / "frontend" / "tests",
    )
    explicit = {
        "README.md",
        "Dockerfile",
        "docker-compose.yml",
        "pyproject.toml",
        "uv.lock",
        "scripts/bootstrap_neo4j_schema.py",
        "scripts/pytest_tier_inventory.py",
        "scripts/r5_04_e2e_runner.py",
        "scripts/run_r5_04_e2e_isolated.sh",
        "src/medtext2kg/graph/client.py",
        "src/medtext2kg/storage/schema_bootstrap.py",
        "tests/test_schema_bootstrap.py",
        "tests/test_neo4j_client.py",
        "tests/test_r5_04_e2e_isolation.py",
        "tests/fixtures/r5_batch_upload.jsonl",
        "tests/e2e/playwright.config.js",
        "frontend/package.json",
        "frontend/package-lock.json",
        "frontend/next.config.mjs",
        "frontend/tsconfig.json",
        "frontend/vitest.config.ts",
        "frontend/vitest.setup.ts",
        "frontend/postcss.config.mjs",
        "frontend/tailwind.config.ts",
    }
    paths = {path for path in explicit if (root / path).is_file()}
    for source_root in roots:
        if not source_root.exists():
            continue
        for path in source_root.rglob("*"):
            relative = path.relative_to(root)
            if not path.is_file():
                continue
            if _manifest_path_excluded(relative):
                continue
            paths.add(relative.as_posix())
    return sorted(paths)


def _dependency_versions(environment: dict[str, str]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for executable, key in (("python", "python"), ("node", "node"), ("npm", "npm"), ("uv", "uv")):
        if shutil.which(executable) is None:
            continue
        result = _run([executable, "--version"], env=environment, check=False, capture_output=True)
        version = (result.stdout or result.stderr).strip()
        if result.returncode == 0 and version:
            versions[key] = version
    return versions


def _git_metadata(
    relevant_paths: list[str] | None = None,
    *,
    environment: dict[str, str] | None = None,
    archive_provenance: dict[str, str] | None = None,
) -> dict[str, object]:
    environment = environment or dict(os.environ)
    if archive_provenance is None:
        try:
            sha = _run(["git", "rev-parse", "HEAD"], capture_output=True).stdout.strip()
            status = _run(
                ["git", "status", "--porcelain", "--untracked-files=all"],
                capture_output=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise IsolationError(
                "Git metadata unavailable; provide verified archive provenance explicitly"
            ) from exc
        dirty = bool(status.stdout.strip())
        status_bytes = status.stdout.encode()
        provenance = {"source": "git", "commit_sha": sha}
    else:
        if archive_provenance.get("source") != "verified_archive_git_bound":
            raise IsolationError(
                "archive provenance must be verified_archive_git_bound before it labels a run"
            )
        sha = archive_provenance["commit_sha"]
        dirty = False
        status_bytes = b""
        provenance = dict(archive_provenance)
    relevant_paths = relevant_paths or _discover_test_relevant_paths()
    manifest_hash = hashlib.sha256(status_bytes)
    manifest_hash.update(_source_manifest_hash(ROOT_DIR, relevant_paths).encode())
    return {
        "commit_sha": sha,
        "working_tree_dirty": dirty,
        "source_manifest_sha256": manifest_hash.hexdigest(),
        "provenance": provenance,
        "relevant_paths": relevant_paths,
        "dependency_versions": _dependency_versions(environment),
    }


def _write_manifest(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _validated_external_cache_dir(value: Path | None) -> Path:
    """Require integration-test caches to live outside the verified source tree."""
    if value is None:
        raise IsolationError(
            "--run-backend-integration requires --pytest-cache-dir outside the source tree"
        )
    cache_dir = value.expanduser().resolve()
    try:
        cache_dir.relative_to(ROOT_DIR.resolve())
    except ValueError:
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir
    raise IsolationError("backend integration pytest cache must be outside the source tree")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neo4j-image", default="neo4j:5.26-community")
    parser.add_argument("--redis-image", default="redis:7-alpine")
    parser.add_argument("--source-archive", type=Path)
    parser.add_argument("--source-archive-sha256")
    parser.add_argument("--source-commit-sha")
    parser.add_argument(
        "--source-repository",
        type=Path,
        help="Independent Git repository used to bind a source archive to its commit.",
    )
    parser.add_argument(
        "--run-backend-integration",
        action="store_true",
        help="Run pytest integration tests against this runner's disposable services.",
    )
    parser.add_argument(
        "--pytest-cache-dir",
        type=Path,
        help="External pytest cache directory for backend integration tests.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    environment = dict(os.environ)
    signal_handlers: dict[int, signal.Handlers] = {}
    try:
        validate_external_endpoint_overrides(environment)
        validate_frontend_dependencies()
        provenance_args = (
            args.source_archive,
            args.source_archive_sha256,
            args.source_commit_sha,
            args.source_repository,
        )
        if any(value is not None for value in provenance_args):
            if not all(value is not None for value in provenance_args):
                raise IsolationError(
                    "--source-archive, --source-archive-sha256, --source-commit-sha, and "
                    "--source-repository must be provided together"
                )
            archive_provenance = verify_archive_provenance(
                args.source_archive,
                expected_sha256=args.source_archive_sha256,
                commit_sha=args.source_commit_sha,
                repository=args.source_repository,
                extracted_root=ROOT_DIR,
            )
        else:
            archive_provenance = None
        docker_daemon = _assert_docker_available(environment)
        signal_handlers = _install_signal_handlers()
        run_id = uuid.uuid4().hex[:12]
        owner = run_id
        reserved: set[int] = set()
        ports = {
            "neo4j": choose_available_port(environment.get("R5_E2E_NEO4J_PORT"), reserved=reserved),
            "redis": choose_available_port(environment.get("R5_E2E_REDIS_PORT"), reserved=reserved),
            "api": choose_available_port(environment.get("R5_E2E_API_PORT"), reserved=reserved),
            "frontend": choose_available_port(
                environment.get("R5_E2E_FRONTEND_PORT"), reserved=reserved
            ),
        }
        endpoints = {
            "neo4j": parse_loopback_endpoint(
                f"bolt://127.0.0.1:{ports['neo4j']}", name="NEO4J_URI", schemes=("bolt",)
            ),
            "redis": parse_loopback_endpoint(
                f"redis://127.0.0.1:{ports['redis']}/0",
                name="REDIS_URL",
                schemes=("redis",),
                allow_path=True,
            ),
            "api": parse_loopback_endpoint(
                f"http://127.0.0.1:{ports['api']}",
                name="PLAYWRIGHT_API_URL",
                schemes=("http",),
            ),
            "frontend": parse_loopback_endpoint(
                f"http://127.0.0.1:{ports['frontend']}",
                name="PLAYWRIGHT_BASE_URL",
                schemes=("http",),
            ),
        }
        password = secrets.token_urlsafe(24)
        name_prefix = f"medtext2kg-r5-04-{run_id}"
        containers: dict[str, tuple[str, str, int, int, str, str | None]] = {}
        neo4j_name = f"{name_prefix}-neo4j"
        redis_name = f"{name_prefix}-redis"
        neo4j_env_file: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", prefix="medtext2kg-neo4j-", delete=False
            ) as handle:
                neo4j_env_file = Path(handle.name)
                neo4j_env_file.chmod(0o600)
                handle.write(f"NEO4J_AUTH=neo4j/{password}\n")
            neo4j_image_id = _docker_image_id(args.neo4j_image)
            with _defer_signals():
                neo4j_id = _start_container(
                    name=neo4j_name,
                    role="neo4j",
                    owner=owner,
                    image=args.neo4j_image,
                    host_port=ports["neo4j"],
                    container_port=7687,
                    extra_args=["--env-file", str(neo4j_env_file), "--tmpfs", "/logs:rw,size=256m"],
                )
                containers[neo4j_id] = (
                    neo4j_name,
                    "neo4j",
                    ports["neo4j"],
                    7687,
                    args.neo4j_image,
                    neo4j_image_id,
                )
            _assert_owned_container(
                neo4j_id,
                owner=owner,
                role="neo4j",
                expected_name=neo4j_name,
                expected_image=args.neo4j_image,
                expected_image_id=neo4j_image_id,
                expected_host_port=ports["neo4j"],
                expected_container_port=7687,
                require_running=False,
            )
            redis_image_id = _docker_image_id(args.redis_image)
            with _defer_signals():
                redis_id = _start_container(
                    name=redis_name,
                    role="redis",
                    owner=owner,
                    image=args.redis_image,
                    host_port=ports["redis"],
                    container_port=6379,
                    extra_args=[],
                    command_args=["redis-server", "--save", "", "--appendonly", "no"],
                )
                containers[redis_id] = (
                    redis_name,
                    "redis",
                    ports["redis"],
                    6379,
                    args.redis_image,
                    redis_image_id,
                )
            _assert_owned_container(
                redis_id,
                owner=owner,
                role="redis",
                expected_name=redis_name,
                expected_image=args.redis_image,
                expected_image_id=redis_image_id,
                expected_host_port=ports["redis"],
                expected_container_port=6379,
                require_running=False,
            )
            runtime_env = {
                **environment,
                "NEO4J_URI": endpoints["neo4j"].url,
                "NEO4J_USERNAME": "neo4j",
                "NEO4J_PASSWORD": password,
                "REDIS_URL": endpoints["redis"].url,
                "DEMO_MODE": "true",
                "PYTHONPATH": str(ROOT_DIR / "src"),
                "UV_CACHE_DIR": environment.get("UV_CACHE_DIR", "/tmp/medtext2kg-uv-cache"),
            }
            _wait_for_redis(
                redis_id,
                owner=owner,
                role="redis",
                expected_name=redis_name,
                host_port=ports["redis"],
                container_port=6379,
            )
            _wait_for_neo4j(
                runtime_env,
                owner=owner,
                role="neo4j",
                container_id=neo4j_id,
                expected_name=neo4j_name,
                host_port=ports["neo4j"],
                container_port=7687,
            )
            _assert_owned_container(
                neo4j_id,
                owner=owner,
                role="neo4j",
                expected_name=neo4j_name,
                expected_image=args.neo4j_image,
                expected_image_id=neo4j_image_id,
                expected_host_port=ports["neo4j"],
                expected_container_port=7687,
            )
            _assert_owned_container(
                redis_id,
                owner=owner,
                role="redis",
                expected_name=redis_name,
                expected_image=args.redis_image,
                expected_image_id=redis_image_id,
                expected_host_port=ports["redis"],
                expected_container_port=6379,
            )
            _run(
                [
                    "uv",
                    "run",
                    "--frozen",
                    "python",
                    "scripts/bootstrap_neo4j_schema.py",
                    "--apply",
                    "--json",
                ],
                env=runtime_env,
            )
            _run(
                [
                    "uv",
                    "run",
                    "--frozen",
                    "python",
                    "scripts/bootstrap_neo4j_schema.py",
                    "--apply",
                    "--json",
                ],
                env=runtime_env,
            )
            if args.run_backend_integration:
                integration_cache = _validated_external_cache_dir(args.pytest_cache_dir)
                _run(
                    [
                        "uv",
                        "run",
                        "--frozen",
                        "pytest",
                        "tests",
                        "-m",
                        "integration",
                        "-o",
                        f"cache_dir={integration_cache}",
                    ],
                    env=runtime_env,
                )
            _run(
                ["npm", "--prefix", "frontend", "run", "build"],
                env={**runtime_env, "BACKEND_API_URL": endpoints["api"].url},
            )
            metadata = _git_metadata(
                environment=runtime_env,
                archive_provenance=archive_provenance,
            )
            metadata.update(
                {
                    "runner_version": RUNNER_VERSION,
                    "run_id": run_id,
                    "containers": {
                        "neo4j": {"id": neo4j_id, "name": neo4j_name, "owned": True},
                        "redis": {"id": redis_id, "name": redis_name, "owned": True},
                    },
                    "endpoints": {key: endpoint.url for key, endpoint in endpoints.items()},
                    "dependencies": {
                        "neo4j": {"reference": args.neo4j_image, "image_id": neo4j_image_id},
                        "redis": {"reference": args.redis_image, "image_id": redis_image_id},
                    },
                    "docker": {
                        "context": docker_daemon.context,
                        "endpoint": docker_daemon.endpoint,
                        "endpoint_source": docker_daemon.source,
                    },
                    "teacher": "MOCK (DEMO_MODE=true)",
                    "student": "MOCK (DEMO_MODE=true)",
                }
            )
            report_dir = ROOT_DIR / "artifacts" / "r5-04-e2e" / str(metadata["commit_sha"])
            _write_manifest(report_dir / "runner-manifest.json", metadata)
            playwright_env = {
                **runtime_env,
                "PLAYWRIGHT_API_URL": endpoints["api"].url,
                "PLAYWRIGHT_BASE_URL": endpoints["frontend"].url,
                "PLAYWRIGHT_REUSE_EXISTING_SERVER": "false",
                "PLAYWRIGHT_MANAGED_SERVERS": "true",
                "PLAYWRIGHT_COMMIT_SHA": str(metadata["commit_sha"]),
            }
            _run(
                [
                    "npx",
                    "--prefix",
                    "frontend",
                    "playwright",
                    "test",
                    "-c",
                    str(ROOT_DIR / "tests/e2e/playwright.config.js"),
                ],
                env=playwright_env,
            )
            return 0
        finally:
            if neo4j_env_file is not None:
                neo4j_env_file.unlink(missing_ok=True)
            _cleanup_owned(containers, owner)
    except RunnerInterrupted as exc:
        print(f"isolated E2E interrupted safely: {exc}", file=sys.stderr)
        return 128 + exc.signal_number
    except (IsolationError, subprocess.CalledProcessError) as exc:
        print(f"isolated E2E failed safely: {exc}", file=sys.stderr)
        return 2
    finally:
        if signal_handlers:
            _restore_signal_handlers(signal_handlers)


if __name__ == "__main__":
    raise SystemExit(main())
