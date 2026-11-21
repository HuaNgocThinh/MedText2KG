#!/usr/bin/env python3
"""Own disposable services and run the complete R5-04 browser acceptance suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

ROOT_DIR = Path(__file__).resolve().parents[1]
OWNER_LABEL = "com.medtext2kg.r5-04.runner"
ROLE_LABEL = "com.medtext2kg.r5-04.role"
RUNNER_VERSION = "r5-04-isolated-v2"


class IsolationError(RuntimeError):
    """Raised when the runner cannot prove local service isolation."""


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


def _docker_json(args: list[str]) -> dict[str, object]:
    result = _run(["docker", "inspect", *args], capture_output=True)
    try:
        rows = json.loads(result.stdout)
        return rows[0]
    except (IndexError, json.JSONDecodeError) as exc:
        raise IsolationError("docker inspect returned invalid metadata") from exc


def _assert_docker_available() -> None:
    if shutil.which("docker") is None:
        raise IsolationError("docker executable is required for isolated E2E")
    try:
        _run(["docker", "info"], capture_output=True)
    except subprocess.CalledProcessError as exc:
        raise IsolationError("docker daemon is unavailable") from exc


def _assert_name_free(name: str) -> None:
    result = _run(["docker", "container", "inspect", name], check=False, capture_output=True)
    if result.returncode == 0:
        raise IsolationError(f"refusing to reuse pre-existing container {name}")


def _assert_owned_container(
    container_id: str,
    *,
    owner: str,
    role: str,
    require_running: bool = True,
) -> dict[str, object]:
    metadata = _docker_json([container_id])
    config = metadata.get("Config") or {}
    labels = config.get("Labels") or {}
    if labels.get(OWNER_LABEL) != owner or labels.get(ROLE_LABEL) != role:
        raise IsolationError(f"container {container_id} is not owned by this runner")
    state = metadata.get("State") or {}
    if require_running and not state.get("Running"):
        raise IsolationError(f"owned {role} container is not running")
    tmpfs = (metadata.get("HostConfig") or {}).get("Tmpfs") or {}
    if "/data" not in tmpfs:
        raise IsolationError(f"owned {role} container lacks temporary /data storage")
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


def _cleanup_owned(containers: dict[str, tuple[str, str]], owner: str) -> None:
    for container_id, (name, role) in containers.items():
        try:
            _assert_owned_container(container_id, owner=owner, role=role, require_running=False)
        except (IsolationError, subprocess.CalledProcessError):
            print(
                f"refusing cleanup of unverified container {name} ({container_id})", file=sys.stderr
            )
            continue
        _run(["docker", "rm", "--force", container_id], check=False, capture_output=True)


def _wait_for_redis(container_id: str, *, owner: str, role: str) -> None:
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        metadata = _assert_owned_container(
            container_id, owner=owner, role=role, require_running=False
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


def _wait_for_neo4j(env: dict[str, str], *, owner: str, role: str, container_id: str) -> None:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        metadata = _assert_owned_container(
            container_id, owner=owner, role=role, require_running=False
        )
        if not (metadata.get("State") or {}).get("Running"):
            if (metadata.get("State") or {}).get("Status") == "exited":
                raise IsolationError("disposable Neo4j exited during startup")
            time.sleep(1)
            continue
        result = _run(
            ["uv", "run", "python", "scripts/bootstrap_neo4j_schema.py", "--json"],
            env=env,
            check=False,
            capture_output=True,
        )
        if result.returncode == 0:
            return
        time.sleep(2)
    raise IsolationError("disposable Neo4j did not become ready")


def _git_metadata(relevant_paths: list[str]) -> dict[str, object]:
    sha = _run(["git", "rev-parse", "HEAD"], capture_output=True).stdout.strip()
    status = _run(["git", "status", "--porcelain", "--untracked-files=all"], capture_output=True)
    dirty = bool(status.stdout.strip())
    manifest_hash = hashlib.sha256()
    manifest_hash.update(status.stdout.encode())
    for relative_path in sorted(relevant_paths):
        path = ROOT_DIR / relative_path
        if path.is_file():
            manifest_hash.update(relative_path.encode())
            manifest_hash.update(path.read_bytes())
    return {
        "commit_sha": sha,
        "working_tree_dirty": dirty,
        "source_manifest_sha256": manifest_hash.hexdigest(),
        "relevant_paths": relevant_paths,
    }


def _write_manifest(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neo4j-image", default="neo4j:5.26-community")
    parser.add_argument("--redis-image", default="redis:7-alpine")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    environment = dict(os.environ)
    try:
        validate_external_endpoint_overrides(environment)
        _assert_docker_available()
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
        containers: dict[str, tuple[str, str]] = {}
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
            neo4j_id = _start_container(
                name=neo4j_name,
                role="neo4j",
                owner=owner,
                image=args.neo4j_image,
                host_port=ports["neo4j"],
                container_port=7687,
                extra_args=["--env-file", str(neo4j_env_file), "--tmpfs", "/logs:rw,size=256m"],
            )
            containers[neo4j_id] = (neo4j_name, "neo4j")
            _assert_owned_container(neo4j_id, owner=owner, role="neo4j", require_running=False)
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
            containers[redis_id] = (redis_name, "redis")
            _assert_owned_container(redis_id, owner=owner, role="redis", require_running=False)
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
            _wait_for_redis(redis_id, owner=owner, role="redis")
            _wait_for_neo4j(runtime_env, owner=owner, role="neo4j", container_id=neo4j_id)
            _assert_owned_container(neo4j_id, owner=owner, role="neo4j")
            _assert_owned_container(redis_id, owner=owner, role="redis")
            _run(
                ["uv", "run", "python", "scripts/bootstrap_neo4j_schema.py", "--apply", "--json"],
                env=runtime_env,
            )
            _run(
                ["uv", "run", "python", "scripts/bootstrap_neo4j_schema.py", "--apply", "--json"],
                env=runtime_env,
            )
            _run(
                ["npm", "--prefix", "frontend", "run", "build"],
                env={**runtime_env, "BACKEND_API_URL": endpoints["api"].url},
            )
            metadata = _git_metadata(
                [
                    "README.md",
                    "scripts/bootstrap_neo4j_schema.py",
                    "scripts/r5_04_e2e_runner.py",
                    "scripts/run_r5_04_e2e_isolated.sh",
                    "src/medtext2kg/graph/client.py",
                    "src/medtext2kg/storage/schema_bootstrap.py",
                    "tests/test_schema_bootstrap.py",
                    "tests/test_r5_04_e2e_isolation.py",
                    "tests/e2e/playwright.config.js",
                ]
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
                    "dependencies": {"neo4j": args.neo4j_image, "redis": args.redis_image},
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
    except (IsolationError, subprocess.CalledProcessError) as exc:
        print(f"isolated E2E failed safely: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
