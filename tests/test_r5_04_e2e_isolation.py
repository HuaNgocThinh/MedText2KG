"""Regression tests for the disposable R5-04 E2E runner safety gates."""

from __future__ import annotations

import socket
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from r5_04_e2e_runner import (  # noqa: E402
    IsolationError,
    _assert_name_free,
    assert_port_available,
    choose_available_port,
    parse_loopback_endpoint,
    validate_external_endpoint_overrides,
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


def test_runner_refuses_preexisting_container(monkeypatch):
    def fake_run(*_args, **_kwargs):
        return subprocess.CompletedProcess(args=["docker"], returncode=0, stdout="", stderr="")

    monkeypatch.setattr("r5_04_e2e_runner._run", fake_run)
    with pytest.raises(IsolationError, match="pre-existing container"):
        _assert_name_free("shared-neo4j")
