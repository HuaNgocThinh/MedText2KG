"""Regression tests for bounded pre-parse batch request enforcement."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from medtext2kg.api.main import create_app
from medtext2kg.api.request_limits import BatchPayloadLimitMiddleware
from medtext2kg.config import Settings


def _run_middleware(monkeypatch, *, path, body_messages, limit, headers=None):
    monkeypatch.setattr(
        "medtext2kg.api.request_limits.get_settings",
        lambda: Settings(batch_max_upload_bytes=limit, demo_mode=True),
    )
    sent = []
    received = iter(body_messages)

    async def receive():
        return next(received)

    async def send(message):
        sent.append(message)

    async def app(_scope, downstream_receive, downstream_send):
        body = bytearray()
        while True:
            message = await downstream_receive()
            body.extend(message.get("body", b""))
            if not message.get("more_body", False):
                break
        await downstream_send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            }
        )
        await downstream_send({"type": "http.response.body", "body": bytes(body)})

    scope = {
        "type": "http",
        "path": path,
        "headers": [(key.lower().encode(), value.encode()) for key, value in (headers or [])],
    }
    asyncio.run(BatchPayloadLimitMiddleware(app)(scope, receive, send))
    return sent


@pytest.mark.parametrize("path", ["/api/v1/batch/submit", "/api/v1/jobs/submit"])
def test_exact_boundary_is_forwarded(monkeypatch, path):
    body = b"{}"
    sent = _run_middleware(
        monkeypatch,
        path=path,
        body_messages=[{"type": "http.request", "body": body, "more_body": False}],
        limit=len(body),
        headers=[("content-length", str(len(body)))],
    )
    assert sent[0]["status"] == 200
    assert sent[1]["body"] == body


@pytest.mark.parametrize("path", ["/api/v1/batch/submit", "/api/v1/jobs/submit"])
def test_boundary_plus_one_is_rejected_before_application(monkeypatch, path):
    sent = _run_middleware(
        monkeypatch,
        path=path,
        body_messages=[{"type": "http.request", "body": b"{}", "more_body": False}],
        limit=1,
        headers=[("content-length", "2")],
    )
    assert sent[0]["status"] == 413
    assert json.loads(sent[1]["body"])["detail"]["code"] == "PAYLOAD_TOO_LARGE"


def test_large_malformed_json_is_rejected_before_json_parsing(monkeypatch):
    body = b"{" + b"x" * 1024
    sent = _run_middleware(
        monkeypatch,
        path="/api/v1/batch/submit",
        body_messages=[{"type": "http.request", "body": body, "more_body": False}],
        limit=64,
        headers=[("content-length", str(len(body)))],
    )
    assert sent[0]["status"] == 413


def test_missing_content_length_is_counted_from_chunks(monkeypatch):
    sent = _run_middleware(
        monkeypatch,
        path="/api/v1/batch/submit",
        body_messages=[
            {"type": "http.request", "body": b"12", "more_body": True},
            {"type": "http.request", "body": b"3", "more_body": False},
        ],
        limit=2,
    )
    assert sent[0]["status"] == 413


def test_misleading_content_length_cannot_bypass_limit(monkeypatch):
    sent = _run_middleware(
        monkeypatch,
        path="/api/v1/jobs/submit",
        body_messages=[{"type": "http.request", "body": b"123", "more_body": False}],
        limit=2,
        headers=[("content-length", "1")],
    )
    assert sent[0]["status"] == 413


def test_non_batch_endpoint_is_unaffected(monkeypatch):
    sent = _run_middleware(
        monkeypatch,
        path="/api/v1/extract",
        body_messages=[{"type": "http.request", "body": b"123", "more_body": False}],
        limit=2,
    )
    assert sent[0]["status"] == 200
    assert sent[1]["body"] == b"123"


def test_actual_fastapi_oversized_batch_preserves_cors_headers(monkeypatch):
    settings = Settings(batch_max_upload_bytes=2, demo_mode=True)
    monkeypatch.setattr("medtext2kg.api.request_limits.get_settings", lambda: settings)
    client = TestClient(create_app())

    response = client.post(
        "/api/v1/batch/submit",
        headers={
            "Origin": "http://allowed.example",
            "Content-Type": "application/json",
            "Content-Length": "3",
        },
        content=b"{} ",
    )

    assert response.status_code == 413
    assert response.headers["access-control-allow-origin"] == "http://allowed.example"
    assert response.json()["detail"]["code"] == "PAYLOAD_TOO_LARGE"

    health = client.get("/health", headers={"Origin": "http://allowed.example"})
    assert health.status_code == 200
    assert health.headers["access-control-allow-origin"] == "http://allowed.example"
