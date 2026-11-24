"""ASGI request-size guards for endpoints that accept JSON batch payloads."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

from medtext2kg.common.status import ErrorCode
from medtext2kg.config import get_settings

ASGIMessage = dict[str, Any]
ASGIReceive = Callable[[], Awaitable[ASGIMessage]]
ASGISend = Callable[[ASGIMessage], Awaitable[None]]
ASGIApp = Callable[[dict[str, Any], ASGIReceive, ASGISend], Awaitable[None]]

BATCH_JSON_PATHS = frozenset(
    {
        "/api/v1/batch/submit",
        "/api/v1/jobs/submit",
        "/api/v1/batch",
    }
)


class RequestBodyTooLarge(Exception):
    """Internal signal used to stop body streaming before JSON parsing."""


class BatchPayloadLimitMiddleware:
    """Bound batch request bodies at the ASGI receive boundary.

    Content-Length is used as an early rejection hint, but the wrapped receive
    callable also counts actual chunks so missing or misleading headers cannot
    bypass the limit. Non-batch requests pass through untouched.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: ASGIReceive,
        send: ASGISend,
    ) -> None:
        if scope.get("type") != "http" or scope.get("path") not in BATCH_JSON_PATHS:
            await self.app(scope, receive, send)
            return

        limit = get_settings().batch_max_upload_bytes
        content_length = self._content_length(scope)
        if content_length is not None and content_length > limit:
            await self._send_rejection(send, limit)
            return

        total = 0

        async def limited_receive() -> ASGIMessage:
            nonlocal total
            message = await receive()
            if message.get("type") != "http.request":
                return message
            body = message.get("body", b"")
            total += len(body)
            if total > limit:
                raise RequestBodyTooLarge
            return message

        try:
            await self.app(scope, limited_receive, send)
        except RequestBodyTooLarge:
            await self._send_rejection(send, limit)

    @staticmethod
    def _content_length(scope: dict[str, Any]) -> int | None:
        for key, value in scope.get("headers", []):
            if key.lower() != b"content-length":
                continue
            try:
                parsed = int(value)
            except (TypeError, ValueError):
                return None
            return parsed if parsed >= 0 else None
        return None

    @staticmethod
    async def _send_rejection(send: ASGISend, limit: int) -> None:
        body = json.dumps(
            {
                "detail": {
                    "code": str(ErrorCode.PAYLOAD_TOO_LARGE),
                    "message": f"Payload exceeds the maximum size of {limit} bytes.",
                }
            }
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
