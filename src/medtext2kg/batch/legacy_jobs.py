"""Redis registry for legacy job response payloads."""

from __future__ import annotations

import json
from collections.abc import Iterator, MutableMapping
from typing import Any

import redis

from medtext2kg.config import get_settings

KEY_PREFIX = "medtext2kg:batch:legacy_job:"


class LegacyJobRegistry(MutableMapping[str, dict[str, Any]]):
    def __init__(
        self, *, client: redis.Redis | None = None, ttl_seconds: int | None = None
    ) -> None:
        self._client = client
        self._ttl = ttl_seconds

    @property
    def client(self) -> redis.Redis:
        if self._client is None:
            self._client = redis.Redis.from_url(
                get_settings().redis_url,
                decode_responses=True,
                socket_timeout=2.0,
                socket_connect_timeout=2.0,
            )
        return self._client

    @property
    def is_using_redis(self) -> bool:
        self.client.ping()
        return True

    @staticmethod
    def _key(job_id: str) -> str:
        return f"{KEY_PREFIX}{job_id}"

    def __getitem__(self, job_id: str) -> dict[str, Any]:
        raw = self.client.get(self._key(job_id))
        if raw is None:
            raise KeyError(job_id)
        return json.loads(raw)

    def __setitem__(self, job_id: str, payload: dict[str, Any]) -> None:
        self.client.set(
            self._key(job_id),
            json.dumps(payload),
            ex=self._ttl or get_settings().batch_job_ttl_seconds,
        )

    def __delitem__(self, job_id: str) -> None:
        if not self.client.delete(self._key(job_id)):
            raise KeyError(job_id)

    def __iter__(self) -> Iterator[str]:
        for key in self.client.scan_iter(match=f"{KEY_PREFIX}*", count=200):
            if isinstance(key, bytes):
                key = key.decode()
            yield key.removeprefix(KEY_PREFIX)

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def update_fields(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        key = self._key(job_id)
        with self.client.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(key)
                    raw = pipe.get(key)
                    if raw is None:
                        pipe.unwatch()
                        return None
                    payload = {**json.loads(raw), **fields}
                    pipe.multi()
                    pipe.set(
                        key,
                        json.dumps(payload),
                        ex=self._ttl or get_settings().batch_job_ttl_seconds,
                    )
                    pipe.execute()
                    return payload
                except redis.WatchError:
                    continue

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
