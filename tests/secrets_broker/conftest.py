"""A broker over temporary directories, and a capture of everything it logs."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from loguru import logger

from nakama_kun.secrets_broker.config import BrokerConfig
from nakama_kun.secrets_broker.server import create_app

TOKEN = "test-broker-token-0123456789abcdef"


@dataclass
class Broker:
    config: BrokerConfig
    app: FastAPI
    secrets_dir: Path
    policy_file: Path

    token: str = TOKEN

    def put(self, name: str, value: str | bytes) -> None:
        data = value.encode("utf-8") if isinstance(value, str) else value
        (self.secrets_dir / name).write_bytes(data)

    def allow(self, tools: dict[str, list[str]]) -> None:
        self.policy_file.write_text(json.dumps({"tools": tools}))

    def transport(self) -> httpx.ASGITransport:
        return httpx.ASGITransport(app=self.app)

    async def post(
        self,
        payload: object = None,
        *,
        authorization: str | None = f"Bearer {TOKEN}",
        content: bytes | None = None,
    ) -> httpx.Response:
        headers = {} if authorization is None else {"Authorization": authorization}
        if content is None:
            content = json.dumps(payload).encode()
        async with httpx.AsyncClient(
            transport=self.transport(), base_url="http://broker"
        ) as client:
            return await client.post("/v1/secrets", content=content, headers=headers)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def broker(tmp_path: Path) -> Broker:
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    policy_file = tmp_path / "policy.json"
    config = BrokerConfig(token=TOKEN, secrets_dir=secrets_dir, policy_file=policy_file)
    return Broker(config, create_app(config), secrets_dir, policy_file)


@pytest.fixture
def logs() -> Iterator[list[str]]:
    """Every loguru record, with tracebacks and local variables (the worst case)."""
    lines: list[str] = []
    sink = logger.add(
        lines.append,
        level="TRACE",
        format="{level} {message} {extra}",
        backtrace=True,
        diagnose=True,
    )
    yield lines
    logger.remove(sink)
