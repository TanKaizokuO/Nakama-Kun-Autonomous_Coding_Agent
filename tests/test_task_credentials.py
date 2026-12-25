"""One gateway credential per task, seen from the agent.

Offline: the real SDK clients and the real issuer service run; only the network and
the gateway behind it are fake.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import httpx2
import pytest
from pydantic import SecretStr

from nakama_kun.ai.config import AISettings
from nakama_kun.ai.exceptions import AIError, ConfigurationError, CredentialIssuerError
from nakama_kun.ai.factory import create_provider
from nakama_kun.ai.interfaces import LLMProvider
from nakama_kun.ai.models.message import Message
from nakama_kun.ai.providers.presets import gateway_headers, tool_gateway_headers
from nakama_kun.ai.services.chat_service import ChatService
from nakama_kun.ai.task_credential import (
    TaskCredentialProvider,
    current_task_credential,
    task_credential_scope,
)
from nakama_kun.ai.task_label import task_label
from nakama_kun.credential_issuer.app import create_app
from nakama_kun.credential_issuer.config import IssuerSettings
from nakama_kun.orchestration.budget import BudgetStop
from nakama_kun.orchestration.runner import run_agent_task
from nakama_kun.tools.registry import ToolRegistry
from nakama_kun.tools.router import ToolRouter

CREDENTIAL = "x-agentledger-credential"
USER = "x-agentledger-user"
TOKEN = "t" * 40
MSGS = [Message(role="user", content="hi")]
WIRES = ("agentledger", "agentledger-anthropic")
UNAUTHORIZED = (401, {"error": "unauthorized", "code": 401})
BAD_REQUEST = (400, {"error": {"message": "no"}})


class World:
    """Everything outside the agent process."""

    def __init__(self, tmp_path: Path) -> None:
        self.answer: tuple[int, dict[str, Any]] = BAD_REQUEST
        self.model_calls: list[dict[str, str]] = []
        self.issued: list[dict[str, Any]] = []
        self.revoked: list[str] = []
        self.issuer_down = False
        self.issuer_calls = 0
        self.issuer = httpx.ASGITransport(
            app=create_app(
                IssuerSettings(
                    gateway_url="http://ledger.test:4001",
                    agent_id="nakama",
                    ledger_file=str(tmp_path / "leases.jsonl"),
                    management_key=SecretStr("management-key"),
                    token=SecretStr(TOKEN),
                    models="some-*",
                    tools="*",
                    providers="openai,anthropic",
                ),
                httpx.MockTransport(self._management),
            )
        )

    def _management(self, request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            self.revoked.append(request.url.path.rsplit("/", 1)[-1])
            return httpx.Response(200, json={})
        self.issued.append(json.loads(request.content))
        number = len(self.issued)
        data = {
            "credential_id": f"cred-{number}",
            "credential": f"secret-{number}",
            "expires_at_ms": 4_000_000_000_000,
        }
        return httpx.Response(201, json={"data": data})


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    fake = World(tmp_path)

    for http in (httpx, httpx2):

        async def handle(transport: Any, request: Any, http: Any = http) -> Any:
            if request.url.host == "issuer.test":
                fake.issuer_calls += 1
                if fake.issuer_down:
                    raise httpx.ConnectError("down", request=request)
                return await fake.issuer.handle_async_request(request)
            fake.model_calls.append(dict(request.headers))
            await asyncio.sleep(0)
            status, body = fake.answer
            return http.Response(status, json=body, request=request)

        monkeypatch.setattr(http.AsyncHTTPTransport, "handle_async_request", handle)

    monkeypatch.setenv("NAKAMA_CREDENTIAL_ISSUER_URL", "http://issuer.test")
    monkeypatch.setenv("NAKAMA_CREDENTIAL_ISSUER_TOKEN", TOKEN)
    return fake


def _settings(wire: str = "agentledger", **values: Any) -> AISettings:
    return AISettings(
        _env_file=None,
        **{
            "llm_provider": wire,
            "llm_base_url": "http://gateway.test/v1",
            "llm_model": "some-model",
            "user_label_key": SecretStr("label-key"),
            **values,
        },
    )


def _provider(wire: str = "agentledger", **values: Any) -> LLMProvider:
    return create_provider(_settings(wire, **values))


async def _call(provider: LLMProvider) -> None:
    with pytest.raises(AIError, match="no"):
        await provider.generate(MSGS)


@pytest.mark.anyio
@pytest.mark.parametrize("wire", WIRES)
async def test_a_task_uses_its_own_credential_and_gives_it_back(world: World, wire: str) -> None:
    provider = _provider(wire, agentledger_credential=SecretStr("static-secret"))
    schemas = [{"type": "function", "function": {"name": "read_file"}}]

    with task_label("task-1", "telegram:42"):
        async with task_credential_scope(provider, schemas):
            await _call(provider)
            assert world.revoked == []

    assert world.model_calls[0][CREDENTIAL] == "secret-1"
    assert "static-secret" not in str(world.model_calls)
    assert world.issued[0]["scope"] == {
        "providers": ["openai" if wire == "agentledger" else "anthropic"],
        "models": ["some-model"],
        "tools": ["read_file"],
    }
    assert world.revoked == ["cred-1"]
    assert current_task_credential() is None


@pytest.mark.anyio
@pytest.mark.parametrize("wire", WIRES)
async def test_concurrent_tasks_never_share_a_credential(world: World, wire: str) -> None:
    provider = _provider(wire)  # shared, as in the web app
    inside = asyncio.Barrier(3)

    async def task(number: int) -> tuple[str, list[str]]:
        with task_label(f"task-{number}", "web"):
            async with task_credential_scope(provider) as lease:
                assert lease is not None
                await inside.wait()
                await _call(provider)
                await _call(provider)
                own = lease.credential.get_secret_value()
        used = [
            call[CREDENTIAL]
            for call in world.model_calls
            if call["x-agentledger-session"] == f"task-{number}"
        ]
        return own, used

    results = await asyncio.gather(*(task(number) for number in range(3)))

    assert len({own for own, _ in results}) == 3
    for own, used in results:
        assert used == [own, own]
    assert sorted(world.revoked) == ["cred-1", "cred-2", "cred-3"]


@pytest.mark.anyio
async def test_a_nested_scope_shares_only_within_the_task(world: World) -> None:
    provider = _provider()

    with task_label("outer", "cli"):
        async with task_credential_scope(provider) as outer:
            async with task_credential_scope(provider) as same:
                assert same is outer
            assert world.revoked == []
            with task_label("other", "cli"):
                async with task_credential_scope(provider) as other:
                    assert other is not None and outer is not None
                    assert other.lease_id != outer.lease_id
            assert current_task_credential() is outer


@pytest.mark.anyio
@pytest.mark.parametrize(
    "error", [RuntimeError("crash"), asyncio.CancelledError(), BudgetStop("stopped", "test")]
)
async def test_the_credential_is_revoked_however_the_task_ends(
    world: World, error: BaseException
) -> None:
    with pytest.raises(type(error)):
        async with task_credential_scope(_provider()):
            raise error

    assert world.revoked == ["cred-1"]


@pytest.mark.anyio
async def test_a_task_does_not_start_without_the_issuer(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    world.issuer_down = True
    registry = ToolRegistry()
    # The static credential must not become a fallback.
    chat = ChatService(_provider(agentledger_credential=SecretStr("static-secret")))

    result = await run_agent_task("Fix the bug", chat, registry, ToolRouter(registry))

    assert result.status == "error"
    assert result.error is not None and "was not started" in result.error
    assert result.metrics["nodes"] == []

    assert world.issuer_calls == 1
    assert world.model_calls == []


@pytest.mark.anyio
async def test_a_refused_model_starts_no_task(world: World) -> None:
    with pytest.raises(CredentialIssuerError, match="'other' is not allowed"):
        async with task_credential_scope(_provider(llm_model="other")):
            raise AssertionError("the task started")

    assert world.issued == []


@pytest.mark.anyio
@pytest.mark.parametrize("wire", WIRES)
async def test_a_revoked_credential_ends_the_task_without_a_retry(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wire: str
) -> None:
    monkeypatch.chdir(tmp_path)
    world.answer = UNAUTHORIZED
    registry = ToolRegistry()

    result = await run_agent_task(
        "Fix the bug", ChatService(_provider(wire)), registry, ToolRouter(registry)
    )

    assert result.status == "access_refused:unauthorized"
    assert result.report is not None and "Start the task again" in result.report
    assert len(world.model_calls) == 1
    assert len(world.issued) == 1  # no second credential for the same task
    assert world.revoked == ["cred-1"]


@pytest.mark.anyio
async def test_a_call_outside_a_task_is_refused(world: World) -> None:
    provider = _provider(agentledger_credential=SecretStr("static-secret"))

    with pytest.raises(AIError):
        await provider.generate(MSGS)

    assert world.model_calls == []


@pytest.mark.anyio
async def test_without_an_issuer_the_static_credential_is_used(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NAKAMA_CREDENTIAL_ISSUER_URL")
    provider = _provider(agentledger_credential=SecretStr("static-secret"))

    async with task_credential_scope(provider) as lease:
        assert lease is None
        await _call(provider)

    assert world.model_calls[0][CREDENTIAL] == "static-secret"
    assert world.issuer_calls == 0


@pytest.mark.anyio
async def test_other_providers_never_ask_the_issuer(world: World) -> None:
    provider = _provider("openai", llm_api_key=SecretStr("k"))

    async with task_credential_scope(provider) as lease:
        assert lease is None
        await _call(provider)

    assert world.issuer_calls == 0
    assert CREDENTIAL not in world.model_calls[0]


@pytest.mark.anyio
async def test_the_user_label_is_stable_across_tasks(world: World) -> None:
    provider = _provider()
    for number, user in enumerate(["telegram:1", "telegram:1", "telegram:2"]):
        with task_label(f"task-{number}", user):
            async with task_credential_scope(provider):
                await _call(provider)

    labels = [call[USER] for call in world.model_calls]
    assert labels[0] == labels[1] != labels[2]


@pytest.mark.parametrize(
    ("name", "value"),
    [("NAKAMA_CREDENTIAL_ISSUER_TOKEN", ""), ("NAKAMA_CREDENTIAL_ISSUER_TOKEN_FILE", "/nonexistent")],
)
def test_an_incomplete_issuer_setup_fails_at_startup(
    world: World, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError, match="NAKAMA_CREDENTIAL_ISSUER_TOKEN"):
        _provider()


def test_an_issuer_needs_a_label_key(world: World) -> None:
    with pytest.raises(ConfigurationError, match="NAKAMA_USER_LABEL_KEY"):
        _provider(user_label_key=None)


def _issuer(handler: Any) -> TaskCredentialProvider:
    return TaskCredentialProvider(
        "http://issuer.test/", SecretStr(TOKEN), httpx.MockTransport(handler)
    )


SCOPE: dict[str, Any] = {
    "task_id": "task-1", "user": "0" * 32, "wire": "openai", "model": "m", "tools": [],
}


@pytest.mark.anyio
@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(200, json={"lease_id": "l", "credential": "c", "heartbeat_secs": 1}),
        httpx.Response(201, content=b"not json"),
        httpx.Response(201, json={"lease_id": "l", "heartbeat_secs": 1}),
        httpx.Response(201, json={"lease_id": "l", "credential": "c", "heartbeat_secs": 0}),
        httpx.Response(302, headers={"location": "http://evil.test"}),
        httpx.Response(500),
    ],
)
async def test_a_wrong_answer_of_the_issuer_starts_no_task(answer: httpx.Response) -> None:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return answer

    with pytest.raises(CredentialIssuerError, match="was not started"):
        async with _issuer(handle).scope(**SCOPE):
            raise AssertionError("the task started")

    assert len(requests) == 1


@pytest.mark.anyio
async def test_heartbeats_go_on_after_an_error_and_stop_with_the_task() -> None:
    beats = 0
    enough = asyncio.Event()
    released = False

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal beats, released
        if request.url.path == "/v1/leases":
            return httpx.Response(
                201,
                json={
                    "lease_id": "l",
                    "credential": "c",
                    "tool_credential": "tc",
                    "heartbeat_secs": 0.01,
                },
            )
        if request.method == "DELETE":
            released = True
            return httpx.Response(204)
        assert not released
        beats += 1
        if beats == 1:
            raise httpx.ConnectError("blip", request=request)
        if beats == 3:
            enough.set()
        return httpx.Response(204)

    async with _issuer(handle).scope(**SCOPE) as lease:
        assert "SecretStr('**********')" in repr(lease)
        assert gateway_headers(_settings()) == {CREDENTIAL: "c"}
        assert tool_gateway_headers()[CREDENTIAL] == "tc"
        await asyncio.wait_for(enough.wait(), 5)

    seen = beats
    await asyncio.sleep(0.05)
    assert released
    assert beats == seen


@pytest.mark.anyio
async def test_mcp_without_its_credential_is_refused(world: World) -> None:
    provider = _provider()
    async with task_credential_scope(provider):
        with pytest.raises(ConfigurationError, match="NAKAMA_ISSUER_MCP"):
            tool_gateway_headers()
