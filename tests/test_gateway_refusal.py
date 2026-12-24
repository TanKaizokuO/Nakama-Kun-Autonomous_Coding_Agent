"""A refusal by the AgentLedger gateway ends the task (issue #21).

Offline: the real SDK clients and the real agent graph run against a fake
transport that answers with the gateway's documented bodies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import httpx2
import pytest

from nakama_kun.ai.config import AISettings
from nakama_kun.ai.exceptions import AIError, GatewayRefusedError
from nakama_kun.ai.factory import create_provider
from nakama_kun.ai.models.message import Message
from nakama_kun.ai.services.chat_service import ChatService
from nakama_kun.orchestration.budget import (
    AccessRefused,
    BudgetedProvider,
    TaskBudget,
)
from nakama_kun.orchestration.runner import run_agent_task
from nakama_kun.tools.registry import ToolRegistry
from nakama_kun.tools.router import ToolRouter

MSGS = [Message(role="user", content="hi")]
WIRES = ("agentledger", "agentledger-anthropic")
KILLED = (403, {
    "error": "agent_blocked", "code": 403,
    "message": "This agent is not permitted to make requests",
})
DEAD_CREDENTIAL = (401, {"error": "unauthorized", "code": 401})
OUT_OF_SCOPE = (403, {
    "error": "credential_out_of_scope", "code": 403,
    "message": "model 'x' is not in the scope of the credential", "rule_id": "credential-scope",
})


class Gateway:
    def __init__(self) -> None:
        self.answer: tuple[int, dict[str, Any]] = KILLED
        self.requests = 0


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch) -> Gateway:
    fake = Gateway()

    for http in (httpx, httpx2):
        async def handle(transport: Any, request: Any, http: Any = http) -> Any:
            fake.requests += 1
            status, body = fake.answer
            return http.Response(
                status, headers={"content-type": "application/json"},
                content=json.dumps(body).encode(), request=request,
            )

        monkeypatch.setattr(http.AsyncHTTPTransport, "handle_async_request", handle)
    return fake


def _provider(wire: str) -> Any:
    return create_provider(AISettings(
        _env_file=None, llm_provider=wire, llm_base_url="http://gateway.test/v1",
        llm_model="some-model", agentledger_credential="ledger-secret",
    ))


@pytest.mark.anyio
@pytest.mark.parametrize("wire", WIRES)
@pytest.mark.parametrize(
    ("answer", "status", "wording"),
    [
        (KILLED, "access_refused:agent_blocked", "kill switch"),
        (DEAD_CREDENTIAL, "access_refused:unauthorized", "expired or revoked"),
        (OUT_OF_SCOPE, "access_refused:credential_out_of_scope", "does not cover"),
    ],
)
async def test_refusal_ends_the_task_after_one_request(
    gateway: Gateway, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    wire: str, answer: tuple[int, dict[str, Any]], status: str, wording: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    gateway.answer = answer
    registry = ToolRegistry()

    result = await run_agent_task(
        "Fix the bug in app.py", ChatService(_provider(wire)), registry, ToolRouter(registry)
    )

    assert result.status == status
    assert gateway.requests == 1
    assert result.report is not None
    assert wording in result.report
    assert "The task is not complete" in result.report


@pytest.mark.anyio
@pytest.mark.parametrize("wire", WIRES)
async def test_refused_stream_stops_the_budget_for_good(gateway: Gateway, wire: str) -> None:
    provider = BudgetedProvider(_provider(wire), TaskBudget())

    with pytest.raises(AccessRefused):
        async for _ in provider.generate_stream(MSGS):
            pass
    with pytest.raises(AccessRefused):
        await provider.generate(MSGS)

    assert gateway.requests == 1


@pytest.mark.anyio
@pytest.mark.parametrize("wire", WIRES)
@pytest.mark.parametrize(
    "answer",
    [
        # Relayed from the provider behind the gateway: `error` is an object.
        (401, {"error": {"type": "invalid_api_key", "message": "bad key"}}),
        (403, {"error": {"type": "permission_error", "message": "no access"}}),
        # One refused request does not mean that the agent is refused.
        (403, {"error": "tool_denied", "code": 403, "message": "x", "rule_id": "r"}),
    ],
)
async def test_other_errors_are_not_mistaken_for_a_refused_agent(
    gateway: Gateway, wire: str, answer: tuple[int, dict[str, Any]]
) -> None:
    gateway.answer = answer

    with pytest.raises(AIError) as info:
        await _provider(wire).generate(MSGS)

    assert not isinstance(info.value, GatewayRefusedError)
