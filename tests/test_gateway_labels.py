"""Task labels sent to the AgentLedger gateway (issue #21, umbrella SPEC section 6).

Offline: the real SDK clients run against fake transports, so these tests see the
headers that would leave the machine.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import httpx2
import pytest
from telegram import Update
from telegram.ext import ContextTypes

from nakama_kun.ai.config import AISettings
from nakama_kun.ai.factory import create_provider
from nakama_kun.ai.interfaces import LLMProvider
from nakama_kun.ai.models.message import Message
from nakama_kun.ai.services.chat_service import ChatService
from nakama_kun.ai.task_label import current_task_label, task_label
from nakama_kun.orchestration.runner import run_agent_task
from nakama_kun.telegram import handlers
from nakama_kun.tools import ToolRegistry, ToolRouter
from nakama_kun.utils.telemetry import request_context

SESSION = "x-agentledger-session"
USER = "x-agentledger-user"
MSGS = [Message(role="user", content="hi")]
GATEWAYS = ["agentledger", "agentledger-anthropic"]


def _provider(name: str, credential: str = "ledger-secret") -> LLMProvider:
    values: dict[str, Any] = {
        "llm_provider": name,
        "llm_model": "m",
        "llm_base_url": "http://gateway.test",
        "llm_api_key": "k",
        "agentledger_credential": credential,
    }
    return create_provider(AISettings(_env_file=None, **values))


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Headers of every outgoing request; each request is answered with an error."""
    seen: list[Any] = []

    def patch(module: Any) -> None:
        async def handle(transport: Any, request: Any) -> Any:
            seen.append(request.headers)
            await asyncio.sleep(0)
            return module.Response(400, json={"error": {"message": "no"}}, request=request)

        monkeypatch.setattr(module.AsyncHTTPTransport, "handle_async_request", handle)

    patch(httpx)
    patch(httpx2)
    return seen


async def _call(provider: LLMProvider, stream: bool = False) -> None:
    with pytest.raises(Exception, match="no"):
        if stream:
            async for _ in provider.generate_stream(MSGS):
                pass
        else:
            await provider.generate(MSGS)


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("name", GATEWAYS)
async def test_a_gateway_gets_the_labels_of_the_task(
    sent: list[Any], name: str, stream: bool
) -> None:
    with task_label("task-1", "telegram:123456789"):
        await _call(_provider(name), stream)

    assert sent[0][SESSION] == "task-1"
    assert len(sent[0][USER]) == 32
    assert "123456789" not in str(sent[0])


@pytest.mark.anyio
@pytest.mark.parametrize("name", ["vllm", "openai", "anthropic"])
async def test_no_other_provider_gets_labels(sent: list[Any], name: str) -> None:
    with task_label("task-1", "telegram:123456789"):
        await _call(_provider(name))

    assert not [h for h in sent[0] if h.startswith("x-agentledger")]


@pytest.mark.anyio
@pytest.mark.parametrize("name", GATEWAYS)
async def test_a_call_outside_a_task_has_no_labels(sent: list[Any], name: str) -> None:
    await _call(_provider(name))

    assert SESSION not in sent[0]
    assert USER not in sent[0]


@pytest.mark.anyio
@pytest.mark.parametrize("name", GATEWAYS)
async def test_concurrent_tasks_on_one_provider_keep_their_own_labels(
    sent: list[Any], name: str
) -> None:
    provider = _provider(name)

    async def task(number: int) -> None:
        with task_label(f"task-{number}", f"user-{number % 2}"):
            for _ in range(3):
                await _call(provider)

    await asyncio.gather(*(task(n) for n in range(4)))

    users: dict[str, set[str]] = {}
    for headers in sent:
        users.setdefault(headers[SESSION], set()).add(headers[USER])
    assert len(sent) == 12
    assert {task: len(seen) for task, seen in users.items()} == {f"task-{n}": 1 for n in range(4)}
    assert users["task-0"] == users["task-2"] != users["task-1"] == users["task-3"]


@pytest.mark.anyio
async def test_the_user_hash_depends_on_the_credential(sent: list[Any]) -> None:
    with task_label("task-1", "telegram:1"):
        await _call(_provider("agentledger", "one"))
        await _call(_provider("agentledger", "two"))

    assert sent[0][USER] != sent[1][USER]


def test_a_request_gets_a_fresh_id_and_never_the_session_id() -> None:
    seen = []
    for _ in range(2):
        with request_context("hello", session_id="telegram_987654321", user="telegram:5"):
            label = current_task_label()
            assert label is not None
            seen.append(label.task_id)
            assert label.user == "telegram:5"
            # An agent run inside the request has its own id and the same user.
            with task_label("run-id") as inner:
                assert (inner.task_id, inner.user) == ("run-id", "telegram:5")

    assert len({uuid.UUID(task_id) for task_id in seen}) == 2
    assert current_task_label() is None


class RecordingProvider(LLMProvider):
    """Notes the label of each call and fails it."""

    def __init__(self) -> None:
        self.labels: list[Any] = []

    async def generate(self, messages: Any, tools: Any = None, tool_choice: Any = None) -> Any:
        self.labels.append(current_task_label())
        raise RuntimeError("stop here")

    async def generate_stream(self, messages: Any, tools: Any = None, tool_choice: Any = None) -> Any:
        self.labels.append(current_task_label())
        raise RuntimeError("stop here")
        yield  # pragma: no cover

    async def verify_connectivity(self) -> bool:
        return True


@pytest.mark.anyio
async def test_a_headless_run_labels_every_call_with_one_id(tmp_path: Any) -> None:
    provider = RecordingProvider()
    registry = ToolRegistry()

    await run_agent_task(
        "Fix the bug in app.py", ChatService(provider), registry, ToolRouter(registry), workspace_root=tmp_path
    )

    assert provider.labels
    assert None not in provider.labels
    assert len({label.task_id for label in provider.labels}) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("handler", ["ask_handler", "plan_handler", "agent_handler"])
async def test_telegram_labels_the_sender_not_the_chat(
    monkeypatch: pytest.MonkeyPatch, handler: str
) -> None:
    provider = RecordingProvider()
    monkeypatch.setattr("nakama_kun.ai.factory.create_provider", lambda settings: provider)
    settings = MagicMock(telegram_allowed_chat_ids={12345}, telegram_allowed_user_ids={777})
    monkeypatch.setattr(handlers, "TelegramSettings", lambda: settings)
    update = MagicMock(spec=Update, callback_query=None)
    update.effective_chat.id = 12345
    update.effective_user.id = 777
    context = MagicMock(spec=ContextTypes.DEFAULT_TYPE, bot=AsyncMock(), args=["fix", "app.py"])

    with contextlib.suppress(RuntimeError):  # some handlers pass the provider's failure on
        await getattr(handlers, handler)(update, context)

    assert {label.user for label in provider.labels} == {"telegram:777"}
    (task_id,) = {label.task_id for label in provider.labels}
    assert str(uuid.UUID(task_id)) == task_id
