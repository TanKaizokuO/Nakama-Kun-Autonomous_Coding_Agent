"""A tool call that the gateway refuses does not end the work of an agent.

Offline: the real SDK clients and agents run against a fake transport. The
refusals have the form that AgentLedger writes (``refuse_body`` in
``agentledger-core/src/protocol/refusal.rs``).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import httpx2
import pytest

from nakama_kun.agents.coder import CoderAgent
from nakama_kun.agents.refusals import MAX_REFUSED_CALLS
from nakama_kun.agents.test_agent import TestAgent as TesterAgent
from nakama_kun.ai.config import AISettings
from nakama_kun.ai.exceptions import GatewayRefusedError
from nakama_kun.ai.factory import create_provider
from nakama_kun.ai.models.message import Message
from nakama_kun.ai.services.chat_service import ChatService
from nakama_kun.orchestration.evidence import build_evidence_snapshot
from nakama_kun.orchestration.runner import run_agent_task
from nakama_kun.tools import ToolRouter, build_default_registry
from nakama_kun.tools.registry import ToolRegistry

NO_MATCH = "denied by tool policy: nakama-tools: the arguments of tool 'run_command' match no entry"
EXPIRED = "held for approval by tool policy: nakama-tools: tool 'run_command'; the approval expired"
LOST = "held for approval by tool policy: p: tool 'run_command'; the agent has lost its access"
WIRES = ("agentledger", "agentledger-anthropic")
Body = dict[str, Any]


def text_reply(wire: str, text: str) -> Body:
    """A reply with *text* in exactly the form of a refusal."""
    if wire == "agentledger-anthropic":
        return {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 7},
        }
    return {
        "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{
            "index": 0, "message": {"role": "assistant", "content": text, "refusal": None},
            "logprobs": None, "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
    }


def refusal(wire: str, reason: str = NO_MATCH) -> Body:
    return text_reply(wire, f"Tool call blocked: {reason}")


def write_call(wire: str) -> Body:
    arguments = {"path": "app.py", "content": "greeting = 'Hello'\n"}
    if wire == "agentledger-anthropic":
        return {
            **text_reply(wire, ""), "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "id": "t1", "name": "write_file", "input": arguments}],
        }
    body = text_reply(wire, "")
    body["choices"][0]["finish_reason"] = "tool_calls"
    body["choices"][0]["message"] = {"role": "assistant", "content": None, "tool_calls": [{
        "id": "t1", "type": "function",
        "function": {"name": "write_file", "arguments": json.dumps(arguments)},
    }]}
    return body


class Gateway:
    """Answers with the scripted bodies; the last one repeats."""

    def __init__(self) -> None:
        self.answers: list[Body] = []
        self.requests: list[Body] = []

    def answer(self, request: Body) -> Body:
        self.requests.append(request)
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch) -> Gateway:
    fake = Gateway()
    for http in (httpx, httpx2):
        async def handle(transport: Any, request: Any, http: Any = http) -> Any:
            body = fake.answer(json.loads(request.content))
            return http.Response(
                200, headers={"content-type": "application/json"},
                content=json.dumps(body).encode(), request=request,
            )

        monkeypatch.setattr(http.AsyncHTTPTransport, "handle_async_request", handle)
    return fake


def provider(name: str) -> Any:
    return create_provider(AISettings(
        _env_file=None, llm_provider=name, llm_base_url="http://gateway.test/v1",
        llm_model="m", llm_api_key="dummy", agentledger_credential="ledger-secret",
    ))


class RecordingRouter:
    """Runs no tool; records what an agent dispatched."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def dispatch(self, name: str, arguments: Any, **_: Any) -> Any:
        from nakama_kun.tools import ToolResult

        self.calls.append(name)
        return ToolResult(success=True, output="File written: app.py")


def make_agent(kind: Callable[..., Any], wire: str, root: Path) -> tuple[Any, RecordingRouter]:
    router = RecordingRouter()
    return kind(ChatService(provider(wire)), build_default_registry(str(root)), router), router


def state(**extra: Any) -> dict[str, Any]:
    return {"goal": "Fix the typo in app.py.", "messages": [], **extra}


@pytest.mark.anyio
@pytest.mark.parametrize("wire", WIRES)
@pytest.mark.parametrize("kind", [CoderAgent, TesterAgent])
async def test_agent_goes_on_after_a_refused_call(
    gateway: Gateway, tmp_path: Path, kind: Callable[..., Any], wire: str
) -> None:
    gateway.answers = [refusal(wire), write_call(wire), text_reply(wire, "Done.")]
    agent, router = make_agent(kind, wire, tmp_path)

    result = await agent.execute(state())

    assert router.calls == ["write_file"]
    told = json.dumps(gateway.requests[1]["messages"][-1])
    assert "match no entry" in told
    assert "Do not request the same call again" in told
    # The refusal is not shown to the model as its own words.
    assert not any("blocked" in (m.content or "") for m in result["messages"] if m.role == "assistant")
    assert result["agent_history"][0]["handoff"]["refused_calls"] == [NO_MATCH]


@pytest.mark.anyio
@pytest.mark.parametrize("wire", WIRES)
async def test_coder_stops_after_the_limit_and_says_why(
    gateway: Gateway, tmp_path: Path, wire: str
) -> None:
    gateway.answers = [refusal(wire), refusal(wire, EXPIRED)]
    agent, router = make_agent(CoderAgent, wire, tmp_path)

    result = await agent.execute(state())

    assert len(gateway.requests) == MAX_REFUSED_CALLS
    assert router.calls == []
    assert result["tool_results"] == []
    entry = result["agent_history"][0]
    assert "CoderAgent stopped: the gateway refused 3 tool calls" in entry["thought"]
    assert "the approval expired" in entry["thought"]
    assert result["messages"][-1].content == entry["handoff"]["stopped"]


@pytest.mark.anyio
async def test_tester_stops_after_the_limit(gateway: Gateway, tmp_path: Path) -> None:
    gateway.answers = [refusal("agentledger")]
    agent, router = make_agent(TesterAgent, "agentledger", tmp_path)

    result = await agent.execute(state())

    # One more request asks for the summary, without any tool.
    assert len(gateway.requests) == MAX_REFUSED_CALLS + 1
    assert "tools" not in gateway.requests[-1]
    assert router.calls == []
    assert "TestAgent stopped" in result["agent_history"][0]["thought"]
    assert result["test_report"].passed == 0


@pytest.mark.anyio
async def test_limit_counts_over_the_whole_task(gateway: Gateway, tmp_path: Path) -> None:
    gateway.answers = [refusal("agentledger")]
    agent, _ = make_agent(CoderAgent, "agentledger", tmp_path)
    before = [
        {"agent": "CoderAgent", "handoff": {"refused_calls": [NO_MATCH, NO_MATCH]}},
        # Another agent has its own count.
        {"agent": "TestAgent", "handoff": {"refused_calls": [NO_MATCH]}},
    ]

    first = await agent.execute(state(agent_history=before))
    again = await agent.execute(state(agent_history=before + first["agent_history"]))

    assert len(gateway.requests) == 1
    assert "stopped" in again["agent_history"][0]["handoff"]
    assert again["tool_results"] == []


@pytest.mark.anyio
@pytest.mark.parametrize("wire", WIRES)
async def test_lost_access_ends_the_task_at_once(
    gateway: Gateway, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wire: str
) -> None:
    monkeypatch.chdir(tmp_path)
    gateway.answers = [refusal(wire, LOST)]
    registry = ToolRegistry()

    result = await run_agent_task(
        "Fix the bug in app.py", ChatService(provider(wire)), registry, ToolRouter(registry)
    )

    assert result.status == "access_refused:access_lost"
    assert len(gateway.requests) == 1
    assert "The task is not complete" in (result.report or "")


@pytest.mark.anyio
async def test_a_tool_name_cannot_pass_as_lost_access(gateway: Gateway) -> None:
    reason = "denied by credential scope: tool 'x; the agent has lost its access' is not listed"
    gateway.answers = [refusal("agentledger", reason)]

    reply = await provider("agentledger").generate([Message(role="user", content="hi")])

    assert reply.refused_call == reason


def _with(body: Body, **fields: Any) -> Body:
    return {**body, **fields}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("name", "body"),
    [
        # Words alone: a model or a file can write them.
        ("agentledger", text_reply("agentledger", "The tool call was refused by policy.")),
        ("agentledger", text_reply("agentledger", f"I saw: Tool call blocked: {NO_MATCH}")),
        ("agentledger", text_reply("agentledger", "Tool call blocked: ask the user")),
        # The right words in a reply that the provider wrote.
        ("agentledger", _with(refusal("agentledger"), system_fingerprint="fp_1")),
        ("agentledger", _with(refusal("agentledger"), choices=[{
            "index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": f"Tool call blocked: {NO_MATCH}"},
        }])),
        ("agentledger-anthropic", _with(refusal("agentledger-anthropic"), stop_reason="max_tokens")),
        # No gateway in between.
        ("openai", refusal("openai")),
        ("anthropic", refusal("agentledger-anthropic")),
    ],
)
async def test_other_replies_are_not_refusals(gateway: Gateway, name: str, body: Body) -> None:
    gateway.answers = [body]

    reply = await provider(name).generate([Message(role="user", content="hi")])

    assert reply.refused_call is None
    assert reply.content


@pytest.mark.anyio
async def test_refusal_is_never_an_approval(gateway: Gateway, tmp_path: Path) -> None:
    """The reason can hold the word "approval"; no reviewer decision comes from it."""
    from nakama_kun.agents.reviewer import ReviewerAgent

    gateway.answers = [refusal("agentledger", EXPIRED)]
    reviewer = ReviewerAgent(ChatService(provider("agentledger")), str(tmp_path))

    result = await reviewer.review(state())

    assert result["agent_history"][0]["handoff"]["approved"] is False


def test_final_report_names_the_refusals(tmp_path: Path) -> None:
    stopped = "CoderAgent stopped: the gateway refused 3 tool calls, which did not run."
    history = [{"agent": "CoderAgent", "handoff": {"stopped": stopped}}] * 2

    snapshot = build_evidence_snapshot(
        state(task_type="MODIFICATION", agent_history=history), str(tmp_path)
    )

    assert snapshot.outcome == "incomplete"
    assert snapshot.reasons.count(stopped) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("wire", WIRES)
async def test_kill_during_the_work_still_raises(
    gateway: Gateway, tmp_path: Path, wire: str
) -> None:
    gateway.answers = [refusal(wire), refusal(wire, LOST)]
    agent, router = make_agent(CoderAgent, wire, tmp_path)

    with pytest.raises(GatewayRefusedError) as info:
        await agent.execute(state())

    assert info.value.code == "access_lost"
    assert len(gateway.requests) == 2
    assert router.calls == []
