"""The Anthropic Messages backend (issue #20).

Offline: the real SDK client runs against a fake transport, so these tests see
exactly the URL, headers and body that would leave the machine. The SDK is built
on ``httpx2``, not ``httpx``.
"""

from __future__ import annotations

import json
import socket
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx2
import pytest

from nakama_kun.ai.capabilities import CapabilityError
from nakama_kun.ai.config import AISettings
from nakama_kun.ai.exceptions import AIError, NetworkError, RateLimitError
from nakama_kun.ai.factory import create_provider
from nakama_kun.ai.models.message import Message, ToolCall
from nakama_kun.ai.models.stream import StreamEnd, ToolCallDelta

MSGS = [Message(role="user", content="hi")]
TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
}
ANTHROPIC = {"llm_provider": "anthropic", "llm_model": "some-claude", "llm_api_key": "k"}
GATEWAY = {
    "llm_provider": "agentledger-anthropic",
    "llm_base_url": "http://gateway.test",
    "llm_model": "some-claude",
    "agentledger_credential": "ledger-secret",
}


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail the test, without connecting, if the fake transport is bypassed."""
    attempts: list[tuple[Any, ...]] = []

    def refuse(*args: Any, **kwargs: Any) -> Any:
        attempts.append(args)
        raise OSError("network access in an offline test")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    yield
    # The provider turns the OSError into NetworkError, which a test may expect.
    assert not attempts, "the test tried to reach the network"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "LLM_SUPPORTS_TOOLS",
        "LLM_TIMEOUT_S",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_CUSTOM_HEADERS",
    ):
        monkeypatch.delenv(name, raising=False)


def _message(*content: dict[str, Any], stop_reason: str = "end_turn") -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "served-model",
        "content": list(content),
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 10,
            "cache_creation_input_tokens": 3,
            "cache_read_input_tokens": 4,
            "output_tokens": 5,
        },
    }


class FakeServer:
    """Records every outgoing request and answers with one canned response."""

    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []
        self.status = 200
        self.headers: dict[str, str] = {}
        self.content: bytes | AsyncIterator[bytes] = json.dumps(
            _message({"type": "text", "text": "ok"})
        ).encode()

    def events(self, *events: dict[str, Any]) -> None:
        self.headers = {"content-type": "text/event-stream"}
        self.content = "".join(
            f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events
        ).encode()

    def drop_after(self, *events: dict[str, Any]) -> None:
        """Stream *events*, then lose the connection."""
        self.events(*events)
        sent = self.content
        assert isinstance(sent, bytes)

        async def body() -> AsyncIterator[bytes]:
            yield sent
            raise httpx2.ReadError("connection reset")

        self.content = body()

    @property
    def body(self) -> dict[str, Any]:
        payload: dict[str, Any] = json.loads(self.requests[-1].content)
        return payload


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> FakeServer:
    fake = FakeServer()

    async def handle(
        transport: httpx2.AsyncHTTPTransport, request: httpx2.Request
    ) -> httpx2.Response:
        fake.requests.append(request)
        # No SDK retries: an error answers the one request the test looks at.
        headers = {
            "content-type": "application/json",
            "x-should-retry": "false",
            **fake.headers,
        }
        return httpx2.Response(fake.status, headers=headers, content=fake.content)

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", handle)
    return fake


def _provider(**values: Any) -> Any:
    return create_provider(AISettings(_env_file=None, **values))


def _call(call_id: str, path: str) -> ToolCall:
    return ToolCall(id=call_id, function={"name": "read_file", "arguments": {"path": path}})


@pytest.mark.anyio
@pytest.mark.parametrize(("value", "seconds"), [(None, 60.0), ("600", 600.0)])
async def test_a_request_waits_as_long_as_configured(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, value: str | None, seconds: float
) -> None:
    if value:
        monkeypatch.setenv("LLM_TIMEOUT_S", value)
    await _provider(**GATEWAY).generate(MSGS)

    assert server.requests[0].extensions["timeout"]["read"] == seconds


@pytest.mark.anyio
async def test_parallel_tool_round_trip_is_sent_in_an_order_the_api_accepts(
    server: FakeServer,
) -> None:
    server.content = json.dumps(
        _message(
            {"type": "text", "text": "reading"},
            {"type": "tool_use", "id": "a", "name": "read_file", "input": {"path": "x"}},
            {"type": "tool_use", "id": "b", "name": "read_file", "input": {"path": "y"}},
            stop_reason="tool_use",
        )
    ).encode()
    provider = _provider(**ANTHROPIC)
    history = [
        Message(role="system", content="be terse"),
        Message(role="user", content="read both"),
    ]

    reply = await provider.generate(history, tools=[TOOL])

    assert str(server.requests[0].url) == "https://api.anthropic.com/v1/messages"
    assert reply.finish_reason == "tool_calls"
    assert reply.tool_calls == [_call("a", "x"), _call("b", "y")]
    assert reply.usage.prompt_tokens == 17  # cache tokens count as input

    history += [
        Message(role="assistant", content="", tool_calls=reply.tool_calls),
        Message(role="tool", content="X", tool_call_id="a"),
        Message(role="tool", content="Y", tool_call_id="b"),
        Message(role="system", content="now answer"),
        Message(role="user", content="go on"),
    ]
    await provider.generate(history, tools=[TOOL])

    assert server.body["system"] == "be terse\n\nnow answer"
    assert server.body["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "read both"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "a", "name": "read_file", "input": {"path": "x"}},
                {"type": "tool_use", "id": "b", "name": "read_file", "input": {"path": "y"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": "X"},
                {"type": "tool_result", "tool_use_id": "b", "content": "Y"},
                {"type": "text", "text": "go on"},
            ],
        },
    ]
    assert server.body["tools"] == [
        {
            "name": "read_file",
            "description": "Read a file",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
        }
    ]


@pytest.mark.anyio
async def test_history_ending_in_an_assistant_turn_is_not_sent_as_a_prefill(
    server: FakeServer,
) -> None:
    await _provider(**ANTHROPIC).generate(
        [
            *MSGS,
            Message(role="assistant", content="done?"),
            Message(role="system", content="create the missing file"),
        ]
    )

    assert server.body["messages"][-1]["role"] == "user"


@pytest.mark.anyio
async def test_tool_history_without_tools_still_declares_them_and_forbids_calls(
    server: FakeServer,
) -> None:
    await _provider(**ANTHROPIC).generate(
        [
            *MSGS,
            Message(role="assistant", tool_calls=[_call("a", "x")]),
            Message(role="tool", content="X", tool_call_id="a"),
        ]
    )

    assert [tool["name"] for tool in server.body["tools"]] == ["read_file"]
    assert server.body["tool_choice"] == {"type": "none"}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("choice", "expected"),
    [
        ("auto", {"type": "auto"}),
        ("required", {"type": "any"}),
        ("none", {"type": "none"}),
        (
            {"type": "function", "function": {"name": "read_file"}},
            {"type": "tool", "name": "read_file"},
        ),
    ],
)
async def test_tool_choice_is_converted(
    server: FakeServer, choice: Any, expected: dict[str, str]
) -> None:
    await _provider(**ANTHROPIC).generate(MSGS, tools=[TOOL], tool_choice=choice)

    assert server.body["tool_choice"] == expected


def _stream_events(*, complete: bool = True) -> list[dict[str, Any]]:
    start = {**_message(), "content": [], "stop_reason": None}
    events: list[dict[str, Any]] = [
        {"type": "message_start", "message": start},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
        {"type": "content_block_stop", "index": 0},
    ]
    for index, (call_id, fragments) in enumerate(
        [("a", ['{"pa', 'th": "x"}']), ("b", ['{"path":', ' "y"}'])], start=1
    ):
        block = {"type": "tool_use", "id": call_id, "name": "read_file", "input": {}}
        events.append({"type": "content_block_start", "index": index, "content_block": block})
        events += [
            {
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": "input_json_delta", "partial_json": fragment},
            }
            for fragment in fragments
        ]
        events.append({"type": "content_block_stop", "index": index})
    if complete:
        events += [
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": {"output_tokens": 9},
            },
            {"type": "message_stop"},
        ]
    return events


@pytest.mark.anyio
async def test_streamed_tool_input_is_assembled_from_fragments(server: FakeServer) -> None:
    server.events(*_stream_events())

    events = [e async for e in _provider(**ANTHROPIC).generate_stream(MSGS, tools=[TOOL])]

    end = events[-1]
    assert isinstance(end, StreamEnd)
    assert end.response.content == "ok"
    assert end.response.tool_calls == [_call("a", "x"), _call("b", "y")]
    assert end.response.finish_reason == "tool_calls"
    assert (end.response.usage.prompt_tokens, end.response.usage.completion_tokens) == (17, 9)
    # Fragment indexes number the tool calls, not the content blocks.
    deltas = [e for e in events if isinstance(e, ToolCallDelta)]
    assert [d.index for d in deltas] == [0, 0, 0, 1, 1, 1]


@pytest.mark.anyio
async def test_stream_cut_short_is_an_error_not_a_reply(server: FakeServer) -> None:
    server.events(*_stream_events(complete=False))

    with pytest.raises(NetworkError):
        _ = [e async for e in _provider(**ANTHROPIC).generate_stream(MSGS)]


@pytest.mark.anyio
async def test_connection_dropped_mid_stream_is_a_network_error(server: FakeServer) -> None:
    server.drop_after(*_stream_events(complete=False))

    received: list[Any] = []
    with pytest.raises(NetworkError):
        async for event in _provider(**ANTHROPIC).generate_stream(MSGS):
            received.append(event)

    assert received  # it failed while the reply was being read, not before


@pytest.mark.anyio
async def test_gateway_redirect_is_not_followed_with_the_credential(server: FakeServer) -> None:
    server.status = 307
    server.headers = {"location": "http://elsewhere.test/v1/messages"}

    with pytest.raises(AIError):
        await _provider(**GATEWAY).generate(MSGS)

    assert [r.url.host for r in server.requests] == ["gateway.test"]


@pytest.mark.anyio
async def test_model_without_tools_is_refused_before_any_request(server: FakeServer) -> None:
    provider = _provider(**ANTHROPIC, llm_supports_tools=False)

    with pytest.raises(CapabilityError, match="some-claude"):
        await provider.generate(MSGS, tools=[TOOL])

    assert server.requests == []


@pytest.mark.anyio
async def test_overload_reported_inside_a_stream_is_a_rate_limit(server: FakeServer) -> None:
    server.events({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})

    with pytest.raises(RateLimitError):
        _ = [e async for e in _provider(**ANTHROPIC).generate_stream(MSGS)]


@pytest.mark.anyio
async def test_overloaded_status_is_a_rate_limit(server: FakeServer) -> None:
    server.status = 529

    with pytest.raises(RateLimitError):
        await _provider(**ANTHROPIC).generate(MSGS)


@pytest.mark.anyio
async def test_gateway_gets_its_credential_and_no_key_from_the_environment(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-host-secret")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "host-token")

    await _provider(**GATEWAY).generate(MSGS)

    request = server.requests[0]
    assert str(request.url) == "http://gateway.test/v1/messages"
    assert request.headers["x-agentledger-credential"] == "ledger-secret"
    sent = str(dict(request.headers))
    assert "sk-ant-host-secret" not in sent
    assert "host-token" not in sent
