"""Provider selection from config (issue #20).

Offline: the real SDK client runs against a fake httpx transport, so these
tests see exactly the URL, headers and body that would leave the machine.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from nakama_kun.ai.config import AISettings
from nakama_kun.ai.exceptions import (
    AIError,
    APIKeyNotFoundError,
    ConfigurationError,
    NetworkError,
)
from nakama_kun.ai.factory import create_provider
from nakama_kun.ai.models.message import Message
from nakama_kun.ai.models.stream import StreamEnd, TextDelta
from nakama_kun.orchestration.budget import (
    BudgetedProvider,
    TaskBudget,
    task_budget_scope,
)
from nakama_kun.utils.telemetry import TelemetryCollector

MSGS = [Message(role="user", content="hi")]
CREDENTIAL_HEADER = "x-agentledger-credential"
GATEWAY = {
    "llm_provider": "agentledger",
    "llm_base_url": "http://gateway.test/v1",
    "llm_model": "some-model",
    "agentledger_credential": "ledger-secret",
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_TIMEOUT_S",
        "AGENTLEDGER_CREDENTIAL",
        "GATEWAY_CREDENTIAL",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


class FakeServer:
    """Records every outgoing request and answers with one canned response."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.status = 200
        self.headers: dict[str, str] = {}
        self.content = json.dumps(
            {
                "id": "c",
                "object": "chat.completion",
                "created": 0,
                "model": "served-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
            }
        ).encode()

    def stream(self, *texts: str, usage: dict[str, int] | None = None) -> None:
        """A text reply from a server that sends ``[DONE]`` but no finish reason."""
        self.stream_deltas(*({"content": t} for t in texts), usage=usage)

    def stream_deltas(
        self,
        *deltas: dict[str, Any],
        finish_reason: str | None = None,
        usage: dict[str, int] | None = None,
        done: bool = True,
    ) -> None:
        base = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m"}
        chunks: list[dict[str, Any]] = [
            {**base, "choices": [{"index": 0, "delta": d, "finish_reason": None}]}
            for d in deltas
        ]
        if finish_reason:
            chunks.append(
                {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]}
            )
        if usage:
            chunks.append({**base, "choices": [], "usage": usage})
        events = [f"data: {json.dumps(c)}\n\n" for c in chunks]
        if done:
            events.append("data: [DONE]\n\n")
        self.headers = {"content-type": "text/event-stream"}
        self.content = "".join(events).encode()

    @property
    def body(self) -> dict[str, Any]:
        payload: dict[str, Any] = json.loads(self.requests[-1].content)
        return payload


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> FakeServer:
    fake = FakeServer()

    async def handle(transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        fake.requests.append(request)
        headers = {"content-type": "application/json", **fake.headers}
        return httpx.Response(fake.status, headers=headers, content=fake.content)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    return fake


def _settings(**values: Any) -> AISettings:
    return AISettings(_env_file=None, **values)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("values", "url", "model"),
    [
        ({"llm_api_key": "k"}, "https://openrouter.ai/api/v1", "openai/gpt-5"),
        (
            {"llm_provider": "openai", "llm_api_key": "k", "llm_model": "gpt5"},
            "https://api.openai.com/v1",
            "gpt-5",
        ),
        ({"llm_provider": "ollama", "llm_model": "claude"}, "http://localhost:11434/v1", "claude"),
        ({"llm_provider": "vllm", "llm_model": "gpt5"}, "http://localhost:8000/v1", "gpt5"),
        ({"llm_provider": "lmstudio", "llm_model": "m"}, "http://localhost:1234/v1", "m"),
        (GATEWAY, "http://gateway.test/v1", "some-model"),
    ],
)
async def test_each_provider_calls_its_url_with_its_model(
    server: FakeServer, values: dict[str, Any], url: str, model: str
) -> None:
    response = await create_provider(_settings(**values)).generate(MSGS)

    assert response.content == "ok"
    assert str(server.requests[0].url) == f"{url}/chat/completions"
    assert server.body["model"] == model


@pytest.mark.anyio
@pytest.mark.parametrize(("value", "seconds"), [(None, 60.0), ("600", 600.0)])
async def test_a_request_waits_as_long_as_configured(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, value: str | None, seconds: float
) -> None:
    if value:
        monkeypatch.setenv("LLM_TIMEOUT_S", value)
    await create_provider(_settings(**GATEWAY)).generate(MSGS)

    assert server.requests[0].extensions["timeout"]["read"] == seconds


@pytest.mark.parametrize("value", ["0", "-1", "inf", "nan", "soon"])
def test_an_unusable_timeout_is_refused(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("LLM_TIMEOUT_S", value)
    with pytest.raises(ValueError, match="LLM_TIMEOUT_S"):
        _settings()


@pytest.mark.anyio
async def test_environment_variables_configure_the_gateway(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "AgentLedger")
    monkeypatch.setenv("LLM_BASE_URL", "http://gateway.test/v1")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    monkeypatch.setenv("AGENTLEDGER_CREDENTIAL", "ledger-secret")

    await create_provider(_settings()).generate(MSGS)

    request = server.requests[0]
    assert request.url.host == "gateway.test"
    assert request.headers[CREDENTIAL_HEADER] == "ledger-secret"
    assert server.body["model"] == "some-model"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "values",
    [
        {"llm_api_key": "k"},
        {"llm_provider": "openai", "llm_api_key": "k", "llm_model": "m"},
        {"llm_provider": "ollama", "llm_model": "m"},
    ],
)
async def test_agentledger_credential_never_reaches_another_provider(
    server: FakeServer, values: dict[str, Any]
) -> None:
    provider = create_provider(_settings(agentledger_credential="ledger-secret", **values))
    await provider.generate(MSGS)

    assert CREDENTIAL_HEADER not in server.requests[0].headers
    assert "ledger-secret" not in str(server.requests[0].headers)


@pytest.mark.anyio
async def test_gateway_redirect_is_not_followed_with_the_credential(server: FakeServer) -> None:
    server.status = 307
    server.headers = {"location": "http://elsewhere.test/v1/chat/completions"}

    with pytest.raises(AIError):
        await create_provider(_settings(**GATEWAY)).generate(MSGS)

    assert [r.url.host for r in server.requests] == ["gateway.test"]


@pytest.mark.anyio
async def test_keyless_provider_does_not_borrow_the_openai_key(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-host-secret")

    await create_provider(_settings(llm_provider="ollama", llm_model="m")).generate(MSGS)

    assert "sk-host-secret" not in str(server.requests[0].headers)


@pytest.mark.parametrize(
    ("values", "variable"),
    [
        ({"llm_provider": "nope"}, "LLM_PROVIDER"),
        ({"llm_provider": "openai", "llm_api_key": "k"}, "LLM_MODEL"),
        ({**GATEWAY, "llm_base_url": None}, "LLM_BASE_URL"),
        ({**GATEWAY, "agentledger_credential": None}, "AGENTLEDGER_CREDENTIAL"),
    ],
)
def test_incomplete_configuration_names_the_variable_to_set(
    values: dict[str, Any], variable: str
) -> None:
    with pytest.raises(ConfigurationError, match=variable):
        create_provider(_settings(**values))


@pytest.mark.anyio
async def test_missing_key_is_reported_on_first_use_without_a_request(server: FakeServer) -> None:
    provider = create_provider(_settings(llm_provider="openai", llm_model="m"))

    with pytest.raises(APIKeyNotFoundError, match="openai.*LLM_API_KEY"):
        await provider.generate(MSGS)

    assert server.requests == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        ({"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}, (11, 7)),
        (None, (0, 2)),  # server sends no usage: fall back to the chunk count
    ],
)
async def test_streaming_records_reported_usage(
    server: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    usage: dict[str, int] | None,
    expected: tuple[int, int],
) -> None:
    events: list[Any] = []
    monkeypatch.setattr(TelemetryCollector, "emit", lambda self, event: events.append(event))
    server.stream("Hel", "lo", usage=usage)
    provider = create_provider(_settings(llm_provider="vllm", llm_model="m"))

    *deltas, end = [event async for event in provider.generate_stream(MSGS)]

    assert deltas == [TextDelta(text="Hel"), TextDelta(text="lo")]
    assert isinstance(end, StreamEnd)
    assert end.response.content == "Hello"
    assert end.response.usage_known is (usage is not None)
    assert server.body["stream_options"] == {"include_usage": True}
    (event,) = events
    assert event.provider == "vllm"
    assert (event.input_tokens, event.output_tokens) == expected


def _fragment(index: int, arguments: str, **first: str) -> dict[str, Any]:
    """One streamed tool-call delta; ``id`` and ``name`` only where given."""
    call: dict[str, Any] = {"index": index, "function": {"arguments": arguments}}
    if "id" in first:
        call["id"] = first["id"]
    if "name" in first:
        call["function"]["name"] = first["name"]
    return {"tool_calls": [call]}


@pytest.mark.anyio
async def test_streamed_parallel_tool_calls_are_assembled_by_index(server: FakeServer) -> None:
    server.stream_deltas(
        _fragment(0, "", id="a", name="read"),
        _fragment(1, '{"path": ', id="b", name="write"),
        _fragment(0, '{"path": "x'),
        _fragment(1, '"y"}'),
        _fragment(0, '.py"}'),
        finish_reason="tool_calls",
    )
    provider = create_provider(_settings(llm_provider="vllm", llm_model="m"))

    *_, end = [event async for event in provider.generate_stream(MSGS)]

    assert isinstance(end, StreamEnd)
    assert end.response.finish_reason == "tool_calls"
    assert [(c.id, c.function) for c in end.response.tool_calls or []] == [
        ("a", {"name": "read", "arguments": {"path": "x.py"}}),
        ("b", {"name": "write", "arguments": {"path": "y"}}),
    ]


@pytest.mark.anyio
async def test_streamed_tool_calls_without_ids_get_distinct_ones(server: FakeServer) -> None:
    server.stream_deltas(
        _fragment(0, '{"n": 1}', name="read"),  # whole call in one chunk
        _fragment(1, '{"n": 2}', name="read"),
        finish_reason="tool_calls",
    )
    provider = create_provider(_settings(llm_provider="ollama", llm_model="m"))

    *_, end = [event async for event in provider.generate_stream(MSGS)]

    assert isinstance(end, StreamEnd)
    first, second = end.response.tool_calls or []
    assert first.id and second.id and first.id != second.id
    assert (first.function["arguments"], second.function["arguments"]) == ({"n": 1}, {"n": 2})


@pytest.mark.anyio
async def test_cut_off_stream_is_an_error_not_a_reply(server: FakeServer) -> None:
    server.stream_deltas({"content": "half an ans"}, done=False)
    provider = create_provider(_settings(llm_provider="vllm", llm_model="m"))
    events: list[Any] = []

    with pytest.raises(NetworkError):
        async for event in provider.generate_stream(MSGS):
            events.append(event)

    assert events == [TextDelta(text="half an ans")]


@pytest.mark.anyio
async def test_openai_output_cap_uses_the_parameter_its_reasoning_models_accept(
    server: FakeServer,
) -> None:
    provider = create_provider(
        _settings(llm_provider="openai", llm_api_key="k", llm_model="gpt5")
    )
    budget = TaskBudget(max_output_tokens_per_call=77)

    with task_budget_scope(budget):
        await BudgetedProvider(provider, budget).generate(MSGS)

    assert server.body["max_completion_tokens"] == 77
    assert "max_tokens" not in server.body
