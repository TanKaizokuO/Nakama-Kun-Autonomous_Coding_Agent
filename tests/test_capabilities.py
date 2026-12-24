"""A model without tool calling is refused before anything is sent (issue #20)."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from nakama_kun.ai.capabilities import CapabilityError
from nakama_kun.ai.config import AISettings
from nakama_kun.ai.exceptions import AIError
from nakama_kun.ai.factory import create_provider
from nakama_kun.ai.models.message import Message

MSGS = [Message(role="user", content="hi")]
TOOLS = [{"type": "function", "function": {"name": "noop", "parameters": {"type": "object"}}}]


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    monkeypatch.delenv("LLM_SUPPORTS_TOOLS", raising=False)
    seen: list[httpx.Request] = []

    async def handle(transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(400, headers={"x-should-retry": "false"}, content=b"{}")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    return seen


async def _attempt(tools: list[dict[str, Any]] | None, *, stream: bool, **values: Any) -> None:
    provider = create_provider(AISettings(_env_file=None, llm_api_key="k", **values))
    if stream:
        async for _ in provider.generate_stream(MSGS, tools=tools):
            pass
    else:
        await provider.generate(MSGS, tools=tools)


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "values",
    [
        {"llm_provider": "ollama", "llm_model": "gemma3:4b"},
        {"llm_provider": "openai", "llm_model": "o1-mini-2024-09-12"},
        {"llm_provider": "openrouter", "llm_model": "openai/o1-mini"},
        # The Anthropic backend's refusal is in test_anthropic_provider.py.
        {"llm_provider": "vllm", "llm_model": "local-7", "llm_supports_tools": False},
    ],
)
async def test_model_without_tools_is_refused_before_any_request(
    requests: list[httpx.Request], values: dict[str, Any], stream: bool
) -> None:
    with pytest.raises(CapabilityError, match=values["llm_model"]):
        await _attempt(TOOLS, stream=stream, **values)

    assert requests == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("values", "tools"),
    [
        # The override wins over the table.
        ({"llm_provider": "ollama", "llm_model": "gemma3", "llm_supports_tools": True}, TOOLS),
        # A later family that does call tools is not caught by "llama3".
        ({"llm_provider": "ollama", "llm_model": "llama3.1:8b"}, TOOLS),
        # Unlisted models are assumed to work.
        ({"llm_provider": "vllm", "llm_model": "my-finetune"}, TOOLS),
        # No tools asked for, so nothing to refuse.
        ({"llm_provider": "ollama", "llm_model": "gemma3"}, None),
    ],
)
async def test_other_requests_reach_the_provider(
    requests: list[httpx.Request], values: dict[str, Any], tools: list[dict[str, Any]] | None
) -> None:
    # The fake server rejects everything; only reaching it matters here.
    with pytest.raises(AIError) as error:
        await _attempt(tools, stream=False, **values)

    assert not isinstance(error.value, CapabilityError)
    assert len(requests) == 1
