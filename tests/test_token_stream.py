from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from nakama_kun.ai.interfaces import LLMProvider
from nakama_kun.ai.models.message import Message
from nakama_kun.ai.models.response import AIResponse
from nakama_kun.ai.models.stream import StreamEnd, StreamEvent, TextDelta, ToolCallDelta
from nakama_kun.ai.token_stream import complete_text, token_sink


class _FakeProvider(LLMProvider):
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.generate_calls = 0
        self.stream_calls = 0

    async def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
    ) -> AIResponse:
        self.generate_calls += 1
        return AIResponse(model="fake", content="".join(self.tokens))

    async def generate_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
    ) -> AsyncIterator[StreamEvent]:
        self.stream_calls += 1
        for token in self.tokens:
            yield TextDelta(text=token)
        yield ToolCallDelta(index=0, id="c1", name="read", arguments="{}")
        yield StreamEnd(response=AIResponse(model="fake", content="".join(self.tokens)))

    async def verify_connectivity(self) -> bool:
        return True


pytestmark = pytest.mark.anyio

_MESSAGES = [Message(role="user", content="hi")]


async def test_complete_text_without_sink_uses_plain_generate() -> None:
    provider = _FakeProvider(["Hello", " world"])

    text = await complete_text(provider, _MESSAGES)

    assert text == "Hello world"
    assert provider.generate_calls == 1
    assert provider.stream_calls == 0


async def test_complete_text_streams_each_token_to_the_active_sink() -> None:
    provider = _FakeProvider(["Hel", "lo"])
    seen: list[str] = []

    async def sink(token: str) -> None:
        seen.append(token)

    with token_sink(sink):
        text = await complete_text(provider, _MESSAGES)

    assert text == "Hello"
    assert seen == ["Hel", "lo"]
    assert provider.stream_calls == 1
    assert provider.generate_calls == 0


async def test_sink_is_removed_when_its_scope_ends() -> None:
    provider = _FakeProvider(["ok"])

    async def sink(token: str) -> None:
        raise AssertionError("sink must not run outside its scope")

    with token_sink(sink):
        pass

    assert await complete_text(provider, _MESSAGES) == "ok"
    assert provider.stream_calls == 0
