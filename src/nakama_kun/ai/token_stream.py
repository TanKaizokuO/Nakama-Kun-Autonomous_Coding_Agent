"""Per-task token sink: lets a UI show model output while it is generated.

A UI installs a sink with :func:`token_sink` around the work it runs. Inside that
scope, :func:`complete_text` streams the model reply through the provider and
forwards each piece of text to the sink, then returns the full text. Outside a scope it is
a plain non-streaming call, so callers without a UI are unaffected.

The sink is a context variable, so it reaches LangGraph nodes and other tasks
created inside the scope, and never leaks into a different request.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar

from nakama_kun.ai.interfaces import LLMProvider
from nakama_kun.ai.models.message import Message
from nakama_kun.ai.models.stream import StreamEnd, TextDelta
from nakama_kun.security.answer_guard import AnswerStream

TokenSink = Callable[[str], Awaitable[None]]

_active_sink: ContextVar[TokenSink | None] = ContextVar(
    "nakama_token_sink", default=None
)


@contextmanager
def token_sink(sink: TokenSink) -> Iterator[None]:
    """Route tokens produced by :func:`complete_text` to ``sink`` for this scope."""
    token = _active_sink.set(sink)
    try:
        yield
    finally:
        _active_sink.reset(token)


async def complete_text(
    provider: LLMProvider, messages: Sequence[Message], *, guard_task: str | None = None
) -> str | None:
    """Return the model reply text, streaming each token to the active sink.

    With *guard_task* (the user's own words, or an empty string) the sink gets only text that passed
    the answer guard, line by line. The returned text is always the model's own; the caller guards it.
    """
    sink = _active_sink.get()
    if sink is None:
        response = await provider.generate(list(messages))
        return response.content

    content: str | None = None
    stream = AnswerStream(guard_task) if guard_task is not None else None
    async for event in provider.generate_stream(list(messages)):
        if isinstance(event, TextDelta):
            shown = stream.feed(event.text) if stream else event.text
            if shown:
                await sink(shown)
        elif isinstance(event, StreamEnd):
            content = event.response.content
    if stream and (rest := stream.finish()[0]):
        await sink(rest)
    return content
