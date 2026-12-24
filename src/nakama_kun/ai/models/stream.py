"""What ``LLMProvider.generate_stream`` yields.

Text and tool-call fragments arrive as they are generated; exactly one
:class:`StreamEnd`, carrying the assembled reply, comes last.
"""

from pydantic import BaseModel

from nakama_kun.ai.models.response import AIResponse


class TextDelta(BaseModel):
    """A piece of reply text."""

    text: str


class ToolCallDelta(BaseModel):
    """A fragment of one tool call; fragments with the same index belong together."""

    index: int
    id: str | None = None
    name: str | None = None
    arguments: str = ""  # raw JSON fragment


class StreamEnd(BaseModel):
    """The complete reply: full text, assembled tool calls, usage and latency."""

    response: AIResponse


StreamEvent = TextDelta | ToolCallDelta | StreamEnd
