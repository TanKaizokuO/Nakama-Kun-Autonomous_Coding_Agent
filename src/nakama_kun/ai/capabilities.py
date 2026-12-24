"""What the configured model can do, looked up by provider and model id.

The table only records facts about well-known models. Anything else is assumed
to support tools, so an unlisted model is never refused.
"""

import re
from dataclasses import dataclass, replace
from typing import Any

from nakama_kun.ai.config import AISettings
from nakama_kun.ai.exceptions import AIError


class CapabilityError(AIError):
    """Raised when the configured model cannot do what a request needs."""


@dataclass(frozen=True)
class ModelCapabilities:
    tools: bool = True
    parallel_tools: bool = True
    streamed_tools: bool = True
    context_window: int | None = None
    json_mode: bool = False


UNKNOWN = ModelCapabilities()
_NO_TOOLS = ModelCapabilities(tools=False, parallel_tools=False, streamed_tools=False)

_GPT_4O = ModelCapabilities(context_window=128_000, json_mode=True)
_GPT_41 = ModelCapabilities(context_window=1_047_576, json_mode=True)
_GPT_5 = ModelCapabilities(context_window=400_000, json_mode=True)
_CLAUDE_200K = ModelCapabilities(context_window=200_000)
_GEMINI_1M = ModelCapabilities(context_window=1_048_576, json_mode=True)

# A prefix also covers its dated and "-latest" releases, nothing else: a longer
# name such as "gpt-4o-audio-preview" is a different model.
_PREFIXES: dict[str, dict[str, ModelCapabilities]] = {
    "openai": {
        "gpt-4o": _GPT_4O,
        "gpt-4o-mini": _GPT_4O,
        "gpt-4.1": _GPT_41,
        "gpt-4.1-mini": _GPT_41,
        "gpt-4.1-nano": _GPT_41,
        "gpt-5": _GPT_5,
        "gpt-5-mini": _GPT_5,
        "gpt-5-nano": _GPT_5,
        "o1-mini": replace(_NO_TOOLS, context_window=128_000),
        "o1-preview": replace(_NO_TOOLS, context_window=128_000),
    },
    "anthropic": {
        "claude-3-haiku": _CLAUDE_200K,
        "claude-3-opus": _CLAUDE_200K,
        "claude-3-5-haiku": _CLAUDE_200K,
        "claude-3-5-sonnet": _CLAUDE_200K,
        "claude-3-7-sonnet": _CLAUDE_200K,
        "claude-haiku-4-5": _CLAUDE_200K,
        "claude-opus-4-5": _CLAUDE_200K,
    },
    "gemini": {
        "gemini-2.0-flash": _GEMINI_1M,
        "gemini-2.5-flash": _GEMINI_1M,
        "gemini-2.5-pro": _GEMINI_1M,
    },
}
_RELEASE_SUFFIX = re.compile(r"(-\d{4}-\d{2}-\d{2}|-\d{8}|-\d{3}|-latest)?")

# Ollama families whose library models reject tools. Matched on the whole family
# name, because "llama3.1" and later do support them.
_OLLAMA_NO_TOOLS = frozenset(
    {"codellama", "gemma", "gemma2", "gemma3", "llama2", "llama3", "llava", "phi3"}
)


def get_capabilities(provider: str, model: str) -> ModelCapabilities:
    """Capabilities of *model* on *provider*; ``UNKNOWN`` when not listed."""
    name = model.lower()
    if provider == "ollama":
        return _NO_TOOLS if name.split(":", 1)[0] in _OLLAMA_NO_TOOLS else UNKNOWN
    if provider == "openrouter":
        # Ids are "vendor/model"; Google's models are listed as Gemini's.
        vendor, _, name = name.partition("/")
        provider = "gemini" if vendor == "google" else vendor
    elif provider == "agentledger-anthropic":
        provider = "anthropic"
    for prefix, capabilities in _PREFIXES.get(provider, {}).items():
        if name.startswith(prefix) and _RELEASE_SUFFIX.fullmatch(name[len(prefix) :]):
            return capabilities
    return UNKNOWN


def require_tool_support(
    settings: AISettings, tools: list[dict[str, Any]] | None
) -> None:
    """
    Refuse a request with tools for a model that cannot call them.

    ``LLM_SUPPORTS_TOOLS`` wins over the table.

    Raises:
        CapabilityError: The model is known, or configured, to lack tool calling.
    """
    if not tools:
        return
    supported = settings.llm_supports_tools
    if supported is None:
        supported = get_capabilities(settings.llm_provider, settings.model).tools
    if not supported:
        raise CapabilityError(
            f"Model '{settings.model}' on provider '{settings.llm_provider}' does not "
            "support tool calling. Choose another LLM_MODEL, or set "
            "LLM_SUPPORTS_TOOLS=true if it does."
        )
