"""Model registry for nakama_kun AI integrations."""

from nakama_kun.ai.providers.openai_compatible import OPENAI, OPENROUTER

# Friendly names per provider. Model ids differ between providers, so an alias
# never applies outside the provider that lists it.
MODEL_ALIASES: dict[str, dict[str, str]] = {
    OPENROUTER: {
        "gpt-5": "openai/gpt-5",
        "gpt-5-mini": "openai/gpt-5-mini",
        "claude-opus": "anthropic/claude-opus-4.1",
        "claude-sonnet": "anthropic/claude-sonnet-4",
        "gemini-pro": "google/gemini-2.5-pro",
        "deepseek-r1": "deepseek/deepseek-r1",
        "deepseek-chat": "deepseek/deepseek-chat",
        "llama-maverick": "meta-llama/llama-4-maverick",
        # user specified short keys
        "gpt5": "openai/gpt-5",
        "claude": "anthropic/claude-sonnet-4",
        "opus": "anthropic/claude-opus-4.1",
        "gemini": "google/gemini-2.5-pro",
        "r1": "deepseek/deepseek-r1",
    },
    OPENAI: {
        "gpt5": "gpt-5",
    },
}


def get_model_identifier(provider: str, name: str) -> str:
    """
    Resolve a friendly model name to the identifier *provider* expects.

    A name with no alias for that provider is returned as-is, allowing direct
    usage of any model identifier.
    """
    return MODEL_ALIASES.get(provider, {}).get(name.lower(), name)
