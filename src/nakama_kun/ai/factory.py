"""Builds the LLM provider selected by the configuration."""

from nakama_kun.ai.config import AISettings
from nakama_kun.ai.interfaces import LLMProvider
from nakama_kun.ai.providers.anthropic import AnthropicProvider
from nakama_kun.ai.providers.openai_compatible import OpenAICompatibleProvider
from nakama_kun.ai.providers.presets import check_gateway_settings, get_preset


def create_provider(settings: AISettings) -> LLMProvider:
    """
    Return the provider for ``settings.llm_provider``.

    Raises:
        ConfigurationError: The provider is unknown, or its model, base URL or
            gateway credential (static, or an issuer for one) is missing.
            A missing API key is only reported on first use.
    """
    # Resolve everything that can be misconfigured now, so it fails at startup.
    check_gateway_settings(settings)
    _ = (settings.model, settings.base_url)
    if get_preset(settings.llm_provider).wire == "anthropic":
        return AnthropicProvider(settings)
    return OpenAICompatibleProvider(settings)
