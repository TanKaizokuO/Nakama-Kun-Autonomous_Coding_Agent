"""What the configuration layer knows about each provider."""

from dataclasses import dataclass
from typing import Literal

from nakama_kun.ai.config import AISettings
from nakama_kun.ai.exceptions import ConfigurationError


@dataclass(frozen=True)
class ProviderPreset:
    """What differs between two providers."""

    base_url: str | None
    requires_key: bool
    default_model: str | None = None
    # Header carrying the gateway credential; only gateways set it.
    credential_header: str | None = None
    output_cap_param: str = "max_tokens"
    # API the provider speaks, which picks the backend.
    wire: Literal["openai", "anthropic"] = "openai"


OPENROUTER = "openrouter"
OPENAI = "openai"
DEFAULT_PROVIDER = OPENROUTER

PRESETS: dict[str, ProviderPreset] = {
    OPENROUTER: ProviderPreset(
        "https://openrouter.ai/api/v1", requires_key=True, default_model="openai/gpt-5"
    ),
    # OpenAI's reasoning models reject the older ``max_tokens``.
    OPENAI: ProviderPreset(
        "https://api.openai.com/v1",
        requires_key=True,
        output_cap_param="max_completion_tokens",
    ),
    "anthropic": ProviderPreset(
        "https://api.anthropic.com", requires_key=True, wire="anthropic"
    ),
    # Google's OpenAI-compatible endpoint, so a gateway can sit in front of it.
    "gemini": ProviderPreset(
        "https://generativelanguage.googleapis.com/v1beta/openai/", requires_key=True
    ),
    "ollama": ProviderPreset("http://localhost:11434/v1", requires_key=False),
    "vllm": ProviderPreset("http://localhost:8000/v1", requires_key=False),
    "lmstudio": ProviderPreset("http://localhost:1234/v1", requires_key=False),
    "agentledger": ProviderPreset(
        None, requires_key=False, credential_header="x-agentledger-credential"
    ),
    "agentledger-anthropic": ProviderPreset(
        None,
        requires_key=False,
        credential_header="x-agentledger-credential",
        wire="anthropic",
    ),
}


def get_preset(provider: str) -> ProviderPreset:
    """Preset for *provider*; raises ConfigurationError for an unknown name."""
    preset = PRESETS.get(provider)
    if preset is None:
        raise ConfigurationError(
            f"Unknown LLM provider '{provider}'. "
            f"Set LLM_PROVIDER to one of: {', '.join(PRESETS)}."
        )
    return preset


def gateway_headers(settings: AISettings) -> dict[str, str]:
    """Credential header for a gateway provider; empty for every other provider."""
    header = get_preset(settings.llm_provider).credential_header
    if header is None:
        return {}
    credential = settings.agentledger_credential
    if not credential or not credential.get_secret_value():
        raise ConfigurationError(
            f"Provider '{settings.llm_provider}' needs a gateway credential. "
            "Set AGENTLEDGER_CREDENTIAL."
        )
    return {header: credential.get_secret_value()}
