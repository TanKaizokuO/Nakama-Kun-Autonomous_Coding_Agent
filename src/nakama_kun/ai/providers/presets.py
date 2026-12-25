"""What the configuration layer knows about each provider."""

import hashlib
import hmac
import json
from dataclasses import dataclass
from typing import Literal

from nakama_kun.ai.config import AISettings
from nakama_kun.ai.exceptions import ConfigurationError, GatewayRefusedError
from nakama_kun.ai.task_label import current_task_label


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


# AgentLedger refusals that hold for every later call of this agent instance.
_GATEWAY_REFUSALS: dict[tuple[int, str], str] = {
    (401, "unauthorized"): (
        "The gateway did not accept the credential: it is missing, expired or "
        "revoked. Issue a new one and set AGENTLEDGER_CREDENTIAL"
    ),
    (403, "agent_blocked"): (
        "The gateway blocks this agent: an operator stopped it with the kill "
        "switch, or it is retired"
    ),
    (403, "credential_out_of_scope"): (
        "The gateway credential does not cover this provider, model or tool set"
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


def gateway_refusal(
    settings: AISettings, status: int, text: str
) -> GatewayRefusedError | None:
    """The gateway's own refusal of this agent, or None for any other error.

    A provider error relayed by the gateway has an object in ``error``, never
    one of these codes.
    """
    if get_preset(settings.llm_provider).credential_header is None:
        return None
    try:
        body = json.loads(text)
    except ValueError:
        return None
    code = body.get("error") if isinstance(body, dict) else None
    if not isinstance(code, str):
        return None
    message = _GATEWAY_REFUSALS.get((status, code))
    return GatewayRefusedError(code, message) if message else None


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


def gateway_label_headers(settings: AISettings) -> dict[str, str]:
    """Labels of the current task for a gateway provider; empty for every other.

    Send them per request: a provider outlives a task. The gateway stores labels
    unmasked, so the user leaves only as a hash, keyed with the credential
    because chat user ids are short enough to guess.
    """
    label = current_task_label()
    credentials = gateway_headers(settings)
    if label is None or not credentials:
        return {}
    key = next(iter(credentials.values())).encode()
    user = hmac.new(key, f"nakama-user:{label.user}".encode(), hashlib.sha256)
    return {
        "x-agentledger-session": label.task_id,
        "x-agentledger-user": user.hexdigest()[:32],
    }
