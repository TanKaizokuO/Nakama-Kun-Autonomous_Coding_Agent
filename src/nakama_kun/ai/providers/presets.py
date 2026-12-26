"""What the configuration layer knows about each provider."""

import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from typing import Any, Literal

from nakama_kun.ai.config import AISettings
from nakama_kun.ai.exceptions import ConfigurationError, GatewayRefusedError
from nakama_kun.ai.task_credential import (
    CredentialIssuerSettings,
    current_task_credential,
)
from nakama_kun.ai.task_label import current_task_label
from nakama_kun.secret_file import resolve_secret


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
CREDENTIAL_HEADER = "x-agentledger-credential"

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
        None, requires_key=False, credential_header=CREDENTIAL_HEADER
    ),
    "agentledger-anthropic": ProviderPreset(
        None,
        requires_key=False,
        credential_header=CREDENTIAL_HEADER,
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


# The text of a reply that AgentLedger puts in place of one with a refused tool call.
_REFUSED_CALL = re.compile(
    r"Tool call blocked: "
    r"((?:denied|held for approval) by (?:tool policy|credential scope): .+)",
    re.DOTALL,
)
# End of the reason when the agent was stopped, or its credential revoked, while a
# call waited for an approval.
_ACCESS_LOST = "; the agent has lost its access"


def get_preset(provider: str) -> ProviderPreset:
    """Preset for *provider*; raises ConfigurationError for an unknown name."""
    preset = PRESETS.get(provider)
    if preset is None:
        raise ConfigurationError(
            f"Unknown LLM provider '{provider}'. "
            f"Set LLM_PROVIDER to one of: {', '.join(PRESETS)}."
        )
    return preset


def refusal_from_body(status: int, text: str) -> GatewayRefusedError | None:
    """The gateway's refusal in an HTTP error answer, or None for any other error."""
    try:
        body = json.loads(text)
    except ValueError:
        return None
    code = body.get("error") if isinstance(body, dict) else None
    if not isinstance(code, str):
        return None
    message = _GATEWAY_REFUSALS.get((status, code))
    if code == "unauthorized" and message and current_task_credential() is not None:
        message = (
            "The credential of this task has expired or was revoked. "
            "Start the task again to get a new one"
        )
    return GatewayRefusedError(code, message) if message else None


def gateway_refusal(
    settings: AISettings, status: int, text: str
) -> GatewayRefusedError | None:
    """The gateway's own refusal of this agent, or None for any other error.

    A provider error relayed by the gateway has an object in ``error``, never
    one of these codes.
    """
    if get_preset(settings.llm_provider).credential_header is None:
        return None
    return refusal_from_body(status, text)


def _replacement_text(reply: dict[str, Any]) -> object:
    """The text of a reply that has exactly the fields of a gateway replacement."""
    reply = {key: value for key, value in reply.items() if key != "usage"}
    if "choices" in reply:
        if reply.keys() != {"id", "object", "created", "model", "choices"}:
            return None
        choices = reply["choices"]
        text = choices[0]["message"].get("content") if choices else None
        message = {"role": "assistant", "content": text, "refusal": None}
        expected: dict[str, Any] = {
            "index": 0, "message": message, "logprobs": None, "finish_reason": "stop",
        }
        return text if choices == [expected] else None
    content = reply.get("content")
    text = content[0].get("text") if content else None
    expected = {
        "id": reply.get("id"),
        "type": "message",
        "role": "assistant",
        "model": reply.get("model"),
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
    }
    return text if reply == expected else None


def refused_call(settings: AISettings, reply: Any) -> str | None:
    """The gateway's reason if it replaced this reply because of a refused tool call.

    ``reply`` is the SDK's reply object. The gateway marks such a reply only by its
    form, so all of it must match: the exact fields of the body and the fixed start
    of the text. A model that copies both gains nothing: its reply still runs no
    tool, and refusals are counted.

    Raises:
        GatewayRefusedError: The agent itself lost its access; no later call can work.
    """
    if get_preset(settings.llm_provider).credential_header is None:
        return None
    text = _replacement_text(reply.to_dict(mode="json", warnings=False))
    match = _REFUSED_CALL.fullmatch(text) if isinstance(text, str) else None
    if match is None:
        return None
    if match[1].endswith(_ACCESS_LOST):
        raise GatewayRefusedError(
            "access_lost",
            "The gateway blocks this agent: it was stopped, or its credential expired or "
            "was revoked, while a tool call waited for an approval",
        )
    return match[1]


def check_gateway_settings(settings: AISettings) -> None:
    """Report at startup what would make every gateway call fail.

    Raises:
        ConfigurationError: A gateway provider has neither a static credential nor a
            complete credential issuer configuration.
    """
    if get_preset(settings.llm_provider).credential_header is None:
        return
    issuer = CredentialIssuerSettings()
    if not issuer.enabled:
        gateway_headers(settings)
        return
    try:
        resolve_secret(issuer.token, issuer.token_file, "NAKAMA_CREDENTIAL_ISSUER_TOKEN")
    except ValueError as error:
        raise ConfigurationError(str(error)) from None
    if not settings.user_label_key or not settings.user_label_key.get_secret_value():
        raise ConfigurationError(
            "A credential issuer needs NAKAMA_USER_LABEL_KEY: a user label keyed with "
            "the credential would change with every task."
        )


def _static_credential(settings: AISettings) -> str:
    credential = settings.agentledger_credential
    if not credential or not credential.get_secret_value():
        raise ConfigurationError(
            f"Provider '{settings.llm_provider}' needs a gateway credential. "
            "Set AGENTLEDGER_CREDENTIAL."
        )
    return credential.get_secret_value()


def gateway_headers(settings: AISettings) -> dict[str, str]:
    """Credential header for a gateway provider; empty for every other provider.

    Send it per request, never as a client default: a client outlives a task, and
    with an issuer each task has its own credential. A call outside a task is then
    refused here; it never falls back to the static credential.
    """
    header = get_preset(settings.llm_provider).credential_header
    if header is None:
        return {}
    task = current_task_credential()
    if task is not None:
        return {header: task.credential.get_secret_value()}
    if CredentialIssuerSettings().enabled:
        raise ConfigurationError(
            "This gateway call has no task credential: it was made outside a task."
        )
    return {header: _static_credential(settings)}


def _tool_credential(settings: AISettings) -> str:
    """The credential for MCP requests of the current task.

    The gateway refuses MCP to a credential scoped to models, so the issuer gives
    a task a second credential for it. With an issuer the static credential is
    never used.
    """
    task = current_task_credential()
    if task is not None:
        if task.tool_credential is None:
            raise ConfigurationError(
                "The credential issuer gives no credential for MCP. "
                "Set NAKAMA_ISSUER_MCP=true there."
            )
        return task.tool_credential.get_secret_value()
    if CredentialIssuerSettings().enabled:
        raise ConfigurationError(
            "This tool call has no task credential: it was made outside a task."
        )
    secret = settings.agentledger_credential
    credential = secret.get_secret_value() if secret else ""
    if not credential:
        raise ConfigurationError(
            "Tool calls through the gateway need a credential. Set AGENTLEDGER_CREDENTIAL."
        )
    return credential


def hashed_user(settings: AISettings, user: str, credential: str | None = None) -> str:
    """The user as the gateway sees it.

    Keyed, because chat user ids are short enough to guess: with
    ``NAKAMA_USER_LABEL_KEY``, else with *credential*, by default the one of
    ``gateway_headers``.
    """
    secret = settings.user_label_key
    key = secret.get_secret_value() if secret else ""
    if not key:
        key = credential or next(iter(gateway_headers(settings).values()))
    digest = hmac.new(key.encode(), f"nakama-user:{user}".encode(), hashlib.sha256)
    return digest.hexdigest()[:32]


def _label_headers(settings: AISettings, credential: str) -> dict[str, str]:
    """Labels of the current task; empty outside a task.

    The gateway stores labels unmasked, so the user leaves only as a hash.
    """
    label = current_task_label()
    if label is None:
        return {}
    return {
        "x-agentledger-session": label.task_id,
        "x-agentledger-user": hashed_user(settings, label.user, credential),
    }


def gateway_label_headers(settings: AISettings) -> dict[str, str]:
    """Labels of the current task for a gateway provider; empty for every other.

    Send them per request: a provider outlives a task.
    """
    credentials = gateway_headers(settings)
    return _label_headers(settings, next(iter(credentials.values()))) if credentials else {}


def tool_gateway_headers() -> dict[str, str]:
    """Credential and task labels for one MCP request through the gateway.

    Independent of ``LLM_PROVIDER``. The settings are read on every call, so a
    replaced credential takes effect at once.
    """
    settings = AISettings()
    credential = _tool_credential(settings)
    return {CREDENTIAL_HEADER: credential, **_label_headers(settings, credential)}
