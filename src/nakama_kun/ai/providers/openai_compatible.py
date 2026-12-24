"""Backend for every provider that speaks the OpenAI chat completions API."""

import contextlib
import json
import time
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from typing import Any

import openai
from openai import AsyncOpenAI, DefaultAsyncHttpxClient
from openai.types import CompletionUsage

from nakama_kun.ai.config import AISettings
from nakama_kun.ai.exceptions import (
    AIError,
    APIKeyNotFoundError,
    ConfigurationError,
    InvalidModelError,
    NetworkError,
    RateLimitError,
)
from nakama_kun.ai.interfaces import LLMProvider
from nakama_kun.ai.models.message import Message, ToolCall
from nakama_kun.ai.models.response import AIResponse, TokenUsage


@dataclass(frozen=True)
class ProviderPreset:
    """What differs between two OpenAI-compatible providers."""

    base_url: str | None
    requires_key: bool
    default_model: str | None = None
    # Header carrying the gateway credential; only gateways set it.
    credential_header: str | None = None
    output_cap_param: str = "max_tokens"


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
    "ollama": ProviderPreset("http://localhost:11434/v1", requires_key=False),
    "vllm": ProviderPreset("http://localhost:8000/v1", requires_key=False),
    "lmstudio": ProviderPreset("http://localhost:1234/v1", requires_key=False),
    "agentledger": ProviderPreset(
        None, requires_key=False, credential_header="x-agentledger-credential"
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


def to_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert internal Message models to the OpenAI payload dict format."""
    payload = []
    for msg in messages:
        item: dict[str, Any] = {"role": msg.role}
        if msg.content is not None:
            item["content"] = msg.content
        if msg.name is not None:
            item["name"] = msg.name
        if msg.tool_call_id is not None:
            item["tool_call_id"] = msg.tool_call_id
        if msg.tool_calls is not None:
            item["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function["name"],
                        "arguments": (
                            json.dumps(tc.function["arguments"])
                            if isinstance(tc.function["arguments"], dict)
                            else tc.function["arguments"]
                        ),
                    },
                }
                for tc in msg.tool_calls
            ]
        payload.append(item)
    return payload


def _output_cap() -> int | None:
    """Output-token cap reserved by the active task budget, if any."""
    from nakama_kun.orchestration.budget import current_output_cap

    return current_output_cap()


class OpenAICompatibleProvider(LLMProvider):
    """LLM provider for OpenAI-compatible APIs using the AsyncOpenAI SDK client."""

    def __init__(self, settings: AISettings) -> None:
        self.settings = settings
        self._client: AsyncOpenAI | None = None

    @property
    def client(self) -> AsyncOpenAI:
        """Lazily initialize and return the AsyncOpenAI client."""
        if self._client is None:
            provider = self.settings.llm_provider
            preset = get_preset(provider)
            secret = self.settings.llm_api_key
            key = secret.get_secret_value() if secret else ""
            if not key and preset.requires_key:
                raise APIKeyNotFoundError(
                    f"No API key for provider '{provider}'. Set LLM_API_KEY."
                )

            headers = gateway_headers(self.settings)
            # httpx keeps custom headers across redirects, so following one
            # could hand the gateway credential to another host.
            http_client = (
                DefaultAsyncHttpxClient(follow_redirects=False) if headers else None
            )
            self._client = AsyncOpenAI(
                # Given no key the SDK reads OPENAI_API_KEY and would send it here.
                api_key=key or "not-needed",
                base_url=self.settings.base_url,
                timeout=60.0,
                default_headers=headers,
                http_client=http_client,
            )
        return self._client

    @contextlib.contextmanager
    def _mapped_errors(self) -> Iterator[None]:
        """Translate SDK failures into the application's AI exceptions."""
        provider = self.settings.llm_provider
        try:
            yield
        except AIError:
            raise
        except openai.AuthenticationError as e:
            variable = (
                "AGENTLEDGER_CREDENTIAL"
                if get_preset(provider).credential_header
                else "LLM_API_KEY"
            )
            raise APIKeyNotFoundError(
                f"Provider '{provider}' rejected the credentials. Check {variable}."
            ) from e
        except openai.RateLimitError as e:
            raise RateLimitError(
                f"Rate limit exceeded on provider '{provider}'. Try again later."
            ) from e
        except openai.APIConnectionError as e:
            raise NetworkError(f"Unable to reach provider '{provider}'.") from e
        except openai.NotFoundError as e:
            raise InvalidModelError(
                f"Configured model unavailable on provider '{provider}'."
            ) from e
        except openai.APIStatusError as e:
            raise AIError(f"{provider} API status error: {e.message}") from e
        except Exception as e:
            raise AIError(f"Unexpected {provider} error: {e}") from e

    def _request_kwargs(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None,
        tool_choice: Any | None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.settings.model,
            "messages": to_openai_messages(messages),
        }
        # Never generate past what the task budget reserved for this call.
        cap = _output_cap()
        if cap is not None:
            kwargs[get_preset(self.settings.llm_provider).output_cap_param] = cap
        if tools:
            kwargs["tools"] = tools
        if tool_choice:
            kwargs["tool_choice"] = tool_choice
        return kwargs

    def _emit_completed(
        self,
        *,
        model: str,
        input_tokens: int,
        output_tokens: int,
        first_token_latency: float | None,
        total_latency: float,
    ) -> None:
        """Emit the LLMCompleted telemetry event; telemetry never fails a call."""
        try:
            from nakama_kun.utils.telemetry import TelemetryCollector
            from nakama_kun.utils.telemetry_events import LLMCompleted

            TelemetryCollector.get_instance().emit(LLMCompleted(
                provider=self.settings.llm_provider,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                first_token_latency_s=first_token_latency,
                generation_latency_s=total_latency - (first_token_latency or 0),
                total_latency_s=total_latency,
            ))
        except Exception:
            pass

    async def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
    ) -> AIResponse:
        start_time = time.perf_counter()
        with self._mapped_errors():
            kwargs = self._request_kwargs(messages, tools, tool_choice)
            response = await self.client.chat.completions.create(**kwargs)
            latency = time.perf_counter() - start_time

            prompt_tokens = response.usage.prompt_tokens if response.usage else 0
            completion_tokens = (
                response.usage.completion_tokens if response.usage else 0
            )
            total_tokens = response.usage.total_tokens if response.usage else 0

            # Parse tool calls if present
            internal_tool_calls = None
            choice_msg = response.choices[0].message
            if choice_msg.tool_calls:
                internal_tool_calls = []
                for tc in choice_msg.tool_calls:
                    args = tc.function.arguments
                    if isinstance(args, str):
                        with contextlib.suppress(Exception):
                            args = json.loads(args)
                    internal_tool_calls.append(
                        ToolCall(
                            id=tc.id,
                            type=tc.type,
                            function={"name": tc.function.name, "arguments": args},
                        )
                    )

            self._emit_completed(
                model=response.model or self.settings.model,
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                first_token_latency=None,
                total_latency=latency,
            )

            return AIResponse(
                content=choice_msg.content,
                model=response.model,
                usage=TokenUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                ),
                finish_reason=response.choices[0].finish_reason,
                latency=latency,
                tool_calls=internal_tool_calls,
            )

    async def generate_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
    ) -> AsyncIterator[str]:
        stream_start = time.perf_counter()
        first_token_latency: float | None = None
        chunk_count = 0
        usage: CompletionUsage | None = None
        with self._mapped_errors():
            kwargs = self._request_kwargs(messages, tools, tool_choice)
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}

            stream = await self.client.chat.completions.create(**kwargs)
            model_name = self.settings.model
            async for chunk in stream:
                # The usage chunk arrives last, with no choices.
                if chunk.usage:
                    usage = chunk.usage
                if chunk.choices and chunk.choices[0].delta.content:
                    if first_token_latency is None:
                        first_token_latency = time.perf_counter() - stream_start
                    if chunk.model:
                        model_name = chunk.model
                    chunk_count += 1
                    yield chunk.choices[0].delta.content

            # A server that ignores stream_options leaves only the chunk count.
            self._emit_completed(
                model=model_name,
                input_tokens=usage.prompt_tokens if usage else 0,
                output_tokens=usage.completion_tokens if usage else chunk_count,
                first_token_latency=first_token_latency,
                total_latency=time.perf_counter() - stream_start,
            )

    async def verify_connectivity(self) -> bool:
        with self._mapped_errors():
            cap_param = get_preset(self.settings.llm_provider).output_cap_param
            kwargs: dict[str, Any] = {
                "model": self.settings.model,
                "messages": [{"role": "user", "content": "ping"}],
                cap_param: 1,
            }
            await self.client.chat.completions.create(**kwargs)
            return True
