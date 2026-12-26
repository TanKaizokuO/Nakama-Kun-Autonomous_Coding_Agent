"""Backend for every provider that speaks the OpenAI chat completions API."""

import contextlib
import json
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import openai
from openai import AsyncOpenAI, DefaultAsyncHttpxClient
from openai.types import CompletionUsage

from nakama_kun.ai.capabilities import require_tool_support
from nakama_kun.ai.config import AISettings
from nakama_kun.ai.exceptions import (
    AIError,
    APIKeyNotFoundError,
    InvalidModelError,
    NetworkError,
    RateLimitError,
)
from nakama_kun.ai.interfaces import LLMProvider
from nakama_kun.ai.models.message import Message, ToolCall
from nakama_kun.ai.models.response import AIResponse, TokenUsage
from nakama_kun.ai.models.stream import StreamEnd, StreamEvent, TextDelta, ToolCallDelta
from nakama_kun.ai.providers.presets import (
    gateway_headers,
    gateway_label_headers,
    gateway_refusal,
    get_preset,
    refused_call,
)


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


def _token_usage(usage: CompletionUsage | None) -> TokenUsage:
    if usage is None:
        return TokenUsage()
    return TokenUsage(
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
    )


def _tool_call(call_id: str, name: str, arguments: str) -> ToolCall:
    """Build a ToolCall; arguments that are not valid JSON stay a string."""
    parsed: Any = arguments
    with contextlib.suppress(Exception):
        parsed = json.loads(arguments)
    return ToolCall(id=call_id, function={"name": name, "arguments": parsed})


@dataclass
class _StreamedCall:
    """One tool call being assembled from stream fragments."""

    id: str | None = None
    name: str = ""
    arguments: list[str] = field(default_factory=list)


# The server's end-of-stream line.
_DONE_LINE = re.compile(rb"[\r\n]data: ?\[DONE\]")
_DONE_TAIL_BYTES = 64


def _watch_for_done(response: httpx.Response) -> Callable[[], bool]:
    """
    Tell afterwards whether the body of *response* ended with ``[DONE]``.

    The SDK stops iterating the same way for ``[DONE]`` and for a body that just
    ends, so only the raw bytes tell them apart.
    """
    read = response.aiter_bytes
    tail = b""

    async def tee(chunk_size: int | None = None) -> AsyncIterator[bytes]:
        nonlocal tail
        async for block in read(chunk_size):
            if len(block) < _DONE_TAIL_BYTES:
                tail = (tail + block)[-_DONE_TAIL_BYTES:]
            else:
                tail = block[-_DONE_TAIL_BYTES:]
            yield block

    response.aiter_bytes = tee  # type: ignore[method-assign]
    return lambda: _DONE_LINE.search(tail) is not None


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

            # httpx keeps custom headers across redirects, so following one
            # could hand the gateway credential to another host.
            http_client = (
                DefaultAsyncHttpxClient(follow_redirects=False) if preset.credential_header else None
            )
            self._client = AsyncOpenAI(
                # Given no key the SDK reads OPENAI_API_KEY and would send it here.
                api_key=key or "not-needed",
                base_url=self.settings.base_url,
                timeout=self.settings.llm_timeout_s,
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
        except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
            if refusal := gateway_refusal(
                self.settings, e.status_code, e.response.text
            ):
                raise refusal from e
            if isinstance(e, openai.PermissionDeniedError):
                raise AIError(f"{provider} API status error: {e.message}") from e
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
        # The SDK does not wrap a connection that drops while a stream is read.
        except (openai.APIConnectionError, httpx.TransportError) as e:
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
        require_tool_support(self.settings, tools)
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
        if headers := self._gateway_headers():
            kwargs["extra_headers"] = headers
        return kwargs

    def _gateway_headers(self) -> dict[str, str]:
        """Credential and labels of the current task; empty without a gateway."""
        return {**gateway_headers(self.settings), **gateway_label_headers(self.settings)}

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

            usage = _token_usage(response.usage)

            # Parse tool calls if present
            choice_msg = response.choices[0].message
            internal_tool_calls = [
                _tool_call(tc.id, tc.function.name, tc.function.arguments)
                for tc in choice_msg.tool_calls or ()
            ]

            self._emit_completed(
                model=response.model or self.settings.model,
                input_tokens=usage.prompt_tokens,
                output_tokens=usage.completion_tokens,
                first_token_latency=None,
                total_latency=latency,
            )

            return AIResponse(
                content=choice_msg.content,
                model=response.model,
                usage=usage,
                usage_known=response.usage is not None,
                finish_reason=response.choices[0].finish_reason,
                latency=latency,
                tool_calls=internal_tool_calls or None,
                refused_call=refused_call(self.settings, response),
            )

    async def generate_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
    ) -> AsyncIterator[StreamEvent]:
        stream_start = time.perf_counter()
        first_token_latency: float | None = None
        usage: CompletionUsage | None = None
        finish_reason: str | None = None
        text: list[str] = []
        calls: dict[int, _StreamedCall] = {}
        with self._mapped_errors():
            kwargs = self._request_kwargs(messages, tools, tool_choice)
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}

            stream = await self.client.chat.completions.create(**kwargs)
            saw_done = _watch_for_done(stream.response)
            model_name = self.settings.model
            async for chunk in stream:
                if chunk.model:
                    model_name = chunk.model
                # The usage chunk arrives last, with no choices.
                if chunk.usage:
                    usage = chunk.usage
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                finish_reason = choice.finish_reason or finish_reason
                if content := choice.delta.content:
                    if first_token_latency is None:
                        first_token_latency = time.perf_counter() - stream_start
                    text.append(content)
                    yield TextDelta(text=content)
                for fragment in choice.delta.tool_calls or ():
                    call = calls.get(fragment.index)
                    if call is None:
                        call = calls[fragment.index] = _StreamedCall()
                    name = fragment.function.name if fragment.function else None
                    arguments = (fragment.function.arguments if fragment.function else None) or ""
                    # Id and name may come only once, so keep what is already there.
                    call.id = fragment.id or call.id
                    call.name = name or call.name
                    call.arguments.append(arguments)
                    yield ToolCallDelta(
                        index=fragment.index,
                        id=fragment.id,
                        name=name,
                        arguments=arguments,
                    )

            # Some servers never send a finish reason; [DONE] then marks the end.
            if finish_reason is None and not saw_done():
                raise NetworkError(
                    f"Stream from provider '{self.settings.llm_provider}' ended "
                    "before the reply was complete."
                )

            latency = time.perf_counter() - stream_start
            # A server that ignores stream_options leaves only the chunk count.
            self._emit_completed(
                model=model_name,
                input_tokens=usage.prompt_tokens if usage else 0,
                output_tokens=usage.completion_tokens if usage else len(text),
                first_token_latency=first_token_latency,
                total_latency=latency,
            )

            tool_calls = [
                _tool_call(
                    # Ids must not repeat across turns of one conversation.
                    call.id or f"call_{uuid.uuid4().hex}",
                    call.name,
                    "".join(call.arguments),
                )
                for _, call in sorted(calls.items())
            ]
            yield StreamEnd(
                response=AIResponse(
                    content="".join(text) if text else None,
                    model=model_name,
                    usage=_token_usage(usage),
                    usage_known=usage is not None,
                    finish_reason=finish_reason,
                    latency=latency,
                    tool_calls=tool_calls or None,
                )
            )

    async def verify_connectivity(self) -> bool:
        with self._mapped_errors():
            cap_param = get_preset(self.settings.llm_provider).output_cap_param
            kwargs: dict[str, Any] = {
                "model": self.settings.model,
                "messages": [{"role": "user", "content": "ping"}],
                cap_param: 1,
            }
            if headers := self._gateway_headers():
                kwargs["extra_headers"] = headers
            await self.client.chat.completions.create(**kwargs)
            return True
