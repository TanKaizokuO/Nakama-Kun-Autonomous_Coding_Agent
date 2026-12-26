"""Backend for providers that speak the Anthropic Messages API."""

import contextlib
import json
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import anthropic
from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient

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

# The API requires max_tokens; used when no task budget caps the call.
DEFAULT_MAX_TOKENS = 8192

_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "refusal": "content_filter",
}


def _tool_input(arguments: Any) -> dict[str, Any]:
    """``tool_use.input`` must be an object; keep whatever else the model sent."""
    if isinstance(arguments, str):
        with contextlib.suppress(json.JSONDecodeError):
            arguments = json.loads(arguments or "{}")
    return arguments if isinstance(arguments, dict) else {"raw_arguments": arguments}


def to_anthropic_messages(
    messages: list[Message],
) -> tuple[str, list[dict[str, Any]]]:
    """
    Convert internal messages to the ``system`` prompt and ``messages`` list.

    Tool results travel in user turns, and consecutive turns of one role are
    merged, so the results of parallel calls arrive in a single message.
    """
    system: list[str] = []
    turns: list[dict[str, Any]] = []
    for msg in messages:
        text = msg.content if msg.content and msg.content.strip() else None
        if msg.role == "system":
            if text:
                system.append(text)
            continue

        blocks: list[dict[str, Any]] = []
        if msg.role == "tool":
            result: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": msg.tool_call_id,
            }
            if text:
                result["content"] = text
            blocks.append(result)
        elif text:
            blocks.append({"type": "text", "text": text})
        for call in msg.tool_calls or ():
            blocks.append(
                {
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.function["name"],
                    "input": _tool_input(call.function["arguments"]),
                }
            )
        if not blocks:
            continue

        role = "assistant" if msg.role == "assistant" else "user"
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"].extend(blocks)
        else:
            turns.append({"role": role, "content": blocks})

    # A trailing assistant turn would be continued as a prefill, which current
    # models reject, and the API needs at least one turn.
    if not turns or turns[-1]["role"] == "assistant":
        turns.append({"role": "user", "content": [{"type": "text", "text": "Continue."}]})
    return "\n\n".join(system), turns


def _to_anthropic_tool(tool: dict[str, Any]) -> dict[str, Any]:
    function = tool["function"]
    converted: dict[str, Any] = {
        "name": function["name"],
        "input_schema": function.get("parameters")
        or {"type": "object", "properties": {}},
    }
    if function.get("description"):
        converted["description"] = function["description"]
    return converted


def _to_anthropic_tool_choice(tool_choice: Any) -> dict[str, str]:
    if tool_choice == "auto":
        return {"type": "auto"}
    if tool_choice == "required":
        return {"type": "any"}
    if tool_choice == "none":
        return {"type": "none"}
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        return {"type": "tool", "name": tool_choice["function"]["name"]}
    raise AIError(f"Unsupported tool_choice: {tool_choice!r}")


def _prompt_tokens(usage: Any) -> int:
    """All input tokens: the API reports cached ones apart from ``input_tokens``."""
    return (
        (usage.input_tokens or 0)
        + (usage.cache_creation_input_tokens or 0)
        + (usage.cache_read_input_tokens or 0)
    )


def _error_type(body: object) -> object:
    """Error type of an API error body; a failed stream only reports it there."""
    error = body.get("error") if isinstance(body, dict) else None
    return error.get("type") if isinstance(error, dict) else None


def _output_cap() -> int | None:
    """Output-token cap reserved by the active task budget, if any."""
    from nakama_kun.orchestration.budget import current_output_cap

    return current_output_cap()


class AnthropicProvider(LLMProvider):
    """LLM provider for the Anthropic Messages API using the AsyncAnthropic client."""

    def __init__(self, settings: AISettings) -> None:
        self.settings = settings
        self._client: AsyncAnthropic | None = None

    @property
    def client(self) -> AsyncAnthropic:
        """Lazily initialize and return the AsyncAnthropic client."""
        if self._client is None:
            provider = self.settings.llm_provider
            preset = get_preset(provider)
            secret = self.settings.llm_api_key
            key = secret.get_secret_value() if secret else ""
            if not key and preset.requires_key:
                raise APIKeyNotFoundError(
                    f"No API key for provider '{provider}'. Set LLM_API_KEY."
                )

            # Custom headers survive redirects, so following one could hand
            # the gateway credential to another host.
            http_client = (
                DefaultAsyncHttpxClient(follow_redirects=False) if preset.credential_header else None
            )
            self._client = AsyncAnthropic(
                # Without an explicit key the SDK picks up ANTHROPIC_API_KEY,
                # ANTHROPIC_AUTH_TOKEN or a login profile and would send it here.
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
        rate_limited = f"Rate limit exceeded on provider '{provider}'. Try again later."
        try:
            yield
        except AIError:
            raise
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            if refusal := gateway_refusal(
                self.settings, e.status_code, e.response.text
            ):
                raise refusal from e
            if isinstance(e, anthropic.PermissionDeniedError):
                raise AIError(f"{provider} API status error: {e.message}") from e
            variable = (
                "AGENTLEDGER_CREDENTIAL"
                if get_preset(provider).credential_header
                else "LLM_API_KEY"
            )
            raise APIKeyNotFoundError(
                f"Provider '{provider}' rejected the credentials. Check {variable}."
            ) from e
        except anthropic.RateLimitError as e:
            raise RateLimitError(rate_limited) from e
        # Includes timeouts, and a connection that drops while a stream is read.
        except anthropic.APIConnectionError as e:
            raise NetworkError(f"Unable to reach provider '{provider}'.") from e
        except anthropic.NotFoundError as e:
            raise InvalidModelError(
                f"Configured model unavailable on provider '{provider}'."
            ) from e
        except anthropic.APIStatusError as e:
            # 529 is Anthropic's "overloaded".
            if e.status_code == 529 or _error_type(e.body) in (
                "overloaded_error",
                "rate_limit_error",
            ):
                raise RateLimitError(rate_limited) from e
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
        system, turns = to_anthropic_messages(messages)
        cap = _output_cap()
        kwargs: dict[str, Any] = {
            "model": self.settings.model,
            "max_tokens": DEFAULT_MAX_TOKENS if cap is None else cap,
            "messages": turns,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = [_to_anthropic_tool(tool) for tool in tools]
            if tool_choice:
                kwargs["tool_choice"] = _to_anthropic_tool_choice(tool_choice)
        else:
            # A history with tool blocks is rejected unless tools are defined,
            # so declare the ones it names and forbid calling them.
            names = dict.fromkeys(
                call.function["name"] for m in messages for call in m.tool_calls or ()
            )
            if names:
                kwargs["tools"] = [
                    {"name": name, "input_schema": {"type": "object"}} for name in names
                ]
                kwargs["tool_choice"] = {"type": "none"}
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
            response = await self.client.messages.create(**kwargs)
            latency = time.perf_counter() - start_time

            texts: list[str] = []
            tool_calls: list[ToolCall] = []
            for block in response.content:
                if block.type == "text":
                    texts.append(block.text)
                elif block.type == "tool_use":
                    tool_calls.append(
                        ToolCall(
                            id=block.id,
                            function={"name": block.name, "arguments": block.input},
                        )
                    )

            usage = response.usage
            prompt_tokens = _prompt_tokens(usage) if usage else 0
            completion_tokens = usage.output_tokens if usage else 0

            self._emit_completed(
                model=response.model or self.settings.model,
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                first_token_latency=None,
                total_latency=latency,
            )

            return AIResponse(
                content="".join(texts) or None,
                model=response.model or self.settings.model,
                usage=TokenUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                ),
                usage_known=usage is not None,
                finish_reason=_FINISH_REASONS.get(
                    response.stop_reason or "", response.stop_reason
                ),
                latency=latency,
                tool_calls=tool_calls or None,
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
        texts: list[str] = []
        # Keyed by content block index, which also counts text blocks.
        calls: dict[int, dict[str, Any]] = {}
        stop_reason: str | None = None
        stopped = False
        prompt_tokens = completion_tokens = 0
        usage_known = False
        with self._mapped_errors():
            kwargs = self._request_kwargs(messages, tools, tool_choice)
            model_name = self.settings.model

            async with await self.client.messages.create(
                **kwargs, stream=True
            ) as stream:
                async for event in stream:
                    delta_event: TextDelta | ToolCallDelta | None = None
                    if event.type == "message_start":
                        model_name = event.message.model or model_name
                        if event.message.usage:
                            usage_known = True
                            prompt_tokens = _prompt_tokens(event.message.usage)
                            completion_tokens = event.message.usage.output_tokens
                    elif event.type == "content_block_start":
                        block = event.content_block
                        if block.type == "tool_use":
                            call: dict[str, Any] = {
                                "index": len(calls),
                                "id": block.id,
                                "name": block.name,
                                "input": block.input,
                                "json": [],
                            }
                            calls[event.index] = call
                            delta_event = ToolCallDelta(
                                index=call["index"], id=block.id, name=block.name
                            )
                        elif block.type == "text" and block.text:
                            delta_event = TextDelta(text=block.text)
                    elif event.type == "content_block_delta":
                        delta = event.delta
                        if delta.type == "text_delta" and delta.text:
                            delta_event = TextDelta(text=delta.text)
                        elif delta.type == "input_json_delta" and delta.partial_json:
                            call = calls[event.index]
                            call["json"].append(delta.partial_json)
                            delta_event = ToolCallDelta(
                                index=call["index"], arguments=delta.partial_json
                            )
                    elif event.type == "message_delta":
                        stop_reason = event.delta.stop_reason
                        # Counts here are cumulative, and input ones optional.
                        if event.usage:
                            completion_tokens = event.usage.output_tokens
                            if event.usage.input_tokens is not None:
                                prompt_tokens = _prompt_tokens(event.usage)
                    elif event.type == "message_stop":
                        stopped = True

                    if delta_event is None:
                        continue
                    if first_token_latency is None:
                        first_token_latency = time.perf_counter() - stream_start
                    if isinstance(delta_event, TextDelta):
                        texts.append(delta_event.text)
                    yield delta_event

            if stop_reason is None and not stopped:
                raise NetworkError(
                    f"Stream from provider '{self.settings.llm_provider}' ended "
                    "before the reply was complete."
                )

            tool_calls: list[ToolCall] = []
            for call in calls.values():
                arguments: Any = "".join(call["json"]) or call["input"]
                if isinstance(arguments, str):
                    # Cut off by max_tokens, it stays a string for the caller.
                    with contextlib.suppress(json.JSONDecodeError):
                        arguments = json.loads(arguments)
                tool_calls.append(
                    ToolCall(
                        id=call["id"],
                        function={"name": call["name"], "arguments": arguments},
                    )
                )

            latency = time.perf_counter() - stream_start
            self._emit_completed(
                model=model_name,
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                first_token_latency=first_token_latency,
                total_latency=latency,
            )
            yield StreamEnd(
                response=AIResponse(
                    content="".join(texts) or None,
                    model=model_name,
                    usage=TokenUsage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=prompt_tokens + completion_tokens,
                    ),
                    usage_known=usage_known,
                    finish_reason=_FINISH_REASONS.get(stop_reason or "", stop_reason),
                    latency=latency,
                    tool_calls=tool_calls or None,
                )
            )

    async def verify_connectivity(self) -> bool:
        with self._mapped_errors():
            await self.client.messages.create(
                model=self.settings.model,
                max_tokens=1,
                messages=[{"role": "user", "content": "ping"}],
                extra_headers=self._gateway_headers() or None,
            )
            return True
