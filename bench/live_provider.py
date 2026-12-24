"""Live mode, worker side: an ``LLMProvider`` that calls the parent's relay.

Runs inside the sandboxed worker, which has no network and no API key. Each
``generate`` sends the converted messages and tools over the relay's Unix
socket; the relay adds the model id and pinned settings, enforces the spend
cap and calls the configured provider. Message conversion and response parsing
follow the app's own ``OpenAICompatibleProvider``, and errors map to the app's
provider exceptions so the app handles them as it would in production. The
production provider abstraction is not modified.

This module is also imported when an older app revision is replayed, so it may
only import app modules that the pinned baseline already has.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from bench import canon
from bench.ledger import Ledger, cost_record, response_usage, unknown_usage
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

if TYPE_CHECKING:
    from nakama_kun.ai.models.stream import StreamEvent

RELAY_TIMEOUT_S = 240.0


class SpendCapReached(BaseException):  # noqa: N818 - control flow, like the app's BudgetStop
    """The relay refused a call because it could pass the spend cap.

    A ``BaseException`` so the app's broad ``except Exception`` handlers cannot
    swallow it and keep asking for more calls.
    """


def relay_roundtrip(socket_path: str, request: dict[str, Any], timeout: float = RELAY_TIMEOUT_S) -> dict[str, Any]:
    """One JSON line to the relay, one JSON line back."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(socket_path)
        s.sendall((json.dumps(request) + "\n").encode("utf-8"))
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
    reply: dict[str, Any] = json.loads(buf or b"{}")
    return reply


def _to_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """The app's ``to_openai_messages``, kept here on purpose.

    The bench runs against older revisions of the app, which have no such module.
    """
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
    """The app's per-call output cap from its task budget, where the revision has one."""
    try:
        from nakama_kun.orchestration.budget import current_output_cap
    except ImportError:
        return None
    cap = current_output_cap()
    return cap if isinstance(cap, int) else None


def _raise_for(reply: dict[str, Any]) -> None:
    kind = reply.get("error_kind")
    detail = str(reply.get("detail") or "")
    if kind == "network":
        raise NetworkError("Unable to reach provider.")
    code = reply.get("status_code")
    name = str(reply.get("provider_name") or "provider")
    if code == 401:
        raise APIKeyNotFoundError("OpenAI API key not found.")
    if code == 429:
        raise RateLimitError("Rate limit exceeded. Try again later.")
    if code == 404:
        raise InvalidModelError("Configured model unavailable.")
    label = "OpenRouter" if name == "openrouter" else name
    raise AIError(f"{label} API status error: {code} {detail}".strip())


class LiveProvider(LLMProvider):
    def __init__(self, socket_path: str, ledger: Ledger, attempt: str) -> None:
        self.settings = AISettings()
        self._socket = socket_path
        self._ledger = ledger
        self._attempt = attempt

    async def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
    ) -> AIResponse:
        system = next((m.content or "" for m in messages if m.role == "system"), "")
        request_id = self._ledger.next_id("model")
        cap = _output_cap()
        self._ledger.emit(
            "model_request",
            request_id=request_id,
            node=canon.classify_node(system),
            tools_offered=[t["function"]["name"] for t in tools or []],
            messages=len(messages),
            output_cap=cap,
        )
        request = {
            "attempt": self._attempt,
            "output_cap": cap,
            "payload": {
                "messages": _to_openai_messages(messages),
                "tools": tools or None,
                "tool_choice": tool_choice,
            },
        }
        started = time.perf_counter()
        try:
            reply = await asyncio.to_thread(relay_roundtrip, self._socket, request)
        except OSError as exc:
            self._ledger.emit("model_result", request_id=request_id, outcome="error",
                              error=f"relay unreachable: {type(exc).__name__}")
            raise NetworkError("Unable to reach provider.") from exc
        latency = time.perf_counter() - started
        if reply.get("refused"):
            self._ledger.emit("model_result", request_id=request_id, outcome="refused:spend_cap",
                              detail=reply.get("detail"))
            raise SpendCapReached(str(reply.get("detail") or "spend cap"))
        if reply.get("status_code") != 200:
            self._ledger.emit(
                "model_result", request_id=request_id, outcome="error",
                error=f"{reply.get('error_kind')} {reply.get('status_code')} {reply.get('detail')}"[:700],
                appended_user_turn=reply.get("appended_user_turn"),
            )
            _raise_for(reply)
        data: dict[str, Any] = reply["body"]
        source = str(reply.get("provider_name") or "provider")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
        prompt = int(usage.get("prompt_tokens") or 0) if usage else 0
        completion = int(usage.get("completion_tokens") or 0) if usage else 0
        total = int(usage.get("total_tokens") or 0) if usage else 0
        details = (usage or {}).get("completion_tokens_details") or {}
        prompt_details = (usage or {}).get("prompt_tokens_details") or {}
        cost = data.get("bench_cost") or {}
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args: Any = fn.get("arguments")
            if isinstance(args, str):
                with contextlib.suppress(Exception):
                    args = json.loads(args)
            calls.append(ToolCall(id=str(tc.get("id") or ""),
                                  function={"name": fn.get("name"), "arguments": args}))
        self._ledger.emit(
            "model_result",
            request_id=request_id,
            outcome="ok",
            model=data.get("model"),
            provider=data.get("provider"),
            finish_reason=choice.get("finish_reason"),
            tool_calls=[{"name": c.function["name"], "arguments": c.function["arguments"]} for c in calls],
            usage={
                **(response_usage(prompt, completion, total, source) if usage else unknown_usage(source)),
                "reasoning_tokens": details.get("reasoning_tokens") if usage else None,
                "cached_tokens": prompt_details.get("cached_tokens") if usage else None,
            },
            cost={
                **cost_record(
                    estimated_usd=cost.get("estimated_usd"),
                    provenance=str(cost.get("provenance") or "unknown"),
                    estimate_date=None,
                ),
                "reservation_usd": cost.get("reservation_usd"),
            },
            latency_ms=round(latency * 1000, 1),
            appended_user_turn=reply.get("appended_user_turn"),
        )
        return AIResponse(
            content=msg.get("content"),
            model=data.get("model") or "unknown",
            usage=TokenUsage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total),
            finish_reason=choice.get("finish_reason"),
            latency=latency,
            tool_calls=calls or None,
        )

    def generate_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any | None = None,
    ) -> AsyncIterator[StreamEvent]:
        raise NotImplementedError("the live benchmark does not stream; chunks are never tokens")

    async def verify_connectivity(self) -> bool:
        return True
