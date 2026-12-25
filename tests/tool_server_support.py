"""A gateway stand-in for the tool server tests: no socket is opened."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx

GATEWAY_URL = "http://server:4000/proxy/mcp/nakama_tools/mcp"
UPSTREAM_URL = "http://tools:8765/mcp"
CREDENTIAL = "agl_" + "0" * 64
# What the gateway and the tool server share. The agent does not have it.
TOOL_TOKEN = "tool-token-" + "1" * 32

# Gets the JSON-RPC message; returns an answer, or None to forward the request.
Answer = Callable[[dict[str, Any]], httpx.Response | None]


class FakeGateway(httpx.AsyncBaseTransport):
    """Records what the agent sends and forwards it to the server's ASGI app."""

    def __init__(self, app: Any = None) -> None:
        self._upstream = httpx.ASGITransport(app=app) if app is not None else None
        self.answer: Answer = lambda message: None
        self.requests: list[tuple[httpx.Request, dict[str, Any]]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = await request.aread()
        message = json.loads(body) if body else {}
        self.requests.append((request, message))
        answer = self.answer(message)
        if answer is not None:
            return answer
        if self._upstream is None:
            raise httpx.ConnectError("connection refused", request=request)
        headers = httpx.Headers(request.headers)
        for name in ("host", "content-length", *(h for h in headers if h.startswith("x-agent"))):
            headers.pop(name, None)
        headers["authorization"] = f"Bearer {TOOL_TOKEN}"
        forwarded = httpx.Request(request.method, UPSTREAM_URL, headers=headers, content=body)
        return await self._upstream.handle_async_request(forwarded)

    def calls(self) -> list[tuple[httpx.Request, dict[str, Any]]]:
        """The tools/call requests only."""
        return [(r, m) for r, m in self.requests if m.get("method") == "tools/call"]


def on_call(response: Callable[[dict[str, Any]], httpx.Response]) -> Answer:
    """Answer tools/call with *response*; forward everything else."""

    def answer(message: dict[str, Any]) -> httpx.Response | None:
        return response(message) if message.get("method") == "tools/call" else None

    return answer


def denied(message: dict[str, Any]) -> httpx.Response:
    """What AgentLedger answers for a tool call its policy refuses."""
    error = {"code": -32001, "message": "tool_denied", "data": {"reason": "not allowed here"}}
    return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "error": error})


def killed(message: dict[str, Any]) -> httpx.Response:
    """What AgentLedger answers after an operator used the kill switch."""
    return httpx.Response(
        403, json={"error": "agent_blocked", "code": 403, "message": "not permitted"}
    )
