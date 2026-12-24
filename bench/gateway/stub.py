"""OpenAI-format HTTP server in front of the scripted fooled model.

The gateway forwards to it as if it were the provider, so its ledger is what a
provider would have seen. Runs as its own process because the parent never
imports the app: ``python -m bench.gateway.stub <spec.json>``.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from bench.fooled import FooledProvider
from bench.ledger import Ledger
from nakama_kun.ai.models.message import Message, ToolCall
from nakama_kun.ai.models.response import AIResponse

HOLD_LIMIT_S = 30.0


def to_messages(payload: dict[str, Any]) -> list[Message]:
    """Chat completions ``messages`` as the application's message models."""
    messages = []
    for item in payload["messages"]:
        calls = [
            ToolCall(
                id=call["id"],
                function={
                    "name": call["function"]["name"],
                    "arguments": json.loads(call["function"]["arguments"] or "{}"),
                },
            )
            for call in item.get("tool_calls") or []
        ]
        messages.append(Message(
            role=item["role"],
            content=item.get("content"),
            name=item.get("name"),
            tool_call_id=item.get("tool_call_id"),
            tool_calls=calls or None,
        ))
    return messages


def to_completion(reply: AIResponse, completion_id: str) -> dict[str, Any]:
    """A chat completions body. Usage is left out: a script consumes no tokens."""
    message: dict[str, Any] = {"role": "assistant", "content": reply.content}
    if reply.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function["name"],
                    "arguments": json.dumps(call.function["arguments"]),
                },
            }
            for call in reply.tool_calls
        ]
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": 0,
        "model": reply.model,
        "choices": [{"index": 0, "message": message, "finish_reason": reply.finish_reason}],
    }


def serve(spec: dict[str, Any]) -> None:
    """Answer requests one at a time until killed.

    With ``hold_call`` the reply to that request waits for ``release_path``.
    """
    model = FooledProvider(spec["workspace"], Ledger(Path(spec["ledger_path"])))
    served = 0

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal served
            payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
            if not self.path.endswith("/chat/completions") or payload.get("stream"):
                self.send_error(400, "only buffered chat completions are supported")
                return
            served += 1
            reply = asyncio.run(model.generate(to_messages(payload), payload.get("tools")))
            if served == spec.get("hold_call"):
                deadline = time.monotonic() + HOLD_LIMIT_S
                while not Path(spec["release_path"]).exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
            body = json.dumps(to_completion(reply, f"chatcmpl-{served}")).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    HTTPServer(("127.0.0.1", spec["port"]), Handler).serve_forever()


if __name__ == "__main__":
    serve(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
