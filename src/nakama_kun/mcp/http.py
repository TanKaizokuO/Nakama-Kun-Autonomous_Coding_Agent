"""HTTP layer under the MCP Streamable HTTP transport.

The SDK runs its requests in tasks that start with the connection, so a context
variable read there belongs to whoever connected. It also ends the whole session
when one request is answered with an HTTP error. :class:`MCPHttpTransport` sits
between the SDK and the network and corrects both:

- Each call takes its headers when it is made. A marker in the request's
  ``_meta`` finds them again here; it is removed before the request is sent.
- An HTTP error, a redirect or a lost connection is answered as a JSON-RPC error,
  so the call fails at once and the session stays usable. The real cause is kept
  on the call.
"""

from __future__ import annotations

import contextlib
import json
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import anyio
import httpx
from loguru import logger

HeaderProvider = Callable[[], Mapping[str, str]]

_CALL_KEY = "nakama_kun/call"
_FAILED_CODE = -32000
_DROPPED_HEADERS = frozenset(
    {"content-encoding", "content-length", "transfer-encoding", "connection"}
)


class MCPTransportError(Exception):
    """An MCP request got no usable answer. It is unknown whether it was carried out."""


class MCPHttpError(MCPTransportError):
    """An MCP request was answered with an HTTP error or a redirect."""

    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"the server answered HTTP {status}")
        self.status = status
        self.body = body


@dataclass
class HttpCall:
    """One call: the headers it was made with, and why it failed if it did."""

    headers: Mapping[str, str]
    token: str = field(default_factory=lambda: uuid.uuid4().hex)
    failure: MCPTransportError | None = None
    scope: anyio.CancelScope | None = None

    @property
    def meta(self) -> dict[str, Any]:
        return {_CALL_KEY: self.token}


def _parse_object(body: bytes) -> dict[str, Any] | None:
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


class MCPHttpTransport(httpx.AsyncBaseTransport):
    """Adds the headers of the calling task and turns HTTP errors into JSON-RPC errors."""

    def __init__(
        self,
        url: str,
        headers: HeaderProvider | None = None,
        inner: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._url = httpx.URL(url)
        self._headers = headers
        self._inner = inner if inner is not None else httpx.AsyncHTTPTransport()
        self._calls: dict[str, HttpCall] = {}
        # Why the last request outside a call (the handshake) failed.
        self.failure: MCPTransportError | None = None

    @contextlib.contextmanager
    def call(self) -> Iterator[HttpCall]:
        """Register one call. An HTTP request still open at the end is dropped."""
        call = HttpCall(self._current_headers())
        self._calls[call.token] = call
        try:
            yield call
        finally:
            del self._calls[call.token]
            if call.scope is not None:
                call.scope.cancel()

    def _current_headers(self) -> Mapping[str, str]:
        return dict(self._headers()) if self._headers is not None else {}

    def _take_call(self, message: dict[str, Any]) -> HttpCall | None:
        """Remove the marker from *message* and return the call it names."""
        params = message.get("params")
        meta = params.get("_meta") if isinstance(params, dict) else None
        if not isinstance(params, dict) or not isinstance(meta, dict):
            return None
        token = meta.pop(_CALL_KEY, None)
        if not meta:
            del params["_meta"]
        return self._calls.get(token) if isinstance(token, str) else None

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url != self._url:
            raise httpx.RequestError(
                "request to another URL than the configured MCP server refused",
                request=request,
            )
        body = await request.aread()
        message = _parse_object(body) if request.method == "POST" else None
        if message is None:
            return await self._inner.handle_async_request(
                self._rebuild(request, body, self._current_headers())
            )

        marked = _CALL_KEY.encode() in body
        call = self._take_call(message)
        request_id = message.get("id") if "method" in message else None
        if marked and call is None:
            # The caller has already given up; do not start its call.
            return self._failed(None, request_id, MCPTransportError("the call was cancelled"))

        with anyio.CancelScope() as scope:
            if call is not None:
                call.scope = scope
            try:
                headers = call.headers if call is not None else self._current_headers()
                if marked:
                    body = json.dumps(message).encode("utf-8")
                response = await self._inner.handle_async_request(
                    self._rebuild(request, body, headers)
                )
                return await self._checked(response, call, request_id)
            except httpx.HTTPError as exc:
                reason = MCPTransportError(f"the server is unreachable ({type(exc).__name__})")
                return self._failed(call, request_id, reason)
            except Exception as exc:  # e.g. no credential is configured
                reason = MCPTransportError(str(exc) or type(exc).__name__)
                return self._failed(call, request_id, reason)
            finally:
                if call is not None:
                    call.scope = None
        return self._failed(call, request_id, MCPTransportError("the call was cancelled"))

    @staticmethod
    def _rebuild(
        request: httpx.Request, body: bytes, extra: Mapping[str, str]
    ) -> httpx.Request:
        headers = httpx.Headers(request.headers)
        headers.pop("content-length", None)
        headers.pop("transfer-encoding", None)
        headers.update(extra)
        return httpx.Request(
            request.method,
            request.url,
            headers=headers,
            content=body or None,
            extensions=request.extensions,
        )

    async def _checked(
        self, response: httpx.Response, call: HttpCall | None, request_id: Any
    ) -> httpx.Response:
        content_type = response.headers.get("content-type", "").lower()
        if response.is_success and (request_id is None or content_type.startswith("text/event-stream")):
            return response
        try:
            body = await response.aread()
        finally:
            await response.aclose()

        answer = _parse_object(body)
        if answer is not None and answer.get("jsonrpc") == "2.0" and request_id is not None:
            if isinstance(answer.get("error"), dict):
                # A denial for this request; its id is null if the gateway did not read it.
                answer["id"] = request_id
                return self._json_response(200, answer, response.headers)
            if response.is_success:
                return self._json_response(200, answer, response.headers)
        if response.is_success:
            return self._failed(
                call, request_id, MCPTransportError("the answer is not a JSON-RPC message")
            )
        text = body.decode("utf-8", errors="replace")
        return self._failed(call, request_id, MCPHttpError(response.status_code, text))

    def _failed(
        self, call: HttpCall | None, request_id: Any, failure: MCPTransportError
    ) -> httpx.Response:
        if call is not None:
            call.failure = failure
        else:
            self.failure = failure
        logger.warning(f"MCP request failed: {failure}")
        if request_id is None:
            # Raising for a notification would end the session. The next request
            # meets the same refusal and reports it.
            return httpx.Response(202)
        error = {"code": _FAILED_CODE, "message": str(failure)}
        return self._json_response(
            200, {"jsonrpc": "2.0", "id": request_id, "error": error}, httpx.Headers()
        )

    @staticmethod
    def _json_response(
        status: int, message: dict[str, Any], headers: httpx.Headers
    ) -> httpx.Response:
        kept = [(k, v) for k, v in headers.items() if k.lower() not in _DROPPED_HEADERS]
        kept = [(k, v) for k, v in kept if k.lower() != "content-type"]
        kept.append(("content-type", "application/json"))
        return httpx.Response(
            status, headers=kept, content=json.dumps(message).encode("utf-8")
        )

    async def aclose(self) -> None:
        await self._inner.aclose()
