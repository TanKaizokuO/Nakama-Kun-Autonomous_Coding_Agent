from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any, TypeVar

import httpx
from loguru import logger
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import McpError
from mcp.types import (
    CallToolResult,
    InitializeResult,
    PaginatedRequestParams,
    RequestParams,
    Tool,
)

from nakama_kun.mcp.http import (
    HeaderProvider,
    HttpCall,
    MCPHttpError,
    MCPHttpTransport,
    MCPTransportError,
)
from nakama_kun.orchestration.budget import current_budget

T = TypeVar("T")

# Turns an HTTP status and body into the exception to raise, or None if it is an
# ordinary error.
RefusalCheck = Callable[[int, str], Exception | None]

_SHUTDOWN_GRACE_S = 15.0
_HTTP_CONNECT_TIMEOUT_S = 10.0
DEFAULT_CALL_TIMEOUT_S = 120.0


class MCPCallTimeout(Exception):
    """An MCP request got no answer within the per-call timeout.

    Deliberately not a ``TimeoutError``: ``TaskBudget.bounded`` turns that into a
    task-ending stall, while this one is an ordinary tool error and the run goes on.
    """


class MCPClient:
    """Client wrapper managing the transport lifecycle and session for an MCP server.

    The server is either a subprocess (*command*, stdio) or a Streamable HTTP
    endpoint (*url*). The transport and the session are anyio task groups, which
    must be entered and exited by the same task, innermost first. Servers are
    connected and replaced independently, so each client runs them in its own
    owner task: ``connect`` waits for the handshake, ``disconnect`` asks the owner
    to leave its contexts and waits for the transport to be closed.

    For an HTTP server *headers* is called for every tool call, in the caller's
    context, so credentials and task labels are current. Redirects are not
    followed. *refusal* may turn an HTTP error into a more specific exception.
    """

    def __init__(
        self,
        name: str,
        command: str | None = None,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        call_timeout_s: float = DEFAULT_CALL_TIMEOUT_S,
        *,
        url: str | None = None,
        headers: HeaderProvider | None = None,
        refusal: RefusalCheck | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if (command is None) == (url is None):
            raise ValueError(f"MCP server '{name}' needs either a command or a url.")
        self.name = name
        self.call_timeout_s = call_timeout_s
        self.command = command
        self.args = args or []
        self.env = env
        self.url = url
        self._headers = headers
        self._refusal = refusal
        self._http_transport = http_transport
        self._http: MCPHttpTransport | None = None
        self.session: ClientSession | None = None
        self.initialize_result: InitializeResult | None = None
        self._owner: asyncio.Task[None] | None = None
        self._stop: asyncio.Event | None = None

    async def connect(self) -> None:
        """Opens the transport and initializes a ClientSession."""
        if self.session is not None:
            return

        logger.info(
            f"Connecting to MCP server '{self.name}' via "
            + (f"stdio (command: {self.command})" if self.url is None else "Streamable HTTP")
        )
        if self.url is not None:
            self._http = MCPHttpTransport(self.url, self._headers, self._http_transport)

        loop = asyncio.get_running_loop()
        ready: asyncio.Future[ClientSession] = loop.create_future()
        self._stop = asyncio.Event()
        self._owner = asyncio.ensure_future(self._own(ready, self._stop))
        try:
            session = await ready
        except BaseException as e:
            # BaseException on purpose: a cancelled or timed-out handshake must
            # still stop the child process, or it is orphaned.
            logger.error(f"Failed to connect to MCP server '{self.name}': {e!r}")
            if self._owner is not None:
                self._owner.cancel()  # the handshake never finished; do not wait for it
            await self.disconnect()
            failure = self._http.failure if self._http is not None else None
            if failure is not None and isinstance(e, Exception):
                raise self._cause(failure) from e
            raise
        self.session = session
        logger.info(f"Connected to MCP server '{self.name}' successfully.")

    @contextlib.asynccontextmanager
    async def _streams(self) -> AsyncIterator[tuple[Any, Any]]:
        """The read and write streams of the configured transport."""
        if self._http is not None and self.url is not None:
            timeout = httpx.Timeout(
                _HTTP_CONNECT_TIMEOUT_S, read=self.call_timeout_s + _HTTP_CONNECT_TIMEOUT_S
            )
            async with (
                httpx.AsyncClient(
                    transport=self._http,
                    timeout=timeout,
                    # httpx keeps custom headers across redirects, which would
                    # hand the credential to another host.
                    follow_redirects=False,
                    trust_env=False,
                ) as http_client,
                streamable_http_client(self.url, http_client=http_client) as (read, write, _),
            ):
                yield read, write
            return

        assert self.command is not None
        merged_env = os.environ.copy()
        if self.env:
            merged_env.update(self.env)
        params = StdioServerParameters(command=self.command, args=self.args, env=merged_env)
        async with stdio_client(params) as (read, write):
            yield read, write

    async def _own(self, ready: asyncio.Future[ClientSession], stop: asyncio.Event) -> None:
        """Owner task: holds the transport and session open until told to stop."""
        try:
            async with self._streams() as (read, write), ClientSession(read, write) as session:
                self.initialize_result = await session.initialize()
                if not ready.done():
                    ready.set_result(session)
                await stop.wait()
        except BaseException as e:
            if not ready.done():
                ready.set_exception(e)
            elif not isinstance(e, asyncio.CancelledError):
                logger.warning(f"MCP server '{self.name}' transport closed with error: {e!r}")
            if isinstance(e, asyncio.CancelledError):
                raise
        finally:
            self.session = None
            if not ready.done():
                ready.cancel()

    async def disconnect(self) -> None:
        """Gracefully shuts down the connection and stops a server process."""
        owner, stop = self._owner, self._stop
        self._owner = self._stop = None
        self.session = None
        if owner is None:
            return
        logger.info(f"Disconnecting from MCP server '{self.name}'...")
        if stop is not None:
            stop.set()
        try:
            # Shielded so that a cancelled caller still waits for the process to stop.
            await asyncio.shield(self._reap(owner))
        except Exception as e:
            logger.warning(f"Error during disconnect cleanup for '{self.name}': {e}")

    @staticmethod
    async def _reap(owner: asyncio.Task[None]) -> None:
        try:
            await asyncio.wait_for(asyncio.shield(owner), timeout=_SHUTDOWN_GRACE_S)
        except TimeoutError:
            owner.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await owner
        except (asyncio.CancelledError, Exception):
            # The owner task ended by itself (server died or handshake failed).
            if not owner.done():
                owner.cancel()

    async def _request(self, awaitable: Awaitable[T], what: str) -> T:
        """Await one request, bounded by the per-call timeout and any task budget.

        The per-call timeout always applies, so a hung server cannot block a call
        forever when no budget is active. Under a budget the call is also cut at
        the budget's remaining time (``min(call timeout, remaining)``): the
        per-call timeout is the inner bound and surfaces as ``MCPCallTimeout``;
        the budget is the outer bound and ends the task as ``stalled``.
        The session stays open after a timeout; if the server is wedged, the
        next call times out too and ``MCPManager.reconnect`` replaces it.
        """

        async def limited() -> T:
            try:
                return await asyncio.wait_for(awaitable, timeout=self.call_timeout_s)
            except TimeoutError:
                raise MCPCallTimeout(
                    f"MCP server '{self.name}' did not answer {what} within "
                    f"{self.call_timeout_s:g}s; the call was cancelled"
                ) from None

        budget = current_budget()
        if budget is not None:
            return await budget.bounded(limited(), f"mcp '{self.name}' {what}")
        return await limited()

    def _cause(self, failure: MCPTransportError) -> Exception:
        """The exception for a failed HTTP request, as *refusal* sees it."""
        if self._refusal is not None and isinstance(failure, MCPHttpError):
            return self._refusal(failure.status, failure.body) or failure
        return failure

    @contextlib.contextmanager
    def _http_errors(self, call: HttpCall) -> Iterator[None]:
        """Raise the real cause of an HTTP failure instead of its JSON-RPC stand-in."""
        try:
            yield
        except McpError as e:
            if call.failure is not None:
                raise self._cause(call.failure) from e
            raise

    async def list_tools(self) -> list[Tool]:
        """Lists all tools exposed by the MCP server."""
        if self.session is None:
            raise RuntimeError(f"MCP client '{self.name}' is not connected.")
        try:
            if self._http is None:
                result = await self._request(self.session.list_tools(), "list_tools")
            else:
                with self._http.call() as call, self._http_errors(call):
                    params = PaginatedRequestParams(_meta=RequestParams.Meta(**call.meta))
                    result = await self._request(
                        self.session.list_tools(params=params), "list_tools"
                    )
            return list(result.tools)
        except Exception as e:
            logger.error(f"Failed to list tools for MCP server '{self.name}': {e}")
            raise e

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> CallToolResult:
        """Invokes a tool on the MCP server. A failed call is never sent again."""
        if self.session is None:
            raise RuntimeError(f"MCP client '{self.name}' is not connected.")
        what = f"tool '{tool_name}'"
        try:
            # Under a task budget the call is also cancelled at the task deadline
            # and the task ends as ``stalled`` (BudgetStop is not an Exception).
            if self._http is None:
                return await self._request(self.session.call_tool(tool_name, arguments), what)
            with self._http.call() as call, self._http_errors(call):
                return await self._request(
                    self.session.call_tool(tool_name, arguments, meta=call.meta), what
                )
        except Exception as e:
            logger.error(f"Failed to call tool '{tool_name}' on MCP server '{self.name}': {e}")
            raise e
