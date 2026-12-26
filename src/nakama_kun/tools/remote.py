"""tools/remote.py — The core tools, run by a tool server behind the gateway.

With ``NAKAMA_TOOLS_URL`` set, :func:`remote_core_tools` replaces the in-process
file and command tools. The names and argument schemas stay the same; every call
goes to the gateway as an MCP request. Nothing here opens a workspace file, and
there is no fallback: a call that cannot be delivered is a failed call.
"""

from __future__ import annotations

import asyncio
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from nakama_kun.ai.exceptions import GatewayRefusedError
from nakama_kun.tools.core.list_files import ListFilesTool
from nakama_kun.tools.core.read_file import ReadFileTool
from nakama_kun.tools.core.run_command import RunCommandTool
from nakama_kun.tools.core.search_files import SearchFilesTool, withheld_record
from nakama_kun.tools.core.write_file import WriteFileTool
from nakama_kun.tools.interfaces import BaseTool, ToolResult

if TYPE_CHECKING:
    import httpx
    from mcp.types import CallToolResult

    from nakama_kun.mcp.client import MCPClient

RESULT_SCHEMA = "nakama.tool-result/v1"
# JSON-RPC error message of a call the gateway's policy or an approver refused.
GATEWAY_DENIED = "tool_denied"
# Marks a write snapshot that the tool server took, not this process.
SNAPSHOT_SOURCE = "tool_server"

CORE_TOOLS: tuple[type[BaseTool], ...] = (
    ReadFileTool,
    WriteFileTool,
    ListFilesTool,
    SearchFilesTool,
    RunCommandTool,
)

_CONNECT_TIMEOUT_S = 30.0
_MAX_REASON_CHARS = 500


class RemoteToolSession:
    """One MCP connection to the tool server, opened by the first call.

    A lost connection is opened again by the next call. A call that failed is
    never sent again: it may have been carried out.
    """

    def __init__(
        self,
        url: str,
        call_timeout_s: float,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._url = url
        self._call_timeout_s = call_timeout_s
        self._http_transport = http_transport
        self._client: MCPClient | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = asyncio.Lock()

    async def call(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
        client = await self._connected()
        return await client.call_tool(name, arguments)

    async def _connected(self) -> MCPClient:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            # The CLI runs each task in its own event loop. What belonged to the
            # previous one was closed with it.
            self._loop = loop
            self._lock = asyncio.Lock()
            self._client = None
        async with self._lock:
            if self._client is not None:
                if self._client.session is not None:
                    return self._client
                await self._client.disconnect()
                self._client = None
            client = self._new_client()
            try:
                async with asyncio.timeout(_CONNECT_TIMEOUT_S):
                    await client.connect()
                    # The SDK looks a tool up after its first successful call. Doing
                    # it now keeps that lookup from failing a call that succeeded.
                    await client.list_tools()
            except BaseException:
                await client.disconnect()
                raise
            self._client = client
            return client

    def _new_client(self) -> MCPClient:
        from nakama_kun.ai.providers.presets import (
            refusal_from_body,
            tool_gateway_headers,
        )
        from nakama_kun.mcp.client import MCPClient

        return MCPClient(
            "nakama-tools",
            url=self._url,
            headers=tool_gateway_headers,
            refusal=refusal_from_body,
            call_timeout_s=self._call_timeout_s,
            http_transport=self._http_transport,
        )

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None and self._loop is asyncio.get_running_loop():
            await client.disconnect()


class RemoteTool(BaseTool):
    """Same name and arguments as a core tool, but it runs on the tool server."""

    def __init__(self, tool: type[BaseTool], session: RemoteToolSession) -> None:
        self.name = tool.name
        self.description = tool.description
        self.parameters = tool.parameters
        self._session = session

    async def execute(self, **kwargs: Any) -> ToolResult:  # noqa: ANN401
        from mcp.shared.exceptions import McpError

        try:
            result = await self._session.call(self.name, kwargs)
        except GatewayRefusedError:
            raise  # the agent itself is refused; the router ends the task
        except McpError as exc:
            if exc.error.message == GATEWAY_DENIED:
                return _denied(exc.error.data)
            return _unavailable(exc)
        except Exception as exc:  # noqa: BLE001
            return _unavailable(exc)
        return _to_tool_result(self.name, result)


def _denied(data: Any) -> ToolResult:
    reason = data.get("reason") if isinstance(data, dict) else None
    detail = f": {reason[:_MAX_REASON_CHARS]}" if isinstance(reason, str) and reason else ""
    return ToolResult(
        success=False,
        error=(
            f"TOOL_DENIED: the gateway refused this call{detail}. It was not run. "
            "Do not repeat it."
        ),
        metadata={"gateway_denied": True},
    )


def _unavailable(exc: Exception) -> ToolResult:
    return ToolResult(
        success=False,
        error=f"TOOL_SERVER_ERROR: no result from the tool server: {exc or type(exc).__name__}",
    )


def _to_tool_result(name: str, result: CallToolResult) -> ToolResult:
    """The tool server's result; anything that is not one is a failure."""
    data = result.structuredContent
    if result.isError and data is None:
        text = "\n".join(b.text for b in result.content if b.type == "text")
        return ToolResult(success=False, error=text or "the tool server reported an error")
    if (
        not isinstance(data, dict)
        or data.get("schema") != RESULT_SCHEMA
        or not isinstance(data.get("success"), bool)
        or data["success"] is result.isError
    ):
        return ToolResult(
            success=False, error=f"TOOL_SERVER_ERROR: unexpected result format for '{name}'"
        )
    output, error, raw_metadata = data.get("output"), data.get("error"), data.get("metadata")
    metadata: dict[str, Any] = {}
    if name == WriteFileTool.name and isinstance(raw_metadata, dict):
        snapshot = _checked_snapshot(raw_metadata.get("write_snapshot"))
        if snapshot is not None:
            metadata["write_snapshot"] = snapshot
    if name == SearchFilesTool.name and isinstance(raw_metadata, dict):
        metadata.update(withheld_record(raw_metadata))
    return ToolResult(
        success=data["success"],
        output=output if isinstance(output, str) else None,
        error=error if isinstance(error, str) else None,
        metadata=metadata,
    )


def _checked_snapshot(raw: Any) -> dict[str, Any] | None:
    """A write snapshot with a plain workspace-relative path, or None."""
    from nakama_kun.orchestration.evidence import FileFingerprint

    if not isinstance(raw, dict) or not isinstance(raw.get("path"), str):
        return None
    path = PurePosixPath(raw["path"])
    before = FileFingerprint.from_dict(raw.get("before"))
    after = FileFingerprint.from_dict(raw.get("after"))
    if before is None or after is None or path.is_absolute() or not path.parts:
        return None
    if ".." in path.parts:
        return None
    return {
        "path": str(path),
        "before": before.to_dict(),
        "after": after.to_dict(),
        "source": SNAPSHOT_SOURCE,
    }


def remote_core_tools(session: RemoteToolSession) -> list[BaseTool]:
    """Proxies for the core tools, all on one connection."""
    return [RemoteTool(tool, session) for tool in CORE_TOOLS]
