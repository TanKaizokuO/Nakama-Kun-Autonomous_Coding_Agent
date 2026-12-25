"""The MCP server that owns the workspace.

It runs the existing core tools, so workspace confinement, the ``.git`` guard, the
secret-file rules and the command policy are the same as in-process. Who may call
which tool is decided by the gateway in front of it, not here. A request without the
gateway's token is refused before anything else looks at it.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
from collections.abc import AsyncIterator, Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Protocol

from loguru import logger
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from nakama_kun.orchestration.evidence import (
    FileFingerprint,
    fingerprint_file,
    make_write_snapshot,
)
from nakama_kun.safety.manager import SafetyManager
from nakama_kun.safety.models import AutoApprovalProvider
from nakama_kun.tool_server.config import ToolServerConfig
from nakama_kun.tools.core.list_files import ListFilesTool
from nakama_kun.tools.core.read_file import ReadFileTool
from nakama_kun.tools.core.run_command import RunCommandTool
from nakama_kun.tools.core.search_files import SearchFilesTool
from nakama_kun.tools.core.write_file import WriteFileTool
from nakama_kun.tools.exceptions import ToolError
from nakama_kun.tools.interfaces import BaseTool, ToolResult
from nakama_kun.tools.remote import CORE_TOOLS, RESULT_SCHEMA
from nakama_kun.tools.safety import assert_writable_path


class SecretsClient(Protocol):
    """The part of ``nakama_kun.secrets_broker.SecretsClient`` used here."""

    async def fetch(self, tool: str, names: Sequence[str]) -> dict[str, str]: ...

    def redact(self, text: str) -> str: ...


class GatewayApprover:
    """Accepts commands that need approval: the gateway held and approved the call."""

    async def approve_command(self, cmd: str, reason: str) -> bool:
        return True


class ToolServer:
    """Runs the core tools on one workspace and serves them over MCP."""

    def __init__(self, config: ToolServerConfig, secrets: SecretsClient | None = None) -> None:
        if secrets is None and (config.broker_url or config.secret_names):
            raise ValueError("a secrets broker is configured but there is no client for it")
        self._config = config
        self._root = str(config.workspace)
        self._secrets = secrets
        # One write at a time, so the fingerprints around it belong to it.
        self._write_lock = asyncio.Lock()

    # ── tools ────────────────────────────────────────────────────────────
    def _tool(self, name: str) -> BaseTool | None:
        """A fresh instance per call: no state is shared between calls."""
        if name == WriteFileTool.name:
            # The gateway authorised the call. SafetyManager still confines it.
            return WriteFileTool(
                self._root,
                safety_manager=SafetyManager(self._root),
                approval_provider=AutoApprovalProvider(True),
            )
        if name == RunCommandTool.name:
            gateway = self._config.approvals == "gateway"
            return RunCommandTool(
                cwd=self._root,
                approver=GatewayApprover() if gateway else None,
                secret_env=self._command_secrets if self._config.secret_names else None,
                redact=self._secrets.redact if self._secrets is not None else None,
            )
        if name == ReadFileTool.name:
            return ReadFileTool(self._root)
        if name == ListFilesTool.name:
            return ListFilesTool(self._root)
        if name == SearchFilesTool.name:
            return SearchFilesTool(self._root)
        return None

    async def _command_secrets(self) -> Mapping[str, str]:
        """The environment a command gets from the broker. An error stops the command."""
        assert self._secrets is not None  # __init__ refuses names without a client
        return await self._secrets.fetch(RunCommandTool.name, self._config.secret_names)

    def _redacted(self, text: str | None) -> str | None:
        """Every output and error passes through here before it leaves the server."""
        if text is None or self._secrets is None:
            return text
        return self._secrets.redact(text)

    async def run_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Run one tool. Every failure is a result, never an exception."""
        tool = self._tool(name)
        if tool is None:
            return ToolResult(success=False, error=f"unknown tool '{name}'")
        try:
            if name == WriteFileTool.name:
                result = await self._write(tool, arguments)
            else:
                result = await tool.execute(**arguments)
        except Exception as exc:  # noqa: BLE001 - e.g. CommandTimeoutError
            result = ToolResult(success=False, error=str(exc) or type(exc).__name__)
        logger.info(f"tool {name}: {'ok' if result.success else 'failed'}")
        return ToolResult(
            success=result.success,
            output=self._redacted(result.output),
            error=self._redacted(result.error),
            metadata=result.metadata,
        )

    async def _write(self, tool: BaseTool, arguments: dict[str, Any]) -> ToolResult:
        """Write and record the file's fingerprint before and after."""
        async with self._write_lock:
            target: Path | None = None
            before: FileFingerprint | None = None
            with contextlib.suppress(ToolError):
                target = assert_writable_path(str(arguments.get("path", "")), self._root)
                before = fingerprint_file(target, self._root)
            result = await tool.execute(**arguments)
            if target is None or before is None or target == Path(self._root):
                return result
            relative = target.relative_to(self._root).as_posix()
            after = fingerprint_file(target, self._root)
        # The agent resolves paths against its own idea of the workspace root.
        output = result.output.replace(str(target), relative) if result.output else result.output
        snapshot = make_write_snapshot(relative, before, after)
        return ToolResult(
            success=result.success,
            output=output,
            error=result.error,
            metadata={**result.metadata, "write_snapshot": snapshot},
        )

    # ── MCP ──────────────────────────────────────────────────────────────
    def mcp_server(self) -> Server[Any, Any]:
        try:
            package_version = version("nakama-kun")
        except PackageNotFoundError:
            package_version = "0"
        server: Server[Any, Any] = Server("nakama-tools", version=package_version)

        @server.list_tools()  # type: ignore[no-untyped-call, untyped-decorator]
        async def list_tools() -> list[types.Tool]:
            return [
                types.Tool(name=t.name, description=t.description, inputSchema=t.parameters)
                for t in CORE_TOOLS
            ]

        # The SDK checks the arguments against inputSchema before this runs.
        @server.call_tool()  # type: ignore[untyped-decorator]
        async def call_tool(name: str, arguments: dict[str, Any]) -> types.CallToolResult:
            return to_mcp_result(await self.run_tool(name, arguments))

        return server

    def app(self) -> Starlette:
        """The ASGI application: ``/mcp`` for the holder of the token, and ``/healthz``."""
        if not self._config.token:
            raise ValueError("the tool server needs a token for its callers")
        manager = StreamableHTTPSessionManager(
            app=self.mcp_server(),
            # Each request stands alone, so a restart loses no session and the
            # gateway sees one JSON answer per call.
            json_response=True,
            stateless=True,
            security_settings=TransportSecuritySettings(
                enable_dns_rebinding_protection=True,
                allowed_hosts=list(self._config.allowed_hosts),
                allowed_origins=[],  # no browser is a client
            ),
        )

        @contextlib.asynccontextmanager
        async def lifespan(_: Starlette) -> AsyncIterator[None]:
            async with manager.run():
                yield

        return Starlette(
            routes=[
                Route("/healthz", _healthz, methods=["GET"]),
                Route("/mcp", endpoint=_McpEndpoint(manager)),
            ],
            middleware=[Middleware(_RequireToken, token=self._config.token)],
            lifespan=lifespan,
        )


class _RequireToken:
    """Answers 401 to every HTTP request without the token, except ``GET /healthz``."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self._app = app
        self._expected = hashlib.sha256(token.encode("ascii")).digest()

    def _authorized(self, scope: Scope) -> bool:
        values = [value for name, value in scope["headers"] if name.lower() == b"authorization"]
        scheme, _, presented = (values[0] if len(values) == 1 else b"").partition(b" ")
        # Digests have one length, so the comparison time does not depend on the token.
        matches = hmac.compare_digest(hashlib.sha256(presented).digest(), self._expected)
        return matches and scheme.lower() == b"bearer"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or (scope["method"], scope["path"]) == ("GET", "/healthz")
            or self._authorized(scope)
        ):
            await self._app(scope, receive, send)
            return
        # Nothing from the request is logged: anybody can have written it.
        logger.warning("tool server: refused a request without the gateway's token")
        refusal = JSONResponse(
            {"error": "unauthorized"}, 401, headers={"WWW-Authenticate": "Bearer"}
        )
        await refusal(scope, receive, send)


class _McpEndpoint:
    """ASGI endpoint. A class instance, so Starlette passes the request through."""

    def __init__(self, manager: StreamableHTTPSessionManager) -> None:
        self._manager = manager

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self._manager.handle_request(scope, receive, send)


async def _healthz(_: Request) -> JSONResponse:
    return JSONResponse({"status": "ok"})


def to_mcp_result(result: ToolResult) -> types.CallToolResult:
    """The result format of the integration contract."""
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=result.to_content())],
        structuredContent={"schema": RESULT_SCHEMA, **result.model_dump(mode="json")},
        isError=not result.success,
    )
