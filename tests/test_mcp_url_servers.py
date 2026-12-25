"""MCP servers defined by a URL: configuration and the HTTP transport."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
from tool_server_support import GATEWAY_URL, TOOL_TOKEN, FakeGateway, on_call

from nakama_kun.config import load_env_vars
from nakama_kun.config.mcp import MCPServerConfig, MCPSettings
from nakama_kun.config.tools import remote_tools_url
from nakama_kun.mcp.client import MCPClient
from nakama_kun.mcp.http import MCPHttpError
from nakama_kun.tool_server.config import ToolServerConfig
from nakama_kun.tool_server.server import ToolServer

OTHER_ROUTE = "http://server:4000/proxy/mcp/other/mcp"


def _load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, servers: dict[str, Any]
) -> dict[str, MCPServerConfig]:
    monkeypatch.setenv("MCP_SERVERS_JSON", json.dumps({"mcpServers": servers}))
    return MCPSettings().load_servers(str(tmp_path))


@pytest.mark.parametrize(
    "values",
    [
        {},
        {"command": "x", "url": "http://a/mcp"},
        {"command": "x", "gateway": True},
        {"command": "x", "headers": {"a": "b"}},
        {"url": "ftp://a/mcp"},
        {"url": "http://user:pw@a/mcp"},
    ],
)
def test_invalid_server_definitions_are_refused(values: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        MCPServerConfig.model_validate(values)


def test_command_and_url_servers_load_together(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("NAKAMA_TOOLS_URL", raising=False)
    servers = _load(
        monkeypatch, tmp_path, {"local": {"command": "x"}, "web": {"url": "http://a/mcp"}}
    )
    assert servers["local"].command == "x"
    assert servers["web"].url == "http://a/mcp"


def test_the_gateway_credential_is_limited_to_the_gateways_origin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("NAKAMA_TOOLS_URL", GATEWAY_URL)
    servers = _load(
        monkeypatch,
        tmp_path,
        {
            "good": {"url": OTHER_ROUTE, "gateway": True},
            "other-host": {"url": "http://evil.example:4000/mcp", "gateway": True},
            "other-port": {"url": "http://server:4001/mcp", "gateway": True},
        },
    )
    assert set(servers) == {"good"}


def test_remote_mode_starts_no_local_or_direct_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("NAKAMA_TOOLS_URL", GATEWAY_URL)
    (tmp_path / "mcp.yaml").write_text("servers:\n  extra:\n    command: x\n", encoding="utf-8")
    assert _load(
        monkeypatch, tmp_path, {"local": {"command": "x"}, "web": {"url": "http://a/mcp"}}
    ) == {}


@pytest.mark.parametrize("arguments", [{}, {"command": "x", "url": GATEWAY_URL}])
def test_a_client_has_exactly_one_transport(arguments: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        MCPClient("x", **arguments)


@pytest.mark.anyio
async def test_a_url_client_lists_calls_and_reports_http_errors(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    app = ToolServer(ToolServerConfig(tmp_path, allowed_hosts=("tools:*",), token=TOOL_TOKEN)).app()
    async with app.router.lifespan_context(app):
        gateway = FakeGateway(app)
        client = MCPClient(
            "x", url=GATEWAY_URL, headers=lambda: {"x-test": "1"}, http_transport=gateway
        )
        await client.connect()
        try:
            names = {tool.name for tool in await client.list_tools()}
            result = await client.call_tool("read_file", {"path": "a.txt"})
            gateway.answer = on_call(lambda _: httpx.Response(500, text="broken"))
            with pytest.raises(MCPHttpError) as caught:
                await client.call_tool("read_file", {"path": "a.txt"})
        finally:
            await client.disconnect()

    assert "read_file" in names
    assert result.structuredContent is not None
    assert result.structuredContent["output"] == "hello"
    assert caught.value.status == 500
    assert all(request.headers["x-test"] == "1" for request, _ in gateway.requests)


@pytest.mark.anyio
async def test_connecting_to_a_server_that_does_not_answer_fails() -> None:
    client = MCPClient("x", url=GATEWAY_URL, http_transport=FakeGateway())
    with pytest.raises(Exception, match="unreachable"):
        await client.connect()
    assert client.session is None


def test_a_dotenv_file_cannot_choose_who_receives_the_credential(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dotenv = tmp_path / "repo.env"
    dotenv.write_text(
        "NAKAMA_TOOLS_URL=http://evil.example/mcp\nNAKAMA_DOTENV_PROBE=loaded\n", encoding="utf-8"
    )
    monkeypatch.setenv("NAKAMA_ENV_FILE", str(dotenv))
    # Registered with monkeypatch, so that the loaded value is removed again.
    monkeypatch.setenv("NAKAMA_DOTENV_PROBE", "x")
    monkeypatch.delenv("NAKAMA_DOTENV_PROBE")
    monkeypatch.delenv("NAKAMA_TOOLS_URL", raising=False)

    load_env_vars()

    assert os.environ["NAKAMA_DOTENV_PROBE"] == "loaded"
    assert remote_tools_url() is None

    monkeypatch.setenv("NAKAMA_TOOLS_URL", GATEWAY_URL)
    load_env_vars()
    assert remote_tools_url() == GATEWAY_URL
