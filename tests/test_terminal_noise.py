"""Library warnings and server logs that must stay off the user's screen."""

from __future__ import annotations

import asyncio
import sys
import warnings
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def test_building_the_agent_graph_warns_nothing() -> None:
    from nakama_kun.orchestration.workflow import build_agent_graph

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        build_agent_graph(MagicMock(), MagicMock(), MagicMock(), MagicMock())


@pytest.mark.parametrize("server", ["filesystem", "github", "browser", "postgres"])
def test_builtin_mcp_server_does_not_log_each_request(
    server: str, tmp_path: Path
) -> None:
    async def list_tools() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", f"nakama_kun.mcp.servers.{server}"],
            env={"WORKSPACE_ROOT": str(tmp_path), "NAKAMA_LOG_DIR": str(tmp_path)},
        )
        with log.open("w") as errlog:
            async with stdio_client(params, errlog=errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    assert (await session.list_tools()).tools

    log = tmp_path / "server.stderr"
    asyncio.run(asyncio.wait_for(list_tools(), 60))
    assert "Processing request" not in log.read_text()
