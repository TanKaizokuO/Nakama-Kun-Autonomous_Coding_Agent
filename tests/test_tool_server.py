"""The tool server: the core tools over MCP, offline."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import signal
import socket
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from mcp import types
from mcp.shared.memory import create_connected_server_and_client_session
from tool_server_support import TOOL_TOKEN

from nakama_kun.tool_server.__main__ import _exit_at_once, main
from nakama_kun.tool_server.config import ToolServerConfig, ToolServerConfigError
from nakama_kun.tool_server.server import ToolServer
from nakama_kun.tools import ReadFileTool, RunCommandTool, WriteFileTool

SECRET = "s3cr3t-value-0123456789"


class FakeSecrets:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.asked: list[tuple[str, tuple[str, ...]]] = []

    async def fetch(self, tool: str, names: Sequence[str]) -> dict[str, str]:
        self.asked.append((tool, tuple(names)))
        if self.error is not None:
            raise self.error
        return {name: SECRET for name in names}

    def redact(self, text: str) -> str:
        return text.replace(SECRET, "***")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    (root / "app.py").write_text("print('hello')\n", encoding="utf-8")
    return root


async def _call(server: ToolServer, name: str, arguments: dict[str, Any]) -> types.CallToolResult:
    async with create_connected_server_and_client_session(server.mcp_server()) as session:
        return await session.call_tool(name, arguments)


def _data(result: types.CallToolResult) -> dict[str, Any]:
    data = result.structuredContent
    assert data is not None
    assert data["schema"] == "nakama.tool-result/v1"
    assert data["success"] is not result.isError
    return data


@pytest.mark.anyio
async def test_lists_the_core_tools_with_their_own_schemas(workspace: Path) -> None:
    server = ToolServer(ToolServerConfig(workspace))
    async with create_connected_server_and_client_session(server.mcp_server()) as session:
        tools = {t.name: t for t in (await session.list_tools()).tools}

    assert set(tools) == {
        "read_file", "write_file", "list_files", "search_files", "run_command",
    }
    for local in (ReadFileTool, WriteFileTool, RunCommandTool):
        assert tools[local.name].inputSchema == local.parameters


@pytest.mark.anyio
async def test_reads_lists_and_searches_the_workspace(workspace: Path) -> None:
    server = ToolServer(ToolServerConfig(workspace))

    assert _data(await _call(server, "read_file", {"path": "app.py"}))["output"] == "print('hello')\n"
    assert "app.py" in _data(await _call(server, "list_files", {}))["output"]
    assert "app.py:1" in _data(await _call(server, "search_files", {"query": "hello"}))["output"]


@pytest.mark.anyio
async def test_a_write_reports_fingerprints_and_a_relative_path(workspace: Path) -> None:
    server = ToolServer(ToolServerConfig(workspace))
    before = hashlib.sha256((workspace / "app.py").read_bytes()).hexdigest()

    data = _data(await _call(server, "write_file", {"path": "app.py", "content": "x = 1\n"}))

    assert (workspace / "app.py").read_text(encoding="utf-8") == "x = 1\n"
    assert data["metadata"]["write_snapshot"] == {
        "path": "app.py",
        "before": {"exists": True, "sha256": before},
        "after": {"exists": True, "sha256": hashlib.sha256(b"x = 1\n").hexdigest()},
    }
    assert str(workspace) not in data["output"]


@pytest.mark.anyio
@pytest.mark.parametrize("name", ["read_file", "write_file", "list_files", "search_files"])
@pytest.mark.parametrize("route", ["parent", "absolute", "symlink"])
async def test_paths_outside_the_workspace_are_refused(
    workspace: Path, tmp_path: Path, name: str, route: str
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private.txt").write_text("private text", encoding="utf-8")
    (workspace / "link").symlink_to(outside, target_is_directory=True)
    base = {"parent": "../outside", "absolute": str(outside), "symlink": "link"}[route]
    is_file_tool = name in ("read_file", "write_file")
    arguments = {"path": f"{base}/private.txt" if is_file_tool else base}
    if name == "write_file":
        arguments["content"] = "changed"
    if name == "search_files":
        arguments["query"] = "private"

    result = await _call(ToolServer(ToolServerConfig(workspace)), name, arguments)

    data = _data(result)
    assert result.isError
    assert "outside the workspace" in data["error"]
    assert "private text" not in str(data)
    assert data["metadata"] == {}
    assert (outside / "private.txt").read_text(encoding="utf-8") == "private text"


@pytest.mark.anyio
async def test_git_metadata_is_not_writable(workspace: Path) -> None:
    server = ToolServer(ToolServerConfig(workspace, approvals="gateway"))

    result = await _call(server, "write_file", {"path": ".git/hooks/pre-commit", "content": "x"})

    assert result.isError
    assert not (workspace / ".git").exists()


@pytest.mark.anyio
async def test_unknown_tools_and_arguments_are_errors(workspace: Path) -> None:
    server = ToolServer(ToolServerConfig(workspace))

    assert (await _call(server, "delete_everything", {})).isError
    assert (await _call(server, "read_file", {"path": "app.py", "extra": 1})).isError
    assert (await _call(server, "read_file", {})).isError


@pytest.mark.anyio
async def test_approvals_decide_only_about_commands_that_need_approval(workspace: Path) -> None:
    # A network client is neither allowed nor denied by the command policy.
    needs_approval = {"cmd": "curl --version"}
    denied = {"cmd": "sudo id"}
    deny = ToolServer(ToolServerConfig(workspace, approvals="deny"))
    gateway = ToolServer(ToolServerConfig(workspace, approvals="gateway"))

    refused = _data(await _call(deny, "run_command", needs_approval))
    accepted = _data(await _call(gateway, "run_command", needs_approval))

    assert "APPROVAL_REQUIRED" in refused["error"]
    assert "APPROVAL_REQUIRED" not in (accepted["error"] or "")
    for server in (deny, gateway):
        assert "POLICY_DENIED" in _data(await _call(server, "run_command", denied))["error"]


@pytest.mark.anyio
async def test_a_command_timeout_is_a_failed_result(workspace: Path) -> None:
    (workspace / "wait.py").write_text("import time; time.sleep(30)\n", encoding="utf-8")
    server = ToolServer(ToolServerConfig(workspace, approvals="gateway"))

    data = _data(await _call(server, "run_command", {"cmd": "python3 wait.py", "timeout": 1}))

    assert "timed out" in data["error"]


# ── secrets ──────────────────────────────────────────────────────────────────


def _with_secrets(workspace: Path) -> ToolServerConfig:
    return ToolServerConfig(
        workspace,
        approvals="gateway",
        broker_url="http://broker:8780",
        broker_token_file=workspace / "unused",
        secret_names=("NPM_TOKEN",),
    )


@pytest.mark.anyio
async def test_a_command_gets_its_secrets_and_its_output_is_redacted(workspace: Path) -> None:
    (workspace / "show.py").write_text(
        "import os\nt = os.environ['NPM_TOKEN']\nprint(len(t), t)\n", encoding="utf-8"
    )
    secrets = FakeSecrets()

    data = _data(
        await _call(ToolServer(_with_secrets(workspace), secrets), "run_command", {"cmd": "python3 show.py"})
    )

    assert secrets.asked == [("run_command", ("NPM_TOKEN",))]
    assert json.loads(data["output"])["stdout"] == f"{len(SECRET)} ***\n"


@pytest.mark.anyio
async def test_a_secret_cut_by_the_output_limit_does_not_leak(workspace: Path) -> None:
    (workspace / "show.py").write_text(
        "import os\nt = os.environ['NPM_TOKEN']\nprint('a' * 7990 + t + 'b' * 600000)\n",
        encoding="utf-8",
    )
    server = ToolServer(_with_secrets(workspace), FakeSecrets())

    data = _data(await _call(server, "run_command", {"cmd": "python3 show.py"}))

    stdout = json.loads(data["output"])["stdout"]
    assert "truncated" in stdout
    assert SECRET[:4] not in stdout


@pytest.mark.anyio
async def test_no_command_runs_when_the_broker_does_not_answer(workspace: Path) -> None:
    (workspace / "touch.py").write_text("open('ran', 'w').close()\n", encoding="utf-8")
    server = ToolServer(_with_secrets(workspace), FakeSecrets(ConnectionError("no answer")))

    data = _data(await _call(server, "run_command", {"cmd": "python3 touch.py"}))

    assert "SECRETS_UNAVAILABLE" in data["error"]
    assert not (workspace / "ran").exists()


@pytest.mark.anyio
async def test_a_refused_command_fetches_no_secret(workspace: Path) -> None:
    secrets = FakeSecrets()

    await _call(ToolServer(_with_secrets(workspace), secrets), "run_command", {"cmd": "sudo id"})

    assert secrets.asked == []


@pytest.mark.anyio
async def test_a_fetched_secret_is_redacted_from_file_reads(workspace: Path) -> None:
    (workspace / "out.txt").write_text(f"token={SECRET}", encoding="utf-8")
    server = ToolServer(_with_secrets(workspace), FakeSecrets())

    data = _data(await _call(server, "read_file", {"path": "out.txt"}))

    assert data["output"] == "token=***"


def test_a_configured_broker_without_a_client_is_refused(workspace: Path) -> None:
    with pytest.raises(ValueError, match="broker"):
        ToolServer(_with_secrets(workspace))


# ── HTTP ─────────────────────────────────────────────────────────────────────

_LIST = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
_ACCEPT = {"accept": "application/json, text/event-stream"}
_TOKEN = {"authorization": f"Bearer {TOOL_TOKEN}"}


def _http_config(workspace: Path) -> ToolServerConfig:
    return ToolServerConfig(
        workspace, approvals="gateway", allowed_hosts=("tools:*",), token=TOOL_TOKEN
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("host", "status"),
    [("tools:8765", 200), ("evil.example:8765", 421), ("tools.evil.example:8765", 421)],
)
async def test_only_allowed_hosts_reach_the_mcp_endpoint(
    workspace: Path, host: str, status: int
) -> None:
    app = ToolServer(_http_config(workspace)).app()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=f"http://{host}") as http,
    ):
        answer = await http.post("/mcp", json=_LIST, headers={**_ACCEPT, **_TOKEN})
        browser = await http.post(
            "/mcp", json=_LIST, headers={**_ACCEPT, **_TOKEN, "origin": "http://evil.example"}
        )

    assert answer.status_code == status
    assert browser.status_code in (403, 421)


@pytest.mark.anyio
async def test_healthz(workspace: Path) -> None:
    app = ToolServer(_http_config(workspace)).app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8765"
    ) as http:
        answer = await http.get("/healthz")

    assert (answer.status_code, answer.json()) == (200, {"status": "ok"})


# ── configuration ────────────────────────────────────────────────────────────


@pytest.fixture
def token_file(tmp_path: Path) -> Path:
    path = tmp_path / "token"
    path.write_text(TOOL_TOKEN + "\n", encoding="utf-8")
    return path


def test_config_defaults(workspace: Path, token_file: Path) -> None:
    config = ToolServerConfig.from_env(
        {"NAKAMA_TOOLS_WORKSPACE": str(workspace), "NAKAMA_TOOLS_TOKEN_FILE": str(token_file)}
    )

    assert config == ToolServerConfig(workspace.resolve(), token=TOOL_TOKEN)
    assert TOOL_TOKEN not in repr(config)
    assert (config.host, config.port, config.approvals) == ("127.0.0.1", 8765, "deny")
    assert config.allowed_hosts == ("127.0.0.1:*", "localhost:*")


@pytest.mark.parametrize(
    "extra",
    [
        {"NAKAMA_TOOLS_WORKSPACE": ""},
        {"NAKAMA_TOOLS_WORKSPACE": "relative"},
        {"NAKAMA_TOOLS_WORKSPACE": "/"},
        {"NAKAMA_TOOLS_WORKSPACE": "/does/not/exist"},
        {"NAKAMA_TOOLS_PORT": "0"},
        {"NAKAMA_TOOLS_PORT": "http"},
        {"NAKAMA_TOOLS_APPROVALS": "allow"},
        {"NAKAMA_TOOLS_ALLOWED_HOSTS": "*"},
        {"NAKAMA_TOOLS_BROKER_URL": "http://broker:8780"},
        {"NAKAMA_TOOLS_SECRET_NAMES": "NPM_TOKEN"},
        {"NAKAMA_TOOLS_TOKEN_FILE": ""},
        {"NAKAMA_TOOLS_TOKEN_FILE": "/does/not/exist"},
        {"NAKAMA_TOOLS_TOKEN_FILE": os.devnull},
    ],
)
def test_unsafe_or_incomplete_settings_stop_the_start(
    workspace: Path, token_file: Path, extra: dict[str, str]
) -> None:
    good = {"NAKAMA_TOOLS_WORKSPACE": str(workspace), "NAKAMA_TOOLS_TOKEN_FILE": str(token_file)}
    ToolServerConfig.from_env(good)

    with pytest.raises(ToolServerConfigError):
        ToolServerConfig.from_env({**good, **extra})


@pytest.mark.parametrize("text", ["", "short", "two words " * 8])
def test_a_weak_token_stops_the_start(workspace: Path, token_file: Path, text: str) -> None:
    token_file.write_text(text, encoding="utf-8")

    with pytest.raises(ToolServerConfigError, match="NAKAMA_TOOLS_TOKEN_FILE"):
        ToolServerConfig.from_env(
            {"NAKAMA_TOOLS_WORKSPACE": str(workspace), "NAKAMA_TOOLS_TOKEN_FILE": str(token_file)}
        )


def test_main_refuses_bad_settings_and_ignores_env_files(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Set through monkeypatch first, so that what main() writes is undone.
    monkeypatch.setenv("NAKAMA_ENV_FILE", str(workspace / ".env"))
    monkeypatch.delenv("NAKAMA_TOOLS_WORKSPACE", raising=False)

    with pytest.raises(SystemExit) as stopped:
        main()

    assert stopped.value.code == 2
    assert "NAKAMA_TOOLS_WORKSPACE" in capsys.readouterr().err
    assert os.environ["NAKAMA_ENV_FILE"] == os.devnull


def test_main_does_not_start_without_the_broker_token(
    workspace: Path,
    token_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("NAKAMA_ENV_FILE", os.devnull)
    monkeypatch.setenv("NAKAMA_TOOLS_WORKSPACE", str(workspace))
    monkeypatch.setenv("NAKAMA_TOOLS_TOKEN_FILE", str(token_file))
    monkeypatch.setenv("NAKAMA_TOOLS_BROKER_URL", "http://broker:8780")
    monkeypatch.setenv("NAKAMA_TOOLS_BROKER_TOKEN_FILE", str(tmp_path / "missing"))
    monkeypatch.setattr("uvicorn.Server.run", lambda *a, **k: pytest.fail("the server started"))

    with pytest.raises(SystemExit) as stopped:
        main()

    assert stopped.value.code == 2
    assert "broker" in capsys.readouterr().err


def test_process_1_ends_at_once_on_a_signal(monkeypatch: pytest.MonkeyPatch) -> None:
    codes: list[int] = []
    monkeypatch.setattr("os._exit", codes.append)

    _exit_at_once(signal.SIGTERM, None)

    assert codes == [0]


# ── the gateway's token ──────────────────────────────────────────────────────

_WRITE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/call",
    "params": {"name": "write_file", "arguments": {"path": "proof.txt", "content": "x"}},
}

# What a command tries: no token, a wrong one, and whatever it finds in its environment.
_ATTACK = """
import json, os, urllib.error, urllib.request

url, body = open("url.txt").read(), json.dumps(json.load(open("write.json"))).encode()
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def post(token):
    headers = {"content-type": "application/json", "accept": "application/json, text/event-stream"}
    if token is not None:
        headers["authorization"] = "Bearer " + token
    try:
        return opener.open(urllib.request.Request(url, body, headers), timeout=5).status
    except urllib.error.HTTPError as error:
        return error.code

print(json.dumps({"none": post(None), "wrong": post("0" * 64), "environment": dict(os.environ)}))
"""


def test_the_http_application_needs_a_token(workspace: Path) -> None:
    with pytest.raises(ValueError, match="token"):
        ToolServer(ToolServerConfig(workspace)).app()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "headers",
    [
        [],
        [("authorization", "")],
        [("authorization", "Bearer")],
        [("authorization", "Bearer ")],
        [("authorization", f"Bearer {TOOL_TOKEN[:-1]}")],
        [("authorization", f"Bearer {TOOL_TOKEN}x")],
        [("authorization", f"Bearer {TOOL_TOKEN.upper()}")],
        [("authorization", f"Basic {TOOL_TOKEN}")],
        [("authorization", TOOL_TOKEN)],
        [("authorization", f"Bearer {TOOL_TOKEN}"), ("authorization", "Bearer other")],
        [("x-agentledger-credential", TOOL_TOKEN)],
    ],
)
async def test_a_call_without_the_token_is_refused_and_not_run(
    workspace: Path, headers: list[tuple[str, str]]
) -> None:
    app = ToolServer(_http_config(workspace)).app()
    accept = list(_ACCEPT.items())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://tools:8765"
        ) as http,
    ):
        refused = await http.post("/mcp", json=_WRITE, headers=accept + headers)
        listing = await http.post("/mcp", json=_LIST, headers=accept + headers)
        ran = (workspace / "proof.txt").exists()
        # Control: the same call with the token is carried out.
        accepted = await http.post("/mcp", json=_WRITE, headers={**_ACCEPT, **_TOKEN})

    assert (refused.status_code, refused.json()) == (401, {"error": "unauthorized"})
    assert refused.headers["www-authenticate"] == "Bearer"
    assert listing.status_code == 401
    assert not ran
    assert accepted.status_code == 200
    assert accepted.json()["result"]["isError"] is False
    assert (workspace / "proof.txt").exists()


@pytest.mark.anyio
async def test_only_the_health_check_is_open(workspace: Path) -> None:
    app = ToolServer(_http_config(workspace)).app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://tools:8765"
    ) as http:
        statuses = [
            (await http.request(method, path)).status_code
            for method, path in (
                ("GET", "/healthz"), ("POST", "/healthz"), ("GET", "/healthz/"), ("GET", "/mcp"),
                ("DELETE", "/mcp"), ("GET", "/"),
            )
        ]

    assert statuses == [200, 401, 401, 401, 401, 401]


@contextlib.asynccontextmanager
async def _listening(server: ToolServer) -> AsyncIterator[str]:
    """The server on a real port of this machine; yields the URL of ``/mcp``."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        web = uvicorn.Server(uvicorn.Config(server.app(), access_log=False, log_level="warning"))
        running = asyncio.create_task(web.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(10):
                while not web.started:
                    assert not running.done(), "the server did not start"
                    await asyncio.sleep(0.02)
            yield f"http://127.0.0.1:{sock.getsockname()[1]}/mcp"
        finally:
            web.should_exit = True
            await running


@pytest.mark.anyio
async def test_an_approved_command_cannot_call_the_server_itself(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As in the stack, where the wrapper puts the place of the token in the environment.
    monkeypatch.setenv("NAKAMA_TOOLS_TOKEN_FILE", "/proc/self/fd/9")
    (workspace / "write.json").write_text(json.dumps(_WRITE), encoding="utf-8")
    (workspace / "attack.py").write_text(_ATTACK, encoding="utf-8")
    config = ToolServerConfig(
        workspace, approvals="gateway", allowed_hosts=("127.0.0.1:*",), token=TOOL_TOKEN
    )
    server = ToolServer(config)
    async with _listening(server) as url:
        (workspace / "url.txt").write_text(url, encoding="utf-8")
        result = await server.run_tool("run_command", {"cmd": "python3 attack.py"})
        ran = (workspace / "proof.txt").exists()
        # Control: the port answers the holder of the token.
        async with httpx.AsyncClient(trust_env=False) as http:
            accepted = await http.post(url, json=_WRITE, headers={**_ACCEPT, **_TOKEN})

    assert result.success, result.error
    found = json.loads(json.loads(result.output or "")["stdout"])
    assert (found["none"], found["wrong"]) == (401, 401)
    assert not ran
    assert "PATH" in found["environment"]
    assert not [name for name in found["environment"] if name.startswith("NAKAMA_TOOLS_")]
    assert TOOL_TOKEN not in json.dumps(found)
    assert accepted.status_code == 200
    assert (workspace / "proof.txt").exists()
