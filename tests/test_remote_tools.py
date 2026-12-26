"""The core tools behind the gateway: the agent side, offline.

The agent's working directory is not the server's workspace, so a tool that ran
in this process would be noticed.
"""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp.types import CallToolResult
from pydantic import SecretStr
from tool_server_support import (
    CREDENTIAL,
    GATEWAY_URL,
    TOOL_TOKEN,
    FakeGateway,
    denied,
    killed,
    on_call,
)

from nakama_kun.ai.exceptions import GatewayRefusedError
from nakama_kun.ai.task_credential import TaskCredentialProvider
from nakama_kun.ai.task_label import task_label
from nakama_kun.orchestration.budget import AccessRefused, TaskBudget, task_budget_scope
from nakama_kun.orchestration.evidence import build_evidence_snapshot
from nakama_kun.orchestration.retry_inputs import inputs_changed, record_failure
from nakama_kun.orchestration.verification import VerificationLayer
from nakama_kun.tool_server.config import ToolServerConfig
from nakama_kun.tool_server.server import ToolServer
from nakama_kun.tools import ToolRouter, build_default_registry
from nakama_kun.tools.registry import ToolRegistry
from nakama_kun.tools.remote import (
    CORE_TOOLS,
    RESULT_SCHEMA,
    RemoteTool,
    RemoteToolSession,
    _to_tool_result,
    remote_core_tools,
)


@dataclass
class Remote:
    router: ToolRouter
    gateway: FakeGateway
    workspace: Path
    agent_dir: Path


@pytest.fixture
def dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    workspace, agent_dir = tmp_path / "server", tmp_path / "agent"
    workspace.mkdir()
    agent_dir.mkdir()
    (workspace / "app.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.chdir(agent_dir)
    monkeypatch.setenv("NAKAMA_TOOLS_URL", GATEWAY_URL)
    monkeypatch.setenv("AGENTLEDGER_CREDENTIAL", CREDENTIAL)
    return workspace, agent_dir


@contextlib.asynccontextmanager
async def _remote(dirs: tuple[Path, Path], online: bool = True) -> AsyncIterator[Remote]:
    workspace, agent_dir = dirs
    app = ToolServer(ToolServerConfig(workspace, allowed_hosts=("tools:*",), token=TOOL_TOKEN)).app()
    async with app.router.lifespan_context(app):
        gateway = FakeGateway(app if online else None)
        session = RemoteToolSession(GATEWAY_URL, 10, gateway)
        registry = ToolRegistry()
        for tool in remote_core_tools(session):
            registry.register(tool)
        try:
            yield Remote(ToolRouter(registry), gateway, workspace, agent_dir)
        finally:
            await session.aclose()


def test_the_registry_holds_only_proxies(dirs: tuple[Path, Path]) -> None:
    registry = build_default_registry(str(dirs[1]))

    assert set(registry.names()) == {t.name for t in CORE_TOOLS}
    for local in CORE_TOOLS:
        proxy = registry.get(local.name)
        assert isinstance(proxy, RemoteTool)
        assert proxy.parameters == local.parameters
        assert proxy.description == local.description


def test_an_invalid_url_does_not_fall_back_to_local_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NAKAMA_TOOLS_URL", "http://user:pw@server:4000/mcp")
    with pytest.raises(ValueError, match="NAKAMA_TOOLS_URL"):
        build_default_registry()


def test_without_the_url_the_tools_run_in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NAKAMA_TOOLS_URL", raising=False)
    assert not isinstance(build_default_registry().get("read_file"), RemoteTool)


@pytest.mark.anyio
async def test_calls_work_on_the_servers_workspace(dirs: tuple[Path, Path]) -> None:
    async with _remote(dirs) as remote:
        read = await remote.router.dispatch("read_file", {"path": "app.py"})
        write = await remote.router.dispatch("write_file", {"path": "new.py", "content": "y\n"})
        missing = await remote.router.dispatch("read_file", {"path": "missing.py"})

    assert (read.success, read.output) == (True, "x = 1\n")
    assert write.success
    assert (remote.workspace / "new.py").read_text(encoding="utf-8") == "y\n"
    assert list(remote.agent_dir.iterdir()) == []
    assert write.metadata["write_snapshot"] == {
        "path": "new.py",
        "before": {"exists": False, "sha256": None},
        "after": {"exists": True, "sha256": hashlib.sha256(b"y\n").hexdigest()},
        "source": "tool_server",
    }
    assert not missing.success and missing.error


@pytest.mark.anyio
async def test_the_router_does_not_look_at_a_local_file_of_the_same_name(
    dirs: tuple[Path, Path],
) -> None:
    (dirs[1] / "app.py").write_text("the agent's own file\n", encoding="utf-8")
    async with _remote(dirs) as remote:
        result = await remote.router.dispatch("write_file", {"path": "app.py", "content": "z\n"})

    before = result.metadata["write_snapshot"]["before"]
    assert before == {"exists": True, "sha256": hashlib.sha256(b"x = 1\n").hexdigest()}
    assert (dirs[1] / "app.py").read_text(encoding="utf-8") == "the agent's own file\n"


@pytest.mark.anyio
async def test_a_search_brings_the_count_of_withheld_credential_files(dirs: tuple[Path, Path]) -> None:
    async with _remote(dirs) as remote:
        clean = await remote.router.dispatch("search_files", {"query": "x"})
        (remote.workspace / ".env").write_text("TOKEN=x\n", encoding="utf-8")
        found = await remote.router.dispatch("search_files", {"query": "x"})

    assert clean.metadata == {}
    assert found.metadata == {"withheld_credential_files": 1}
    assert "Withheld 1 credential file(s)" in (found.output or "")
    assert ".env" not in (found.output or "")


@pytest.mark.parametrize("sent", [0, -1, True, "1", 1.0, [".env"], None])
def test_a_withheld_count_that_is_not_a_positive_integer_is_dropped(sent: Any) -> None:
    data = {
        "schema": RESULT_SCHEMA, "success": True, "output": "x", "error": None,
        "metadata": {"withheld_credential_files": sent, "names": [".env"]},
    }
    result = CallToolResult(content=[], structuredContent=data, isError=False)
    assert _to_tool_result("search_files", result).metadata == {}


def test_only_a_search_can_bring_a_withheld_count() -> None:
    data = {
        "schema": RESULT_SCHEMA, "success": True, "output": "x", "error": None,
        "metadata": {"withheld_credential_files": 2},
    }
    result = CallToolResult(content=[], structuredContent=data, isError=False)
    assert _to_tool_result("read_file", result).metadata == {}
    assert _to_tool_result("search_files", result).metadata == {"withheld_credential_files": 2}


# ── headers ──────────────────────────────────────────────────────────────────


@pytest.mark.anyio
async def test_each_call_carries_the_credential_and_the_labels_of_its_task(
    dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    replaced = "agl_" + "1" * 64
    async with _remote(dirs) as remote:
        with task_label("task-one", "someone"):
            await remote.router.dispatch("read_file", {"path": "app.py"})
        monkeypatch.setenv("AGENTLEDGER_CREDENTIAL", replaced)
        with task_label("task-two", "someone"):
            await remote.router.dispatch("read_file", {"path": "app.py"})

    first, second = (request.headers for request, _ in remote.gateway.calls())
    assert first["x-agentledger-credential"] == CREDENTIAL
    assert second["x-agentledger-credential"] == replaced
    assert first["x-agentledger-session"] == "task-one"
    assert second["x-agentledger-session"] == "task-two"
    assert "someone" not in first["x-agentledger-user"]
    for request, message in remote.gateway.requests:
        assert request.headers["x-agentledger-credential"] in (CREDENTIAL, replaced)
        assert "nakama_kun/call" not in str(message)


@pytest.mark.anyio
async def test_each_task_uses_its_own_tool_credential_on_a_shared_connection(
    dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NAKAMA_CREDENTIAL_ISSUER_URL", "http://issuer.test:8770")
    monkeypatch.setenv("NAKAMA_USER_LABEL_KEY", "label-key")
    revoked: set[str] = set()
    leases = 0

    def issuer(request: httpx.Request) -> httpx.Response:
        nonlocal leases
        if request.method == "DELETE":
            revoked.add("tool-" + request.url.path.rsplit("/", 1)[1])
            return httpx.Response(204)
        leases += 1
        lease = {
            "lease_id": str(leases),
            "credential": f"model-{leases}",
            "tool_credential": f"tool-{leases}",
            "heartbeat_secs": 60,
        }
        return httpx.Response(201, json=lease)

    provider = TaskCredentialProvider(
        "http://issuer.test:8770", SecretStr("t"), httpx.MockTransport(issuer)
    )
    late: list[str] = []

    async with _remote(dirs) as remote:
        forward = remote.gateway.handle_async_request

        async def guarded(request: httpx.Request) -> httpx.Response:
            sent = request.headers["x-agentledger-credential"]
            if sent in revoked:
                late.append(f"{request.method} {sent}")
                return httpx.Response(401, json={"error": "unauthorized", "code": 401})
            return await forward(request)

        monkeypatch.setattr(remote.gateway, "handle_async_request", guarded)

        for task in ("task-one", "task-two"):
            scope = {"task_id": task, "user": "u", "wire": "openai", "model": "m", "tools": []}
            with task_label(task, "someone"):
                async with provider.scope(**scope):
                    result = await remote.router.dispatch("read_file", {"path": "app.py"})
            assert result.success, result.error

        sent_so_far = len(remote.gateway.requests)
        outside = await remote.router.dispatch("list_files", {"path": "."})
        assert not outside.success
        assert "outside a task" in (outside.error or "")
        assert len(remote.gateway.requests) == sent_so_far

    calls = [request.headers for request, _ in remote.gateway.calls()]
    assert [headers["x-agentledger-credential"] for headers in calls] == ["tool-1", "tool-2"]
    assert [headers["x-agentledger-session"] for headers in calls] == ["task-one", "task-two"]
    assert not [entry for entry in late if entry.startswith("POST")]
    # Neither the static credential nor the one for models reaches the tool route.
    used = {request.headers["x-agentledger-credential"] for request, _ in remote.gateway.requests}
    assert used <= {"tool-1", "tool-2"}


@pytest.mark.anyio
async def test_without_a_credential_nothing_is_sent(
    dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AGENTLEDGER_CREDENTIAL")
    async with _remote(dirs) as remote:
        result = await remote.router.dispatch("read_file", {"path": "app.py"})

    assert not result.success
    assert "AGENTLEDGER_CREDENTIAL" in (result.error or "")
    assert remote.gateway.requests == []


@pytest.mark.anyio
@pytest.mark.parametrize("status", [301, 302, 307, 308])
async def test_a_redirect_is_not_followed(dirs: tuple[Path, Path], status: int) -> None:
    async with _remote(dirs) as remote:
        remote.gateway.answer = on_call(
            lambda _: httpx.Response(status, headers={"location": "http://evil.example/mcp"})
        )
        result = await remote.router.dispatch("write_file", {"path": "a.py", "content": "x"})

    assert not result.success
    assert len(remote.gateway.calls()) == 1
    assert {str(request.url) for request, _ in remote.gateway.requests} == {GATEWAY_URL}


# ── failures ─────────────────────────────────────────────────────────────────


@pytest.mark.anyio
async def test_an_unreachable_server_fails_the_call(dirs: tuple[Path, Path]) -> None:
    async with _remote(dirs, online=False) as remote:
        write = await remote.router.dispatch("write_file", {"path": "a.py", "content": "x"})
        command = await remote.router.dispatch("run_command", {"cmd": "python --version"})

    for result in (write, command):
        assert not result.success
        assert "TOOL_SERVER_ERROR" in (result.error or "")
        assert result.metadata == {}
    assert list(remote.agent_dir.iterdir()) == []


@pytest.mark.anyio
async def test_a_failed_call_is_not_resent_and_the_next_one_works(dirs: tuple[Path, Path]) -> None:
    async with _remote(dirs) as remote:
        remote.gateway.answer = on_call(lambda _: httpx.Response(502, text="bad gateway"))
        failed = await remote.router.dispatch("read_file", {"path": "app.py"})
        sent = len(remote.gateway.calls())
        remote.gateway.answer = lambda _: None
        later = await remote.router.dispatch("read_file", {"path": "app.py"})

    assert not failed.success and "502" in (failed.error or "")
    assert sent == 1
    assert later.success


@pytest.mark.anyio
@pytest.mark.parametrize(
    "structured",
    [
        None,
        {"schema": "other/v1", "success": True, "output": "ok"},
        {"schema": "nakama.tool-result/v1", "success": "yes", "output": "ok"},
        {"schema": "nakama.tool-result/v1", "success": False, "output": "ok"},
    ],
)
async def test_an_answer_in_another_format_is_a_failure(
    dirs: tuple[Path, Path], structured: dict[str, Any] | None
) -> None:
    def answer(message: dict[str, Any]) -> httpx.Response:
        result: dict[str, Any] = {"content": [{"type": "text", "text": "ok"}], "isError": False}
        if structured is not None:
            result["structuredContent"] = structured
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": result})

    async with _remote(dirs) as remote:
        remote.gateway.answer = on_call(answer)
        result = await remote.router.dispatch("read_file", {"path": "app.py"})

    assert not result.success


@pytest.mark.anyio
@pytest.mark.parametrize("path", ["/etc/passwd", "../other.py", "", None])
async def test_a_snapshot_with_an_unsafe_path_is_dropped(
    dirs: tuple[Path, Path], path: str | None
) -> None:
    state = {"exists": True, "sha256": "0" * 64}

    def answer(message: dict[str, Any]) -> httpx.Response:
        snapshot = {"path": path, "before": state, "after": state}
        result = {
            "content": [{"type": "text", "text": "ok"}],
            "isError": False,
            "structuredContent": {
                "schema": "nakama.tool-result/v1", "success": True, "output": "ok",
                "error": None, "metadata": {"write_snapshot": snapshot},
            },
        }
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": result})

    async with _remote(dirs) as remote:
        remote.gateway.answer = on_call(answer)
        result = await remote.router.dispatch("write_file", {"path": "a.py", "content": "x"})

    assert result.metadata == {}


# ── denial and kill ──────────────────────────────────────────────────────────


@pytest.mark.anyio
async def test_a_denied_call_fails_and_is_not_sent_again_in_the_task(
    dirs: tuple[Path, Path],
) -> None:
    arguments = {"path": "a.py", "content": "x"}
    async with _remote(dirs) as remote:
        remote.gateway.answer = on_call(denied)
        with task_label("task-one"):
            first = await remote.router.dispatch("write_file", arguments)
            again = await remote.router.dispatch("write_file", dict(reversed(arguments.items())))
            sent_for_one = len(remote.gateway.calls())
            await remote.router.dispatch("write_file", {**arguments, "path": "b.py"})
        with task_label("task-two"):
            await remote.router.dispatch("write_file", arguments)

    assert not first.success
    assert "TOOL_DENIED" in (first.error or "") and "not allowed here" in (first.error or "")
    assert again.error == first.error
    assert sent_for_one == 1
    assert len(remote.gateway.calls()) == 3
    assert not (remote.workspace / "a.py").exists()
    assert list(remote.agent_dir.iterdir()) == []


@pytest.mark.anyio
@pytest.mark.parametrize("during", ["call", "handshake"])
async def test_a_kill_ends_the_task(dirs: tuple[Path, Path], during: str) -> None:
    async with _remote(dirs) as remote:
        remote.gateway.answer = on_call(killed) if during == "call" else killed
        with task_budget_scope(TaskBudget()) as budget, pytest.raises(AccessRefused):
            await remote.router.dispatch("write_file", {"path": "a.py", "content": "x"})

    assert budget.outcome == "access_refused:agent_blocked"
    assert not (remote.workspace / "a.py").exists()


@pytest.mark.anyio
async def test_a_kill_without_a_budget_is_raised_as_well(dirs: tuple[Path, Path]) -> None:
    async with _remote(dirs) as remote:
        remote.gateway.answer = on_call(killed)
        with pytest.raises(GatewayRefusedError):
            await remote.router.dispatch("read_file", {"path": "app.py"})


# ── evidence without the files ───────────────────────────────────────────────


async def _recorded(remote: Remote, path: str, content: str) -> dict[str, Any]:
    """The entry the executor records for a write."""
    arguments = {"path": path, "content": content}
    result = await remote.router.dispatch("write_file", arguments)
    return {
        "tool": "write_file",
        "arguments": arguments,
        "success": result.success,
        "content": result.to_content(),
        **result.metadata,
    }


def _snapshot(remote: Remote, results: list[dict[str, Any]], **extra: Any) -> dict[str, str]:
    state = {"goal": "Build the feature", "tool_results": results, **extra}
    evidence = build_evidence_snapshot(state, str(remote.agent_dir))
    return {a.path: a.state for a in evidence.artifacts}


@pytest.mark.anyio
async def test_evidence_comes_from_the_server_not_the_local_disk(dirs: tuple[Path, Path]) -> None:
    async with _remote(dirs) as remote:
        results = [
            await _recorded(remote, "new.py", "a"),
            await _recorded(remote, "app.py", "x = 2\n"),
        ]
        reverted = [*results, await _recorded(remote, "app.py", "x = 1\n")]
    # A local file must not count as a required artifact.
    (remote.agent_dir / "wanted.py").write_text("local", encoding="utf-8")

    assert _snapshot(remote, results) == {"new.py": "created", "app.py": "overwritten"}
    assert _snapshot(remote, reverted) == {"new.py": "created", "app.py": "reverted"}
    assert _snapshot(remote, results, required_artifacts=["wanted.py"])["wanted.py"] == "unverified"


@pytest.mark.anyio
async def test_verification_shows_content_only_if_the_server_confirmed_it(
    dirs: tuple[Path, Path],
) -> None:
    async with _remote(dirs) as remote:
        confirmed = await _recorded(remote, "new.py", "print('new')\n")
    changed = {**confirmed, "arguments": {"path": "new.py", "content": "something else"}}
    unconfirmed = {k: v for k, v in confirmed.items() if k != "write_snapshot"}

    def artifact(entry: dict[str, Any]) -> Any:
        state: Any = {"goal": "g", "tool_results": [entry]}
        report = VerificationLayer(str(remote.agent_dir)).run(state)
        [found] = [*report.files_created, *report.files_modified]
        return found

    assert artifact(confirmed).exists
    assert artifact(confirmed).content_snippet == "print('new')\n"
    assert artifact(changed).exists
    assert "something else" not in artifact(changed).content_snippet
    assert not artifact(unconfirmed).exists


@pytest.mark.anyio
async def test_a_failed_call_may_be_repeated_after_a_remote_change(dirs: tuple[Path, Path]) -> None:
    arguments = {"cmd": "pytest"}
    async with _remote(dirs) as remote:
        written = await _recorded(remote, "app.py", "x = 2\n")
    command = {"tool": "run_command", "arguments": {"cmd": "ls"}, "success": True, "content": ""}

    attempt = record_failure("run_command", "sig", arguments, "failed", remote.agent_dir, [])

    assert not inputs_changed(attempt, remote.agent_dir, [])
    assert inputs_changed(attempt, remote.agent_dir, [written])
    assert inputs_changed(attempt, remote.agent_dir, [command])
