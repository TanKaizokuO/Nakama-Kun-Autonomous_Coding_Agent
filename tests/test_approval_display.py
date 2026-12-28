"""Approval questions must not be painted over by Agent Mode's live dashboard."""

from __future__ import annotations

import asyncio
import io
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import questionary
import rich
from rich.console import Console

import nakama_kun.modes.agent_mode as agent_mode
from nakama_kun.mcp.tool import MCPTool
from nakama_kun.tools import ToolRegistry

ALT_SCREEN_ON = "\x1b[?1049h"
ALT_SCREEN_OFF = "\x1b[?1049l"
DASHBOARD = "Workflow Execution Graph"
ANSWERS: dict[str, Any] = {
    "yes": True,
    "no": False,
    "ctrl-c": None,  # what questionary returns for Ctrl-C
    "eof": EOFError(),
    "error": RuntimeError("prompt broke"),
    "cancelled": asyncio.CancelledError(),  # a task deadline while the user thinks
}
PROMPTS = ("file change", "command", "mcp tool", "mcp tool without provider")


class _Terminal:
    """A fake terminal shared by the dashboard and the approval prompts."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.output = io.StringIO()
        self.console = self.new_console()
        monkeypatch.setattr(rich, "_console", self.console)  # the one Live draws on
        monkeypatch.setattr(agent_mode, "console", self.console)
        self.answer: Any = False
        self.asked: list[SimpleNamespace] = []
        monkeypatch.setattr(questionary, "confirm", self._confirm)

    def new_console(self) -> Console:
        return Console(
            file=self.output, force_terminal=True, width=120, height=40, _environ={}
        )

    def dashboard_up(self) -> bool:
        return self.console.is_alt_screen and bool(self.console._live_stack)

    def _confirm(self, question: str, default: bool, auto_enter: bool) -> Any:
        assert default is False and auto_enter is False
        up_when_built = self.dashboard_up()  # prompt_toolkit binds stdout here

        async def ask_async() -> Any:
            self.asked.append(
                SimpleNamespace(
                    dashboard_up=up_when_built or self.dashboard_up(),
                    screen=self.output.getvalue(),
                )
            )
            if isinstance(self.answer, BaseException):
                raise self.answer
            return self.answer

        return SimpleNamespace(ask_async=ask_async)


async def _ask(kind: str, mode: Any, terminal: _Terminal) -> bool:
    if kind == "file change":
        mode.approval_provider.console = terminal.new_console()
        proposal = mode.safety_manager.propose_change("notes.txt", "DIFF-MARKER\n")
        return await mode.approval_provider.request_approval(proposal)
    if kind == "command":
        mode.command_approver.console = terminal.new_console()
        return await mode.command_approver.approve_command(
            "pip install DIFF-MARKER", "package install"
        )
    provider = None if kind == "mcp tool without provider" else mode.approval_provider
    if provider is not None:
        provider.console = terminal.new_console()
    client = MagicMock()
    client.name = "external"
    tool = MCPTool(client, "write_note", "write_note", "", {}, provider)
    return await tool._request_approval({"text": "DIFF-MARKER"})


def _run_in_dashboard(
    monkeypatch: pytest.MonkeyPatch, terminal: _Terminal, during_task: Any
) -> None:
    """Run ``during_task(mode)`` as a graph node under the interactive dashboard."""

    class _Graph:
        async def astream(self, *args: Any, **kwargs: Any) -> Any:
            await during_task(mode)
            yield {"final_response": {"final_response": "done"}}

    monkeypatch.setattr(
        "nakama_kun.orchestration.runner.compile_agent_graph", lambda *a, **k: _Graph()
    )
    monkeypatch.setattr("nakama_kun.rag.get_retriever", lambda *a, **k: None)
    chat_service = MagicMock()
    chat_service.provider.settings.model = "test-model"
    mode = agent_mode.AgentMode(
        chat_service, ToolRegistry(), workspace_root=os.environ["WORKSPACE_ROOT"]
    )
    monkeypatch.delenv("PYTEST_CURRENT_TEST")  # take the interactive branch
    assert asyncio.run(mode._agent_loop("Edit the notes", [])) == "done"


@pytest.mark.parametrize("answer", ANSWERS)
@pytest.mark.parametrize("kind", PROMPTS)
def test_dashboard_is_paused_while_asking_and_comes_back(
    monkeypatch: pytest.MonkeyPatch, kind: str, answer: str
) -> None:
    terminal = _Terminal(monkeypatch)
    terminal.answer = ANSWERS[answer]

    async def during_task(mode: Any) -> None:
        assert terminal.dashboard_up()
        try:
            approved: Any = await _ask(kind, mode, terminal)
        except (RuntimeError, asyncio.CancelledError) as exc:
            approved = exc

        # Fails closed exactly as before: only an explicit yes approves.
        if answer == "yes":
            assert approved is True
        elif kind == "mcp tool without provider" and answer in ("eof", "error"):
            assert approved is False
        elif answer in ("error", "cancelled"):
            assert approved is ANSWERS[answer]
        else:
            assert approved is False

        [question] = terminal.asked
        assert not question.dashboard_up, "the dashboard can paint over the question"
        # The details were printed after the dashboard left the screen.
        on_screen = question.screen.rsplit(ALT_SCREEN_OFF, 1)[-1]
        assert ALT_SCREEN_ON not in on_screen
        if kind != "mcp tool without provider":  # that fallback shows only the name
            assert "DIFF-MARKER" in on_screen

        assert terminal.dashboard_up()
        since = terminal.output.getvalue()[len(question.screen) :]
        assert DASHBOARD in since.rsplit(ALT_SCREEN_ON, 1)[-1], "not redrawn"
        live = terminal.console._live_stack[0]
        assert live._refresh_thread is not None and live._refresh_thread.is_alive()
        assert live.vertical_overflow == "ellipsis"

    _run_in_dashboard(monkeypatch, terminal, during_task)
    assert not terminal.console.is_alt_screen


def test_dashboard_pauses_again_for_every_later_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = _Terminal(monkeypatch)

    async def during_task(mode: Any) -> None:
        for kind in PROMPTS:
            await _ask(kind, mode, terminal)
            assert terminal.dashboard_up()
        assert [q.dashboard_up for q in terminal.asked] == [False] * len(PROMPTS)

    _run_in_dashboard(monkeypatch, terminal, during_task)


def test_nested_questions_resume_only_after_the_last_one() -> None:
    from nakama_kun.safety.display import display_paused, pausable_display

    calls: list[str] = []
    with pausable_display(lambda: calls.append("pause"), lambda: calls.append("resume")):
        with display_paused():
            with pytest.raises(ValueError), display_paused():
                raise ValueError
            assert calls == ["pause"]
        assert calls == ["pause", "resume"]
    with display_paused():  # no display registered: nothing to do
        pass
    assert calls == ["pause", "resume"]


@pytest.mark.parametrize(
    "command", ["echo '[red]' > a", "cat app/[id]/page.tsx", "echo [/]"]
)
def test_command_is_shown_exactly_as_written(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    from nakama_kun.safety.terminal import TerminalCommandApprover

    terminal = _Terminal(monkeypatch)
    approver = TerminalCommandApprover(terminal.new_console())
    asyncio.run(approver.approve_command(command, "needs a look"))
    assert command in terminal.asked[0].screen


def test_bracketed_path_is_shown_in_the_file_change_panel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from nakama_kun.safety.manager import SafetyManager
    from nakama_kun.safety.terminal import TerminalApprovalProvider

    terminal = _Terminal(monkeypatch)
    proposal = SafetyManager(tmp_path).propose_change("[id].tsx", "x\n")
    console = Console(file=terminal.output, width=300)
    asyncio.run(TerminalApprovalProvider(console).request_approval(proposal))
    assert str(tmp_path / "[id].tsx") in terminal.asked[0].screen
    assert "'[id].tsx'" in terminal.asked[0].screen
