from __future__ import annotations

from rich.console import Console, Group
from rich.markup import escape
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

from nakama_kun.safety.display import display_paused
from nakama_kun.safety.models import ApprovalProvider, FileChangeProposal
from nakama_kun.safety.prompt import ask_approval, visible_text


class TerminalApprovalProvider(ApprovalProvider):
    """Renders a unified diff in the terminal and prompts the user for y/n confirmation."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    async def request_approval(self, proposal: FileChangeProposal) -> bool:
        """Draws a beautiful diff and prompts the user to approve the change."""
        self.console.print()
        
        # Determine title details based on change type
        title_str = (
            f"[bold yellow]⚠️ Proposed Change: {proposal.change_type.upper()} "
            f"'{escape(visible_text(proposal.file_path.name, keep=''))}'[/bold yellow]"
        )

        # Highlight the diff
        diff_syntax = Syntax(
            visible_text(proposal.diff_text),
            "diff",
            theme="monokai",
            line_numbers=False,
            word_wrap=True,
        )

        with display_paused():
            self.console.print(
                Panel(
                    # In the body, because a long title or subtitle is cut.
                    Group(Text(f"Path: {visible_text(str(proposal.file_path), keep='')}\n"), diff_syntax),
                    title=title_str,
                    border_style="yellow",
                    padding=(1, 2),
                )
            )

            approved = await ask_approval("Do you approve applying this change?")

            if not approved:
                self.console.print("[bold red]✗ Change rejected by user.[/bold red]\n")
            else:
                self.console.print("[bold green]✓ Change approved and applied.[/bold green]\n")

        return approved


class TerminalCommandApprover:
    """Asks the terminal user to approve an approval-required shell command."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    async def approve_command(self, cmd: str, reason: str) -> bool:
        with display_paused():
            self.console.print(
                Panel(
                    # The whole command, unredacted: a mask can hide a part that would run.
                    Text(f"{visible_text(cmd)}\n\nReason: {visible_text(reason, keep='')}"),
                    title="[bold yellow]Command needs approval[/bold yellow]",
                    border_style="yellow",
                )
            )
            return await ask_approval("Run this command?")
