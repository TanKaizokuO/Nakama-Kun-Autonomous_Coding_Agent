from __future__ import annotations

import questionary
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

from nakama_kun.safety.display import display_paused
from nakama_kun.safety.models import ApprovalProvider, FileChangeProposal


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
            f"'{escape(proposal.file_path.name)}'[/bold yellow]"
        )

        # Highlight the diff
        diff_syntax = Syntax(
            proposal.diff_text,
            "diff",
            theme="monokai",
            line_numbers=False,
            word_wrap=True,
        )

        with display_paused():
            self.console.print(
                Panel(
                    diff_syntax,
                    title=title_str,
                    subtitle=f"Path: {escape(str(proposal.file_path))}",
                    border_style="yellow",
                    padding=(1, 2),
                )
            )

            # Prompt for approval using questionary confirm
            try:
                approved = await questionary.confirm(
                    "Do you approve applying this change?", default=False
                ).ask_async()
            except (KeyboardInterrupt, EOFError):
                approved = False

            if not approved:
                self.console.print("[bold red]✗ Change rejected by user.[/bold red]\n")
            else:
                self.console.print("[bold green]✓ Change approved and applied.[/bold green]\n")

        return bool(approved)


class TerminalCommandApprover:
    """Asks the terminal user to approve an approval-required shell command."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    async def approve_command(self, cmd: str, reason: str) -> bool:
        from nakama_kun.tools.command_policy import redact_command

        with display_paused():
            self.console.print(
                Panel(
                    Text(redact_command(cmd)),  # as written, never read as markup
                    title=f"[bold yellow]Command needs approval: {escape(reason)}[/bold yellow]",
                    border_style="yellow",
                )
            )
            try:
                approved = await questionary.confirm(
                    "Run this command?", default=False
                ).ask_async()
            except (KeyboardInterrupt, EOFError):
                approved = False
        return bool(approved)
