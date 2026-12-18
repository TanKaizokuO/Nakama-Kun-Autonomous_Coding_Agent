"""``nakama_kun workspace`` commands: register, list, switch and remove project roots.

``wakeup`` and ``web`` call :func:`apply_default_workspace` before they start, so
the default workspace becomes the working directory for the session. With no
default set, the current directory is used, as before.
"""

from __future__ import annotations

import os
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from nakama_kun.workspace.registry import WorkspaceRegistry, WorkspaceRegistryError

workspace_app = typer.Typer(
    name="workspace",
    help="Manage and switch between project roots.",
    no_args_is_help=True,
)

_console = Console()


def apply_default_workspace() -> Path | None:
    """Change into the default workspace root, when one is registered."""
    try:
        root = WorkspaceRegistry.load().default_root()
    except WorkspaceRegistryError as exc:
        _console.print(f"[red]Default workspace is unusable: {exc}[/red]")
        raise typer.Exit(1) from exc
    if root is not None:
        os.chdir(root)
    return root


def _fail(exc: WorkspaceRegistryError) -> typer.Exit:
    _console.print(f"[red]{exc}[/red]")
    return typer.Exit(1)


@workspace_app.command("add", help="Register a project directory under a name.")
def add_workspace(
    name: str = typer.Argument(..., help="Short name, e.g. 'api'."),
    path: str = typer.Argument(".", help="Project directory (default: current)."),
) -> None:
    try:
        root = WorkspaceRegistry.load().add(name, path)
    except WorkspaceRegistryError as exc:
        raise _fail(exc) from exc
    _console.print(f"Added workspace [bold]{name}[/bold] -> {root}")


@workspace_app.command("list", help="List registered workspaces.")
def list_workspaces() -> None:
    try:
        registry = WorkspaceRegistry.load()
    except WorkspaceRegistryError as exc:
        raise _fail(exc) from exc
    if not registry.roots:
        _console.print("No workspaces registered. Add one with 'workspace add <name> <path>'.")
        return
    table = Table(title="Workspaces")
    table.add_column("Name")
    table.add_column("Path")
    table.add_column("Default", justify="center")
    for name, root in sorted(registry.roots.items()):
        table.add_row(name, root, "*" if name == registry.default else "")
    _console.print(table)


@workspace_app.command("use", help="Make a workspace the default for wakeup and web.")
def use_workspace(name: str = typer.Argument(..., help="Registered workspace name.")) -> None:
    try:
        root = WorkspaceRegistry.load().use(name)
    except WorkspaceRegistryError as exc:
        raise _fail(exc) from exc
    _console.print(f"Default workspace is now [bold]{name}[/bold] -> {root}")


@workspace_app.command("current", help="Show the default workspace.")
def current_workspace() -> None:
    try:
        root = WorkspaceRegistry.load().default_root()
    except WorkspaceRegistryError as exc:
        raise _fail(exc) from exc
    if root is None:
        _console.print(f"No default workspace; using the current directory: {Path.cwd()}")
    else:
        _console.print(root)


@workspace_app.command("remove", help="Unregister a workspace. Files are not touched.")
def remove_workspace(name: str = typer.Argument(..., help="Registered workspace name.")) -> None:
    try:
        WorkspaceRegistry.load().remove(name)
    except WorkspaceRegistryError as exc:
        raise _fail(exc) from exc
    _console.print(f"Removed workspace [bold]{name}[/bold].")
