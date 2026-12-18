"""Named project roots that Nakama-kun can switch between.

The registry is a small JSON file in the user's config directory
(``$NAKAMA_CONFIG_DIR``, else ``~/.config/nakama_kun``). It maps a short name to
an absolute directory and records which one is the default. ``wakeup`` and
``web`` start in the default root; without one they keep using the current
directory, as before.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class WorkspaceRegistryError(ValueError):
    """Raised for an invalid name, a missing directory, or an unknown workspace."""


def registry_path() -> Path:
    """Return the registry file, honouring ``NAKAMA_CONFIG_DIR``."""
    override = os.environ.get("NAKAMA_CONFIG_DIR")
    base = Path(override) if override else Path.home() / ".config" / "nakama_kun"
    return base / "workspaces.json"


@dataclass
class WorkspaceRegistry:
    """Workspace names mapped to absolute directories, plus the default name."""

    path: Path
    roots: dict[str, str] = field(default_factory=dict)
    default: str | None = None

    @classmethod
    def load(cls, path: Path | None = None) -> WorkspaceRegistry:
        target = path or registry_path()
        if not target.exists():
            return cls(path=target)
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise WorkspaceRegistryError(f"Corrupt workspace registry {target}: {exc}") from exc
        if not isinstance(data, dict):
            raise WorkspaceRegistryError(f"Corrupt workspace registry {target}: not a JSON object.")
        return cls(
            path=target,
            roots=dict(data.get("workspaces", {})),
            default=data.get("default"),
        )

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"default": self.default, "workspaces": self.roots}
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def add(self, name: str, directory: str | Path) -> Path:
        """Register ``directory`` under ``name``; the first entry becomes the default."""
        _check_name(name)
        if name in self.roots:
            raise WorkspaceRegistryError(f"Workspace '{name}' already exists.")
        resolved = _existing_dir(directory)
        self.roots[name] = str(resolved)
        if self.default is None:
            self.default = name
        self.save()
        return resolved

    def remove(self, name: str) -> None:
        if name not in self.roots:
            raise WorkspaceRegistryError(f"Unknown workspace '{name}'.")
        del self.roots[name]
        if self.default == name:
            self.default = None
        self.save()

    def use(self, name: str) -> Path:
        """Make ``name`` the default workspace; the default changes only if its directory exists."""
        if name not in self.roots:
            raise WorkspaceRegistryError(f"Unknown workspace '{name}'.")
        resolved = _existing_dir(self.roots[name])
        self.default = name
        self.save()
        return resolved

    def default_root(self) -> Path | None:
        """Directory of the default workspace, or ``None`` when none is set."""
        if self.default is None:
            return None
        return _existing_dir(self.roots[self.default])


def _check_name(name: str) -> None:
    if not _NAME_PATTERN.fullmatch(name):
        raise WorkspaceRegistryError(
            "Workspace names use letters, digits, '.', '_' or '-' "
            "and start with a letter or digit."
        )


def _existing_dir(directory: str | Path) -> Path:
    resolved = Path(directory).expanduser().resolve()
    if not resolved.is_dir():
        raise WorkspaceRegistryError(f"Not a directory: {resolved}")
    return resolved
