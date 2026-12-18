from __future__ import annotations

from pathlib import Path

import pytest

from nakama_kun.cli.workspace_cmd import apply_default_workspace
from nakama_kun.workspace.registry import WorkspaceRegistry, WorkspaceRegistryError


def _project(root: Path, name: str) -> Path:
    path = root / name
    path.mkdir()
    return path


def test_first_workspace_is_default_and_later_ones_do_not_change_it(tmp_path: Path) -> None:
    registry_file = tmp_path / "config" / "workspaces.json"
    api = _project(tmp_path, "api")
    web = _project(tmp_path, "web")

    registry = WorkspaceRegistry.load(registry_file)
    registry.add("api", api)
    registry.add("web", web)

    reloaded = WorkspaceRegistry.load(registry_file)
    assert reloaded.default == "api"
    assert reloaded.default_root() == api.resolve()


def test_use_switches_the_default_and_persists(tmp_path: Path) -> None:
    registry_file = tmp_path / "workspaces.json"
    api = _project(tmp_path, "api")
    web = _project(tmp_path, "web")
    registry = WorkspaceRegistry.load(registry_file)
    registry.add("api", api)
    registry.add("web", web)

    registry.use("web")

    assert WorkspaceRegistry.load(registry_file).default_root() == web.resolve()


def test_invalid_names_missing_directories_and_duplicates_are_rejected(tmp_path: Path) -> None:
    registry = WorkspaceRegistry.load(tmp_path / "workspaces.json")
    api = _project(tmp_path, "api")
    registry.add("api", api)

    with pytest.raises(WorkspaceRegistryError):
        registry.add("../escape", api)
    with pytest.raises(WorkspaceRegistryError):
        registry.add("missing", tmp_path / "does-not-exist")
    with pytest.raises(WorkspaceRegistryError):
        registry.add("api", api)


def test_removing_the_default_leaves_no_default(tmp_path: Path) -> None:
    registry = WorkspaceRegistry.load(tmp_path / "workspaces.json")
    registry.add("api", _project(tmp_path, "api"))

    registry.remove("api")

    assert registry.default is None
    assert registry.default_root() is None
    with pytest.raises(WorkspaceRegistryError):
        registry.remove("api")


def test_launch_changes_into_the_default_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "config"
    api = _project(tmp_path, "api")
    monkeypatch.setenv("NAKAMA_CONFIG_DIR", str(config_dir))
    monkeypatch.chdir(tmp_path)
    WorkspaceRegistry.load().add("api", api)

    root = apply_default_workspace()

    assert root == api.resolve()
    assert Path.cwd().resolve() == api.resolve()
