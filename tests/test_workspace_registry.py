from __future__ import annotations

from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from nakama_kun.cli.workspace_cmd import apply_default_workspace, workspace_app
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


def test_failed_use_leaves_the_previous_default_in_place(tmp_path: Path) -> None:
    registry_file = tmp_path / "workspaces.json"
    api = _project(tmp_path, "api")
    web = _project(tmp_path, "web")
    registry = WorkspaceRegistry.load(registry_file)
    registry.add("api", api)
    registry.add("web", web)
    web.rmdir()

    with pytest.raises(WorkspaceRegistryError):
        registry.use("web")

    reloaded = WorkspaceRegistry.load(registry_file)
    assert reloaded.default == "api"
    assert reloaded.default_root() == api.resolve()


@pytest.mark.parametrize("payload", ["{ not json", "[1, 2]"])
def test_corrupt_registry_is_reported_as_a_registry_error(tmp_path: Path, payload: str) -> None:
    registry_file = tmp_path / "workspaces.json"
    registry_file.write_text(payload, encoding="utf-8")

    with pytest.raises(WorkspaceRegistryError):
        WorkspaceRegistry.load(registry_file)


def test_launch_reports_a_corrupt_registry_instead_of_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "workspaces.json").write_text("{ not json", encoding="utf-8")
    monkeypatch.setenv("NAKAMA_CONFIG_DIR", str(config_dir))
    monkeypatch.chdir(tmp_path)

    with pytest.raises(typer.Exit):
        apply_default_workspace()


def test_workspace_list_reports_a_corrupt_registry_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "workspaces.json").write_text("{ not json", encoding="utf-8")
    monkeypatch.setenv("NAKAMA_CONFIG_DIR", str(config_dir))

    result = CliRunner().invoke(workspace_app, ["list"])

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "Corrupt workspace registry" in result.output
