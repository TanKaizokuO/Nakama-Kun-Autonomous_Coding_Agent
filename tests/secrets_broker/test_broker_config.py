from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from nakama_kun.secrets_broker import __main__ as entry
from nakama_kun.secrets_broker.config import BrokerConfig, ConfigError, read_token_file

TOKEN = "test-broker-token-0123456789abcdef"


def _env(tmp_path: Path, token: str = TOKEN + "\n") -> dict[str, str]:
    token_file = tmp_path / "token"
    token_file.write_text(token)
    (tmp_path / "secrets").mkdir(exist_ok=True)
    return {
        "NAKAMA_BROKER_TOKEN_FILE": str(token_file),
        "NAKAMA_BROKER_SECRETS_DIR": str(tmp_path / "secrets"),
    }


def test_defaults(tmp_path: Path) -> None:
    config = BrokerConfig.from_env(_env(tmp_path))

    assert (config.host, config.port) == ("127.0.0.1", 8766)
    assert config.token == TOKEN
    assert config.policy_file is None
    assert TOKEN not in repr(config)


@pytest.mark.parametrize(
    "token",
    ["", "   \n", "a" * 31, "a" * 20 + " " + "b" * 20, "é" * 40, "a" * 5000],
    ids=["empty", "blank", "short", "spaces", "non-ascii", "oversized"],
)
def test_weak_token_is_refused(tmp_path: Path, token: str) -> None:
    with pytest.raises(ConfigError) as caught:
        BrokerConfig.from_env(_env(tmp_path, token))

    assert not token.strip() or token.strip() not in str(caught.value)


@pytest.mark.parametrize(
    "missing", ["NAKAMA_BROKER_TOKEN_FILE", "NAKAMA_BROKER_SECRETS_DIR"]
)
def test_required_settings(tmp_path: Path, missing: str) -> None:
    env = _env(tmp_path)
    del env[missing]

    with pytest.raises(ConfigError):
        BrokerConfig.from_env(env)


@pytest.mark.parametrize("port", ["zero", "0", "-1", "65536"])
def test_bad_port(tmp_path: Path, port: str) -> None:
    with pytest.raises(ConfigError):
        BrokerConfig.from_env(_env(tmp_path) | {"NAKAMA_BROKER_PORT": port})


def test_token_file_that_is_a_directory(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        read_token_file(tmp_path)


def test_main_refuses_to_start_without_a_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[object] = []
    monkeypatch.setattr(entry.uvicorn, "run", lambda *a, **k: started.append(a))
    monkeypatch.delenv("NAKAMA_BROKER_TOKEN_FILE", raising=False)

    assert entry.main() == 2
    assert not started


def test_main_runs_without_access_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: dict[str, Any] = {}
    monkeypatch.setattr(entry.uvicorn, "run", lambda app, **k: started.update(k))
    for name, value in _env(tmp_path).items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("NAKAMA_BROKER_HOST", raising=False)
    monkeypatch.delenv("NAKAMA_BROKER_PORT", raising=False)

    assert entry.main() == 0
    assert started["access_log"] is False
    assert (started["host"], started["port"]) == ("127.0.0.1", 8766)
