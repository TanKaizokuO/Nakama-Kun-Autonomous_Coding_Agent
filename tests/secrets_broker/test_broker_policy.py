from __future__ import annotations

import os
from pathlib import Path

import pytest

from nakama_kun.secrets_broker.policy import (
    MAX_POLICY_BYTES,
    PolicyError,
    load_policy,
    parse_policy,
)


def test_valid_policy() -> None:
    policy = parse_policy(b'{"tools": {"run_command": ["NPM_TOKEN", "PIP_TOKEN"]}}')

    assert policy.allows("run_command", ["NPM_TOKEN"])
    assert policy.allows("run_command", ["NPM_TOKEN", "PIP_TOKEN"])
    assert not policy.allows("run_command", ["NPM_TOKEN", "OTHER"])
    assert not policy.allows("read_file", ["NPM_TOKEN"])
    assert not policy.allows("run_command", [])


@pytest.mark.parametrize(
    "document",
    [
        b"",
        b"{",
        b"\xff\xfe",
        b"null",
        b"[]",
        b"{}",
        b'{"tools": []}',
        b'{"tools": {"run_command": "NPM_TOKEN"}}',
        b'{"tools": {"run_command": [1]}}',
        b'{"tools": {"run_command": [null]}}',
        b'{"tools": {"run_command": {"NPM_TOKEN": true}}}',
        b'{"tools": {"run_command": ["npm_token"]}}',
        b'{"tools": {"run_command": ["NPM_TOKEN\\n"]}}',
        b'{"tools": {"run_command": ["*"]}}',
        b'{"tools": {"*": ["NPM_TOKEN"]}}',
        b'{"tools": {"": ["NPM_TOKEN"]}}',
        b'{"tools": {}, "default": "allow"}',
        b'{"tools": {"run_command": [], "run_command": ["NPM_TOKEN"]}}',
        # One bad entry voids the whole file, not only that entry.
        b'{"tools": {"run_command": ["NPM_TOKEN"], "other": ["bad name"]}}',
        pytest.param(b"[" * 100_000, id="deeply-nested"),
    ],
)
def test_invalid_policy_is_rejected(tmp_path: Path, document: bytes) -> None:
    with pytest.raises(PolicyError):
        parse_policy(document)

    path = tmp_path / "policy.json"
    path.write_bytes(document)
    assert not load_policy(path).allows("run_command", ["NPM_TOKEN"])


def test_unreadable_policy_allows_nothing(tmp_path: Path) -> None:
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    huge = tmp_path / "huge"
    huge.write_bytes(b'{"tools": {}}' + b" " * MAX_POLICY_BYTES)

    for path in (None, tmp_path / "absent", tmp_path, fifo, huge):
        assert load_policy(path).tools == {}
