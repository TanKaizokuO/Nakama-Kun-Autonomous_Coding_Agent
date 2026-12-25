from __future__ import annotations

import os
from pathlib import Path

import pytest

from nakama_kun.secrets_broker.config import MAX_SECRET_BYTES
from nakama_kun.secrets_broker.store import SecretError, SecretStore


@pytest.fixture
def directory(tmp_path: Path) -> Path:
    path = tmp_path / "secrets"
    path.mkdir()
    return path


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        (b"fake-value-1", "fake-value-1"),
        (b"fake-value-1\n", "fake-value-1"),
        (b"fake-value-1\r\n", "fake-value-1"),
        (b"fake-value-1\n\n", "fake-value-1\n"),
        (b"  fake value 1  ", "  fake value 1  "),
        (b"line-one-1\nline-two-2\n", "line-one-1\nline-two-2"),
    ],
)
def test_reads_value(directory: Path, stored: bytes, expected: str) -> None:
    (directory / "NPM_TOKEN").write_bytes(stored)

    assert SecretStore(directory).read("NPM_TOKEN") == expected


@pytest.mark.parametrize(
    "name",
    [
        "",
        ".",
        "..",
        "../policy",
        "A/B",
        "/etc/passwd",
        "npm_token",
        "1TOKEN",
        "_TOKEN",
        "TOKEN.txt",
        "TOKEN\n",
        "TOKEN\0",
        "A" * 65,
    ],
)
def test_bad_names_never_reach_the_filesystem(directory: Path, name: str) -> None:
    (directory.parent / "policy").write_text("outside-the-directory")

    with pytest.raises(SecretError, match="invalid secret name"):
        SecretStore(directory).read(name)


@pytest.mark.parametrize("inside", [True, False])
def test_symlinks_are_refused(directory: Path, inside: bool) -> None:
    target = (directory if inside else directory.parent) / "REAL"
    target.write_text("fake-linked-value")
    (directory / "LINKED").symlink_to(target)

    with pytest.raises(SecretError, match="symlink"):
        SecretStore(directory).read("LINKED")


def test_only_regular_files(directory: Path) -> None:
    (directory / "A_DIR").mkdir()
    os.mkfifo(directory / "A_FIFO")

    for name in ("A_DIR", "A_FIFO", "ABSENT"):
        with pytest.raises(SecretError):
            SecretStore(directory).read(name)


@pytest.mark.parametrize(
    "stored",
    [
        b"",
        b"\n",
        b"short12",
        b"short12\n",
        b"            ",
        b"ab      ",
        b"fake\0value-with-nul",
        b"\xff\xfe\xfd fake-binary",
        pytest.param(b"x" * (MAX_SECRET_BYTES + 1), id="one-over"),
        pytest.param(b"x" * (MAX_SECRET_BYTES * 2), id="far-over"),
    ],
)
def test_unusable_values(directory: Path, stored: bytes) -> None:
    (directory / "BAD").write_bytes(stored)

    with pytest.raises(SecretError) as caught:
        SecretStore(directory).read("BAD")

    # Nothing chained that could carry the bytes.
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__ or caught.value.__context__ is None
    text = stored.decode("latin-1").strip()
    assert len(text) < 4 or text not in str(caught.value)


def test_size_boundaries(directory: Path) -> None:
    (directory / "BIG").write_bytes(b"x" * MAX_SECRET_BYTES + b"\r\n")
    (directory / "SMALL").write_bytes(b"12345678")

    assert len(SecretStore(directory).read("BIG")) == MAX_SECRET_BYTES
    assert SecretStore(directory).read("SMALL") == "12345678"
