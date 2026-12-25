"""Read secret values: one regular file per secret, no symlinks, no subpaths."""

from __future__ import annotations

import errno
import os
from pathlib import Path

from nakama_kun.secrets_broker.config import (
    MAX_SECRET_BYTES,
    MIN_SECRET_LENGTH,
    is_redactable,
    is_secret_name,
    read_bounded,
)

_REASONS = {
    errno.ENOENT: "no value",
    errno.ELOOP: "symlinks are refused",
    errno.EFBIG: "value is too large",
}


class SecretError(Exception):
    """No usable value. The message never contains any part of a value."""


def _decode(data: bytes) -> str:
    # One trailing newline is an editor artefact; everything else is the secret.
    if data.endswith(b"\n"):
        data = data[:-2] if data.endswith(b"\r\n") else data[:-1]
    if len(data) > MAX_SECRET_BYTES:
        raise SecretError("value is too large")
    if b"\0" in data:
        raise SecretError("value contains a NUL byte")
    try:
        value: str | None = data.decode("utf-8")
    except UnicodeDecodeError:
        value = None
    # Raised outside the handler: a UnicodeDecodeError carries the bytes it failed on.
    if value is None:
        raise SecretError("value is not UTF-8")
    if not is_redactable(value):
        raise SecretError(
            f"value is shorter than {MIN_SECRET_LENGTH} characters and cannot be redacted safely"
        )
    return value


class SecretStore:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def read(self, name: str) -> str:
        if not is_secret_name(name):
            raise SecretError("invalid secret name")
        try:
            dir_fd = os.open(self._directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            try:
                # Two spare bytes for the trailing newline.
                data = read_bounded(
                    name, MAX_SECRET_BYTES + 2, dir_fd=dir_fd, follow_symlinks=False
                )
            finally:
                os.close(dir_fd)
        except OSError as exc:
            raise SecretError(_REASONS.get(exc.errno or 0, "unreadable value")) from None
        return _decode(data)
