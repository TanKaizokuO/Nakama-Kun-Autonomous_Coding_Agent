"""Broker settings, limits shared with the client, and bounded file reads."""

from __future__ import annotations

import errno
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

# Always use fullmatch: with "^...$" a trailing newline would be accepted.
SECRET_NAME = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
TOOL_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,63}")

# A shorter value cannot be replaced in tool output without also hitting ordinary text.
MIN_SECRET_LENGTH = 8
MAX_SECRET_BYTES = 32 * 1024
MAX_NAMES = 32
MIN_TOKEN_LENGTH = 32
MAX_TOKEN_BYTES = 4096

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8766


class ConfigError(Exception):
    """The broker cannot start. The message never contains a token or a value."""


def is_secret_name(name: object) -> bool:
    return isinstance(name, str) and SECRET_NAME.fullmatch(name) is not None


def is_redactable(value: str) -> bool:
    return len(value.strip()) >= MIN_SECRET_LENGTH


def read_bounded(
    path: str | Path,
    limit: int,
    *,
    dir_fd: int | None = None,
    follow_symlinks: bool = True,
) -> bytes:
    """Read a regular file of at most *limit* bytes, or raise OSError.

    O_NONBLOCK keeps a FIFO from blocking the open; it is then rejected as non-regular.
    """
    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC
    if not follow_symlinks:
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, dir_fd=dir_fd)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "not a regular file")
        data = bytearray()
        while len(data) <= limit:
            chunk = os.read(fd, limit + 1 - len(data))
            if not chunk:
                return bytes(data)
            data.extend(chunk)
        raise OSError(errno.EFBIG, "file too large")
    finally:
        os.close(fd)


def read_token_file(path: Path) -> str:
    """Return the bearer token in *path*; surrounding whitespace is ignored."""
    try:
        token = read_bounded(path, MAX_TOKEN_BYTES).strip()
    except OSError as exc:
        raise ConfigError(
            f"cannot read the token file ({type(exc).__name__})"
        ) from None
    if len(token) < MIN_TOKEN_LENGTH:
        raise ConfigError(f"the token must be at least {MIN_TOKEN_LENGTH} characters")
    if not all(33 <= byte <= 126 for byte in token):
        raise ConfigError("the token must be printable ASCII without spaces")
    return token.decode("ascii")


@dataclass(frozen=True)
class BrokerConfig:
    token: str = field(repr=False)
    secrets_dir: Path
    policy_file: Path | None = None
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> BrokerConfig:
        env = os.environ if env is None else env
        token_file = env.get("NAKAMA_BROKER_TOKEN_FILE", "")
        if not token_file:
            raise ConfigError("NAKAMA_BROKER_TOKEN_FILE is not set")
        secrets_dir = env.get("NAKAMA_BROKER_SECRETS_DIR", "")
        if not secrets_dir or not Path(secrets_dir).is_dir():
            raise ConfigError("NAKAMA_BROKER_SECRETS_DIR is not a directory")
        raw_port = env.get("NAKAMA_BROKER_PORT", "") or str(DEFAULT_PORT)
        try:
            port = int(raw_port)
        except ValueError:
            raise ConfigError("NAKAMA_BROKER_PORT is not a number") from None
        if not 1 <= port <= 65535:
            raise ConfigError("NAKAMA_BROKER_PORT is out of range")
        policy_file = env.get("NAKAMA_BROKER_POLICY_FILE", "")
        return cls(
            token=read_token_file(Path(token_file)),
            secrets_dir=Path(secrets_dir),
            policy_file=Path(policy_file) if policy_file else None,
            host=env.get("NAKAMA_BROKER_HOST", "") or DEFAULT_HOST,
            port=port,
        )
