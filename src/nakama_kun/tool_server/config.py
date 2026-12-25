"""Settings of the tool server.

Read from the process environment only. A ``.env`` file is never read: the
nearest one could belong to the workspace, which the agent can write.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

Approvals = Literal["deny", "gateway"]

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_ALLOWED_HOSTS = ("127.0.0.1:*", "localhost:*")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ToolServerConfigError(ValueError):
    """The server must not start with these settings."""


def _items(raw: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(item.strip() for item in raw.split(",") if item.strip()))


@dataclass(frozen=True)
class ToolServerConfig:
    """What the server may touch and who may reach it."""

    workspace: Path
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    allowed_hosts: tuple[str, ...] = DEFAULT_ALLOWED_HOSTS
    # What happens to a command that needs approval. "gateway": it runs, because
    # the gateway has already held and approved the call.
    approvals: Approvals = "deny"
    broker_url: str | None = None
    broker_token_file: Path | None = None
    # Secrets put into the environment of every command.
    secret_names: tuple[str, ...] = ()
    # What every request must carry as a bearer token. The gateway holds the same value.
    # Without one the HTTP application is refused.
    token: str = field(default="", repr=False)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ToolServerConfig:
        source = os.environ if env is None else env

        def value(name: str) -> str:
            return source.get(f"NAKAMA_TOOLS_{name}", "").strip()

        raw_workspace = value("WORKSPACE")
        if not raw_workspace:
            raise ToolServerConfigError("NAKAMA_TOOLS_WORKSPACE is required.")
        workspace = Path(raw_workspace)
        if not workspace.is_absolute() or not workspace.is_dir():
            raise ToolServerConfigError(
                "NAKAMA_TOOLS_WORKSPACE must be the absolute path of an existing directory."
            )
        workspace = workspace.resolve()
        if workspace == Path(workspace.anchor):
            raise ToolServerConfigError("NAKAMA_TOOLS_WORKSPACE must not be the root directory.")

        raw_port = value("PORT") or str(DEFAULT_PORT)
        if not raw_port.isascii() or not raw_port.isdigit() or not 0 < int(raw_port) < 65536:
            raise ToolServerConfigError("NAKAMA_TOOLS_PORT must be a port number.")

        allowed_hosts = _items(value("ALLOWED_HOSTS")) or DEFAULT_ALLOWED_HOSTS
        if any(host.startswith("*") for host in allowed_hosts):
            raise ToolServerConfigError(
                "NAKAMA_TOOLS_ALLOWED_HOSTS must name hosts; only the port may be '*'."
            )

        approvals = value("APPROVALS").lower() or "deny"
        if approvals not in ("deny", "gateway"):
            raise ToolServerConfigError("NAKAMA_TOOLS_APPROVALS must be 'deny' or 'gateway'.")

        # Imported here: the package loads settings, and __main__ must turn .env loading off first.
        from nakama_kun.secrets_broker.config import ConfigError, read_token_file

        raw_token_file = value("TOKEN_FILE")
        if not raw_token_file:
            raise ToolServerConfigError(
                "NAKAMA_TOOLS_TOKEN_FILE is required: the file with the token that the gateway sends."
            )
        try:
            token = read_token_file(Path(raw_token_file))
        except ConfigError as exc:
            raise ToolServerConfigError(f"NAKAMA_TOOLS_TOKEN_FILE: {exc}") from None

        broker_url, token_file = value("BROKER_URL"), value("BROKER_TOKEN_FILE")
        if bool(broker_url) != bool(token_file):
            raise ToolServerConfigError(
                "NAKAMA_TOOLS_BROKER_URL and NAKAMA_TOOLS_BROKER_TOKEN_FILE must be set together."
            )
        secret_names = _items(value("SECRET_NAMES"))
        if any(_ENV_NAME.fullmatch(name) is None for name in secret_names):
            raise ToolServerConfigError(
                "NAKAMA_TOOLS_SECRET_NAMES must be a comma-separated list of variable names."
            )
        if secret_names and not broker_url:
            raise ToolServerConfigError(
                "NAKAMA_TOOLS_SECRET_NAMES needs a secrets broker (NAKAMA_TOOLS_BROKER_URL)."
            )

        return cls(
            workspace=workspace,
            host=value("HOST") or DEFAULT_HOST,
            port=int(raw_port),
            allowed_hosts=allowed_hosts,
            approvals=cast(Approvals, approvals),
            broker_url=broker_url or None,
            broker_token_file=Path(token_file) if token_file else None,
            secret_names=secret_names,
            token=token,
        )
