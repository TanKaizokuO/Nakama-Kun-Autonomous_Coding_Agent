"""``nakama-tools``: start the tool server."""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

from nakama_kun.tool_server.config import ToolServerConfig, ToolServerConfigError

if TYPE_CHECKING:
    from nakama_kun.tool_server.server import SecretsClient


def _secrets_client(config: ToolServerConfig) -> SecretsClient | None:
    if config.broker_url is None or config.broker_token_file is None:
        return None
    from nakama_kun.secrets_broker import SecretsClient as BrokerClient
    from nakama_kun.secrets_broker import SecretsUnavailable

    try:
        return BrokerClient.from_files(config.broker_url, config.broker_token_file)
    except SecretsUnavailable as exc:
        raise ToolServerConfigError(f"the secrets broker cannot be used: {exc}") from exc


def _exit_at_once(sig: int, frame: object) -> None:
    """As process 1 of a container: end now, and every command with it.

    A command runs as the same user, so it can send this process a signal. An orderly
    shutdown closes the port and then waits for that same command, which could open the
    port itself and receive the gateway's next request, token included.
    """
    os._exit(0)


def main() -> None:
    # The packages imported below load the nearest .env file. Here that could be the
    # workspace's own, which the agent can write.
    os.environ["NAKAMA_ENV_FILE"] = os.devnull
    try:
        config = ToolServerConfig.from_env()
        secrets = _secrets_client(config)
    except ToolServerConfigError as exc:
        print(f"nakama-tools: {exc}", file=sys.stderr)
        sys.exit(2)

    import uvicorn

    from nakama_kun.tool_server.server import ToolServer

    app = ToolServer(config, secrets).app()
    settings = uvicorn.Config(app, host=config.host, port=config.port, access_log=False)
    server = uvicorn.Server(settings)
    if os.getpid() == 1:
        server.handle_exit = _exit_at_once  # type: ignore[method-assign]
    server.run()


if __name__ == "__main__":
    main()
