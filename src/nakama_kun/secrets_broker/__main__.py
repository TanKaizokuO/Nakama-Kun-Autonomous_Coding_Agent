"""Run the broker: python -m nakama_kun.secrets_broker."""

from __future__ import annotations

import sys

import uvicorn
from loguru import logger

from nakama_kun.secrets_broker.config import BrokerConfig, ConfigError
from nakama_kun.secrets_broker.server import create_app


def _configure_logging() -> None:
    # diagnose=True (loguru's default) prints local variables in tracebacks.
    logger.remove()
    logger.add(sys.stderr, level="INFO", backtrace=False, diagnose=False)


def main() -> int:
    try:
        config = BrokerConfig.from_env()
    except ConfigError as exc:
        logger.error("secrets broker not started: {}", str(exc))
        return 2
    logger.info("secrets broker listening on {}:{}", config.host, config.port)
    uvicorn.run(
        create_app(config),
        host=config.host,
        port=config.port,
        access_log=False,
        log_level="warning",
        server_header=False,
        proxy_headers=False,
    )
    return 0


if __name__ == "__main__":
    _configure_logging()
    raise SystemExit(main())
