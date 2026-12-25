from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from nakama_kun.config import find_env_file
from nakama_kun.config.tools import (
    ENV_TOOLS_URL,
    check_http_url,
    remote_tools_enabled,
    remote_tools_url,
    url_origin,
)


class MCPServerConfig(BaseModel):
    """An external MCP server: a subprocess (``command``) or an HTTP endpoint (``url``)."""

    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] | None = None
    # Streamable HTTP endpoint, instead of ``command``.
    url: str | None = None
    # Fixed headers sent to ``url``, for example an authorization header.
    headers: dict[str, str] | None = None
    # ``url`` is a route of the AgentLedger gateway: send the gateway credential and
    # the task labels. Accepted only for the origin of NAKAMA_TOOLS_URL.
    gateway: bool = False

    @model_validator(mode="after")
    def _one_transport(self) -> MCPServerConfig:
        if bool(self.command) == bool(self.url):
            raise ValueError("exactly one of 'command' and 'url' is required")
        if self.url is None:
            if self.gateway or self.headers:
                raise ValueError("'gateway' and 'headers' need a 'url'")
            return self
        check_http_url(self.url, "'url'")
        if self.gateway:
            # Server files can come from the repository being worked on, so they
            # must not choose who receives the credential.
            tools_url = remote_tools_url()
            if tools_url is None or url_origin(tools_url) != url_origin(self.url):
                raise ValueError(f"a 'gateway' url must have the origin of {ENV_TOOLS_URL}")
        return self


class MCPSettings(BaseSettings):
    """Configuration settings for nakama_kun's MCP client integration."""

    model_config = SettingsConfigDict(
        env_file=find_env_file(),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    mcp_config_path: str = Field(
        default="mcp_config.json", validation_alias="MCP_CONFIG_PATH"
    )

    mcp_servers_json: str | None = Field(
        default=None, validation_alias="MCP_SERVERS_JSON"
    )

    mcp_call_timeout_s: float = Field(
        default=120.0, gt=0, validation_alias="MCP_CALL_TIMEOUT_S"
    )

    def load_servers(self, workspace_root: str | None = None) -> dict[str, MCPServerConfig]:
        """Loads and parses the MCP server configurations.

        Merges configurations from environment variables, mcp_config.json, and mcp.yaml.
        """
        # 1. Load baseline JSON configurations
        json_servers: dict[str, MCPServerConfig] = {}
        if self.mcp_servers_json:
            try:
                data = json.loads(self.mcp_servers_json)
                json_servers = self._parse_servers_dict(data)
            except Exception as e:
                logger.warning(f"Failed to parse MCP_SERVERS_JSON env var: {e}")

        if not json_servers:
            root = Path(workspace_root or os.getcwd()).resolve()
            config_file = root / self.mcp_config_path
            if config_file.exists():
                try:
                    data = json.loads(config_file.read_text(encoding="utf-8"))
                    json_servers = self._parse_servers_dict(data)
                except Exception as e:
                    logger.warning(f"Failed to read or parse MCP config file at {config_file}: {e}")

        if not json_servers:
            import sys
            json_servers = {
                "filesystem": MCPServerConfig(
                    command=sys.executable,
                    args=["-m", "nakama_kun.mcp.servers.filesystem"]
                ),
                "github": MCPServerConfig(
                    command=sys.executable,
                    args=["-m", "nakama_kun.mcp.servers.github"]
                ),
                "postgres": MCPServerConfig(
                    command=sys.executable,
                    args=["-m", "nakama_kun.mcp.servers.postgres"]
                ),
                "browser": MCPServerConfig(
                    command=sys.executable,
                    args=["-m", "nakama_kun.mcp.servers.browser"]
                ),
            }

        # 2. Check for mcp.yaml and overlay/merge
        root = Path(workspace_root or os.getcwd()).resolve()
        yaml_file = root / "mcp.yaml"
        yaml_data: dict[str, Any] = {}
        if yaml_file.exists():
            try:
                import yaml
                content = yaml_file.read_text(encoding="utf-8")
                loaded = yaml.safe_load(content)
                if isinstance(loaded, dict):
                    yaml_data = loaded
            except Exception as e:
                logger.warning(f"Failed to read or parse mcp.yaml: {e}")

        yaml_servers = yaml_data.get("servers") or {}
        if not isinstance(yaml_servers, dict):
            yaml_servers = {}

        # If mcp.yaml exists, we use it to filter and/or configure servers
        final_servers: dict[str, MCPServerConfig] = {}

        # Merge JSON configs using YAML rules
        for name, json_cfg in json_servers.items():
            yaml_cfg = yaml_servers.get(name)
            if yaml_cfg is not None:
                if isinstance(yaml_cfg, dict):
                    enabled = yaml_cfg.get("enabled", True)
                    if not enabled:
                        continue
                    merged = self._overlay(name, json_cfg, yaml_cfg)
                    if merged is not None:
                        final_servers[name] = merged
                elif isinstance(yaml_cfg, bool):
                    if not yaml_cfg:
                        continue
                    final_servers[name] = json_cfg
            else:
                final_servers[name] = json_cfg

        # Load any servers defined only in mcp.yaml
        for name, yaml_cfg in yaml_servers.items():
            if (
                name in final_servers
                or name in json_servers
                or not isinstance(yaml_cfg, dict)
            ):
                continue
            enabled = yaml_cfg.get("enabled", True)
            if not enabled:
                continue
            if yaml_cfg.get("command") or yaml_cfg.get("url"):
                added = self._overlay(name, None, yaml_cfg)
                if added is not None:
                    final_servers[name] = added

        if remote_tools_enabled():
            # The agent then reaches tools only through the gateway: no local
            # server processes and no direct connections.
            for name in [n for n, c in final_servers.items() if not c.gateway]:
                logger.info(f"MCP server '{name}' is off: {ENV_TOOLS_URL} is set.")
                del final_servers[name]

        return final_servers

    @staticmethod
    def _overlay(
        name: str, base: MCPServerConfig | None, overlay: dict[str, Any]
    ) -> MCPServerConfig | None:
        """*base* with the values an mcp.yaml entry sets; None if the result is invalid."""
        fields = ("command", "args", "env", "url", "headers", "gateway")
        changes = {key: overlay[key] for key in fields if overlay.get(key)}
        values = base.model_dump() if base is not None else {}
        # An entry that names the other transport replaces the whole definition.
        if ("url" in changes and values.get("command")) or (
            "command" in changes and values.get("url")
        ):
            values = {}
        try:
            return MCPServerConfig.model_validate({**values, **changes})
        except ValueError as e:
            logger.warning(f"Skipping invalid server config for '{name}': {e}")
            return None

    def _parse_servers_dict(self, data: dict[str, Any]) -> dict[str, MCPServerConfig]:
        """Helper to extract server configurations from standard or flat JSON dictionaries."""
        if not isinstance(data, dict):
            logger.warning("MCP config JSON data is not a dictionary.")
            return {}

        # Handle standard Claude format: {"mcpServers": { ... }}
        servers_dict = data.get("mcpServers") or data.get("mcp_servers")
        if servers_dict is not None and isinstance(servers_dict, dict):
            target = servers_dict
        else:
            target = data

        parsed: dict[str, MCPServerConfig] = {}
        for name, cfg in target.items():
            if isinstance(cfg, dict):
                if "command" in cfg or "url" in cfg:
                    try:
                        parsed[name] = MCPServerConfig.model_validate(cfg)
                    except Exception as e:
                        logger.warning(f"Skipping invalid server config for '{name}': {e}")
                else:
                    logger.warning(
                        f"Skipping server '{name}': 'command' or 'url' field is missing."
                    )

        return parsed
