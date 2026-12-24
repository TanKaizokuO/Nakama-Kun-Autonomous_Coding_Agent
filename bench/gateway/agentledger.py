"""A throwaway local AgentLedger: own database, random keys, loopback only."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import Any

ENV_BIN_DIR = "AGENTLEDGER_BIN_DIR"
ENV_DB_CONTAINER = "AGENTLEDGER_DB_CONTAINER"
DEFAULT_DB_CONTAINER = "agentledger-testdb"
APPROVAL_TIMEOUT_S = 30


class PrerequisiteError(Exception):
    """Something the demo needs from the machine is missing."""


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def wait_until(ready: Callable[[], bool], what: str, limit_s: float = 30.0) -> None:
    deadline = time.monotonic() + limit_s
    while not ready():
        if time.monotonic() > deadline:
            raise RuntimeError(f"timed out waiting for {what}")
        time.sleep(0.1)


def _server_binary() -> Path:
    bin_dir = os.environ.get(ENV_BIN_DIR)
    if not bin_dir:
        raise PrerequisiteError(
            f"{ENV_BIN_DIR} is not set. Build AgentLedger (cargo build) and point it "
            "at the directory that holds agentledger-server, for example target/debug."
        )
    binary = Path(bin_dir).resolve() / "agentledger-server"
    if not os.access(binary, os.X_OK):
        raise PrerequisiteError(f"no executable {binary}. Build AgentLedger with: cargo build")
    return binary


class AgentLedger:
    """Context manager around one server process and its database."""

    def __init__(self, root: Path, upstream_port: int) -> None:
        self._binary = _server_binary()
        self._container = os.environ.get(ENV_DB_CONTAINER, DEFAULT_DB_CONTAINER)
        db_port = self._database_port()
        self._database = f"nakama_gateway_demo_{os.getpid()}"
        self._root = root
        self._api_key = secrets.token_hex(32)
        self.proxy_port = free_port()
        self._api_port = free_port()
        self.policy_file = root / "policies.yaml"
        self.policy_file.write_text("tools: []\n", encoding="utf-8")
        self._server: subprocess.Popen[bytes] | None = None
        self._env = {
            "PATH": os.environ["PATH"],
            "HOME": str(root),
            "AGENTLEDGER__DATABASE__URL":
                f"postgres://postgres:postgres@127.0.0.1:{db_port}/{self._database}",
            "AGENTLEDGER__API__KEY": self._api_key,
            "AGENTLEDGER__API__PORT": str(self._api_port),
            "AGENTLEDGER__IDENTITY__KEYED_HASH_SECRET": secrets.token_hex(32),
            "AGENTLEDGER__PROXY__PORT": str(self.proxy_port),
            "AGENTLEDGER__PROXY__UPSTREAM_OPENAI": f"http://127.0.0.1:{upstream_port}",
            "AGENTLEDGER__EVENTS__STORE_TOOL_ARGS": "true",
            "AGENTLEDGER__EVENTS__STORE_TOOL_RESULTS": "true",
            "AGENTLEDGER__PII__DETECTION_ENABLED": "true",
            "AGENTLEDGER__APPROVALS__TIMEOUT_SECS": str(APPROVAL_TIMEOUT_S),
            "AGENTLEDGER__RECORDING__KEY_DIR": str(root / "recording-keys"),
            "AGENTLEDGER__POLICY__FILE": str(self.policy_file),
        }

    def _database_port(self) -> str:
        if shutil.which("docker") is None:
            raise PrerequisiteError("docker is not installed; the demo database runs in a container")
        found = subprocess.run(
            ["docker", "port", self._container, "5432/tcp"], capture_output=True, text=True
        )
        if found.returncode != 0 or not found.stdout.strip():
            raise PrerequisiteError(
                f"the database container '{self._container}' is not running. Start a TimescaleDB "
                "container (timescale/timescaledb, user and password 'postgres', port 5432 published on "
                f"127.0.0.1) and name it in {ENV_DB_CONTAINER} if it has another name."
            )
        return found.stdout.split()[0].rpartition(":")[2]

    def psql(self, sql: str, database: str | None = None) -> str:
        done = subprocess.run(
            ["docker", "exec", self._container, "psql", "-U", "postgres", "-d",
             database or self._database, "-v", "ON_ERROR_STOP=1", "-qAtc", sql],
            capture_output=True, text=True,
        )
        if done.returncode != 0:
            raise RuntimeError(f"psql failed: {done.stderr.strip()}")
        return done.stdout.strip()

    def __enter__(self) -> AgentLedger:
        self.psql(f"CREATE DATABASE {self._database}", "postgres")
        try:
            self._command("migrate")
            with (self._root / "server.log").open("wb") as log:
                self._server = subprocess.Popen(
                    [str(self._binary), "serve"], cwd=self._root, env=self._env,
                    stdout=log, stderr=subprocess.STDOUT,
                )
            wait_until(self._healthy, "AgentLedger to start")
        except BaseException:
            self._stop()
            raise
        return self

    def __exit__(
        self, kind: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self._stop()

    def _stop(self) -> None:
        if self._server is not None:
            self._server.terminate()
            try:
                self._server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self._server.kill()
                self._server.wait()
        self.psql(f"DROP DATABASE IF EXISTS {self._database} WITH (FORCE)", "postgres")

    def _healthy(self) -> bool:
        if self._server is not None and self._server.poll() is not None:
            tail = (self._root / "server.log").read_text(encoding="utf-8")[-1500:]
            raise RuntimeError(f"AgentLedger exited with {self._server.returncode}:\n{tail}")
        try:
            self.api("GET", "/health")
        except (urllib.error.URLError, ConnectionError):
            return False
        return True

    def _command(self, *args: str) -> str:
        done = subprocess.run(
            [str(self._binary), *args], cwd=self._root, env=self._env, capture_output=True, text=True
        )
        if done.returncode != 0:
            raise RuntimeError(f"agentledger-server {args[0]} failed: {done.stderr[-1500:]}")
        return done.stdout

    def api(self, method: str, path: str, body: Any = None) -> Any:
        request = urllib.request.Request(
            f"http://127.0.0.1:{self._api_port}{path}",
            method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"authorization": f"Bearer {self._api_key}", "content-type": "application/json"},
        )
        # Never through a proxy from the caller's environment.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=20) as response:
            text = response.read().decode()
        return json.loads(text) if text.startswith(("{", "[")) else text

    # ── what the demo does as the operator ───────────────────────────────
    def register(self, agent: str, scope: dict[str, Any], ttl_s: int) -> str:
        """Register one agent instance and issue its short-lived scoped credential."""
        self._command("agents", "register", "--agent", agent)
        issued = json.loads(self._command(
            "credentials", "issue", "--agent", agent, "--ttl-secs", str(ttl_s),
            "--scope", json.dumps(scope),
        ))
        return str(issued["credential"])

    def load_policy(self, text: str) -> None:
        self.policy_file.write_text(text, encoding="utf-8")
        self.api("POST", "/api/v1/policies/reload")

    def reject_held_calls(self, agent: str) -> None:
        page = self.api("GET", f"/api/v1/tool-approvals?status=pending&agent_id={agent}")
        for approval in page["data"]:
            self.api("POST", f"/api/v1/tool-approvals/{approval['id']}/reject")

    def kill(self, agent: str, reason: str) -> None:
        self.api("POST", "/api/v1/kill-switch/kill", {"agent_id": agent, "reason": reason})
