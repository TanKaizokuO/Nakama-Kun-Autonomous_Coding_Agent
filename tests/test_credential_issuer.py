"""The credential issuer: policy, leases, revocation and the restart after a crash.

Offline: the real service runs against a fake management API.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from nakama_kun.credential_issuer.app import create_app
from nakama_kun.credential_issuer.config import IssuerSettings
from nakama_kun.credential_issuer.gateway import GatewayAdmin, GatewayError
from nakama_kun.credential_issuer.leases import (
    CLOCK_SKEW_MS,
    Grant,
    LeaseManager,
    LedgerError,
    PolicyError,
    TooManyLeasesError,
)
from nakama_kun.credential_issuer.ledger import LeaseLedger

KEY = "management-key-of-the-gateway"
TOKEN = "t" * 40
USER = "0123456789abcdef0123456789abcdef"
AUTH = {"authorization": f"Bearer {TOKEN}"}
REQUEST = {
    "task_id": "task-1",
    "user": USER,
    "provider": "openai",
    "model": "gpt-small",
    "tools": ["read_file"],
}
FAR_FUTURE_MS = 4_000_000_000_000


class FakeManagementApi:
    """The routes of the gateway that the issuer uses."""

    def __init__(self) -> None:
        self.registered = True
        self.issued: list[dict[str, Any]] = []
        self.revoked: list[str] = []
        self.requests: list[httpx.Request] = []
        self.down = False
        self.fail_issue_number: int | None = None

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.down:
            raise httpx.ConnectError("down", request=request)
        path = request.url.path
        if request.method == "POST" and path == "/api/v1/agents":
            self.registered = True
            return httpx.Response(201, json={"data": {}})
        if request.method == "POST" and path == "/api/v1/agents/nakama/credentials":
            if not self.registered:
                return httpx.Response(404, json={"error": "agent not found"})
            number = len(self.issued) + 1
            if number == self.fail_issue_number:
                return httpx.Response(409, json={"error": "agent is killed"})
            self.issued.append(json.loads(request.content))
            return httpx.Response(
                201,
                json={
                    "data": {
                        "credential_id": f"cred-{number}",
                        "credential": f"secret-{number}",
                        "expires_at_ms": FAR_FUTURE_MS,
                    }
                },
            )
        if request.method == "DELETE":
            self.revoked.append(path.rsplit("/", 1)[-1])
            return httpx.Response(200, json={"message": "revoked"})
        return httpx.Response(405, json={"error": "unexpected"})


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.wall = 1_000_000

    def monotonic(self) -> float:
        return self.now

    def wall_ms(self) -> int:
        return self.wall


def _settings(tmp_path: Path, **values: Any) -> IssuerSettings:
    return IssuerSettings(
        **{
            "gateway_url": "http://ledger.test:4001",
            "agent_id": "nakama",
            "ledger_file": str(tmp_path / "leases.jsonl"),
            "management_key": SecretStr(KEY),
            "token": SecretStr(TOKEN),
            "models": "gpt-*",
            "tools": "read_file,mcp_*",
            **values,
        }
    )


@pytest.fixture
def api() -> FakeManagementApi:
    return FakeManagementApi()


@pytest.fixture
def clock() -> Clock:
    return Clock()


def _manager(settings: IssuerSettings, api: FakeManagementApi, clock: Clock) -> LeaseManager:
    gateway = GatewayAdmin(
        settings.gateway_url, SecretStr(KEY), settings.agent_id, httpx.MockTransport(api.handle)
    )
    return LeaseManager(
        settings, gateway, LeaseLedger(settings.ledger_file), clock.monotonic, clock.wall_ms
    )


async def _issue(manager: LeaseManager, **values: Any) -> Grant:
    return await manager.issue(**{**REQUEST, **values})


def _events(tmp_path: Path) -> list[dict[str, Any]]:
    text = (tmp_path / "leases.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


# --- leases ------------------------------------------------------------------


@pytest.mark.anyio
async def test_a_credential_is_scoped_to_the_task(
    tmp_path: Path, api: FakeManagementApi, clock: Clock
) -> None:
    grant = await _issue(_manager(_settings(tmp_path, ttl_secs=600), api, clock))

    assert grant.credential.get_secret_value() == "secret-1"
    assert grant.tool_credential is None
    assert api.issued == [
        {
            "ttl_secs": 600,
            "scope": {"providers": ["openai"], "models": ["gpt-small"], "tools": ["read_file"]},
        }
    ]
    assert api.requests[0].headers["authorization"] == f"Bearer {KEY}"


@pytest.mark.anyio
async def test_a_task_without_tools_gets_an_empty_tool_scope(
    tmp_path: Path, api: FakeManagementApi, clock: Clock
) -> None:
    await _issue(_manager(_settings(tmp_path), api, clock), tools=[])

    # An absent list would allow every tool.
    assert api.issued[0]["scope"]["tools"] == []


@pytest.mark.anyio
async def test_an_unknown_agent_is_registered_once(
    tmp_path: Path, api: FakeManagementApi, clock: Clock
) -> None:
    api.registered = False

    await _issue(_manager(_settings(tmp_path), api, clock))

    assert len(api.requests) == 3
    assert json.loads(api.requests[1].content) == {"id": "nakama"}


@pytest.mark.anyio
async def test_mcp_gets_its_own_credential_and_both_are_revoked(
    tmp_path: Path, api: FakeManagementApi, clock: Clock
) -> None:
    manager = _manager(_settings(tmp_path, mcp=True), api, clock)
    grant = await _issue(manager)

    assert grant.tool_credential is not None
    assert grant.tool_credential.get_secret_value() == "secret-2"
    assert api.issued[1]["scope"] == {"providers": ["mcp"], "tools": ["read_file"]}

    assert await manager.end(grant.lease.lease_id, "task ended") is True
    assert api.revoked == ["cred-1", "cred-2"]


@pytest.mark.anyio
async def test_the_first_credential_is_revoked_when_the_second_fails(
    tmp_path: Path, api: FakeManagementApi, clock: Clock
) -> None:
    api.fail_issue_number = 2
    manager = _manager(_settings(tmp_path, mcp=True), api, clock)

    with pytest.raises(GatewayError, match="agent is killed"):
        await _issue(manager)

    assert api.revoked == ["cred-1"]
    assert manager.open_count == 0


@pytest.mark.anyio
@pytest.mark.parametrize(
    "values",
    [
        {"provider": "anthropic"},
        {"model": "other-model"},
        {"tools": ["read_file", "run_command"]},
    ],
)
async def test_the_policy_is_the_ceiling(
    tmp_path: Path, api: FakeManagementApi, clock: Clock, values: dict[str, Any]
) -> None:
    with pytest.raises(PolicyError, match="allowed"):
        await _issue(_manager(_settings(tmp_path), api, clock), **values)

    assert api.requests == []


@pytest.mark.anyio
async def test_open_leases_are_limited(
    tmp_path: Path, api: FakeManagementApi, clock: Clock
) -> None:
    manager = _manager(_settings(tmp_path, max_leases=1), api, clock)
    grant = await _issue(manager)

    with pytest.raises(TooManyLeasesError):
        await _issue(manager, task_id="task-2")

    await manager.end(grant.lease.lease_id, "task ended")
    await _issue(manager, task_id="task-2")


@pytest.mark.anyio
async def test_no_credential_is_given_out_without_a_record(
    tmp_path: Path, api: FakeManagementApi, clock: Clock
) -> None:
    # A directory in place of the file makes every write fail.
    (tmp_path / "leases.jsonl").mkdir()
    manager = _manager(_settings(tmp_path), api, clock)

    with pytest.raises(LedgerError):
        await _issue(manager)

    assert api.revoked == ["cred-1"]
    assert manager.open_count == 0


@pytest.mark.anyio
async def test_a_lease_without_heartbeats_is_revoked(
    tmp_path: Path, api: FakeManagementApi, clock: Clock
) -> None:
    manager = _manager(_settings(tmp_path, lease_secs=60), api, clock)
    lease_id = (await _issue(manager)).lease.lease_id

    clock.now += 50
    assert manager.renew(lease_id)
    clock.now += 50
    await manager.sweep()
    assert api.revoked == []

    clock.now += 11
    await manager.sweep()
    assert api.revoked == ["cred-1"]
    assert not manager.renew(lease_id)
    assert _events(tmp_path)[-1]["reason"] == "no heartbeat"


@pytest.mark.anyio
async def test_a_failed_revocation_is_repeated_and_the_lease_stays_over(
    tmp_path: Path, api: FakeManagementApi, clock: Clock
) -> None:
    manager = _manager(_settings(tmp_path), api, clock)
    lease_id = (await _issue(manager)).lease.lease_id

    api.down = True
    assert await manager.end(lease_id, "task ended") is False
    assert not manager.renew(lease_id)
    await manager.sweep()
    assert manager.open_count == 1

    api.down = False
    await manager.sweep()
    assert api.revoked == ["cred-1"]
    assert manager.open_count == 0


@pytest.mark.anyio
async def test_an_expired_lease_is_closed_without_the_gateway(
    tmp_path: Path, api: FakeManagementApi, clock: Clock
) -> None:
    manager = _manager(_settings(tmp_path), api, clock)
    await _issue(manager)

    clock.wall = FAR_FUTURE_MS + CLOCK_SKEW_MS
    await manager.sweep()

    assert manager.open_count == 0
    assert api.revoked == []
    assert _events(tmp_path)[-1]["event"] == "expired"


@pytest.mark.anyio
async def test_a_restarted_issuer_revokes_the_leases_of_dead_tasks(
    tmp_path: Path, api: FakeManagementApi, clock: Clock
) -> None:
    settings = _settings(tmp_path, lease_secs=60)
    before = _manager(settings, api, clock)
    ended = await _issue(before)
    alive = await _issue(before, task_id="task-2")
    dead = await _issue(before, task_id="task-3")
    await before.end(ended.lease.lease_id, "task ended")
    with (tmp_path / "leases.jsonl").open("a", encoding="utf-8") as file:
        file.write('{"event": "issu')  # cut by the crash

    after = _manager(settings, api, clock)
    after.restore()
    assert after.open_count == 2

    clock.now += 50
    assert after.renew(alive.lease.lease_id)
    clock.now += 20
    await after.sweep()

    assert api.revoked == ["cred-1", "cred-3"]
    assert not after.renew(dead.lease.lease_id)
    # The new record must not be glued to the damaged line.
    again = _manager(settings, api, clock)
    again.restore()
    assert again.open_count == 1


@pytest.mark.anyio
async def test_the_ledger_names_the_user_and_no_secret(
    tmp_path: Path, api: FakeManagementApi, clock: Clock
) -> None:
    await _issue(_manager(_settings(tmp_path), api, clock))

    record = _events(tmp_path)[0]
    assert (record["task_id"], record["user"]) == ("task-1", USER)
    assert record["credential_ids"] == ["cred-1"]
    assert "secret-1" not in json.dumps(record)
    assert (tmp_path / "leases.jsonl").stat().st_mode & 0o077 == 0


# --- HTTP interface ----------------------------------------------------------


@pytest.fixture
def client(tmp_path: Path, api: FakeManagementApi) -> Iterator[TestClient]:
    app = create_app(_settings(tmp_path), httpx.MockTransport(api.handle))
    with TestClient(app) as test_client:
        yield test_client


def test_a_lease_over_http(client: TestClient, api: FakeManagementApi) -> None:
    created = client.post("/v1/leases", json=REQUEST, headers=AUTH)
    assert created.status_code == 201
    assert created.headers["cache-control"] == "no-store"
    lease = created.json()
    assert lease["credential"] == "secret-1"
    assert lease["heartbeat_secs"] == 40
    assert "tool_credential" not in lease

    path = f"/v1/leases/{lease['lease_id']}"
    assert client.post(f"{path}/heartbeat", headers=AUTH).status_code == 204
    assert client.delete(path, headers=AUTH).status_code == 204
    assert api.revoked == ["cred-1"]
    assert client.post(f"{path}/heartbeat", headers=AUTH).status_code == 404
    assert client.delete(path, headers=AUTH).status_code == 404


def test_an_unreachable_gateway_leaves_the_revocation_pending(
    client: TestClient, api: FakeManagementApi
) -> None:
    lease = client.post("/v1/leases", json=REQUEST, headers=AUTH).json()
    api.down = True

    assert client.delete(f"/v1/leases/{lease['lease_id']}", headers=AUTH).status_code == 202
    assert client.post("/v1/leases", json=REQUEST, headers=AUTH).status_code == 502


@pytest.mark.parametrize("headers", [{}, {"authorization": "Bearer wrong"}, {"authorization": TOKEN}])
def test_every_lease_route_needs_the_token(
    client: TestClient, api: FakeManagementApi, headers: dict[str, str]
) -> None:
    assert client.post("/v1/leases", json=REQUEST, headers=headers).status_code == 401
    assert client.post("/v1/leases/x/heartbeat", headers=headers).status_code == 401
    assert client.delete("/v1/leases/x", headers=headers).status_code == 401
    assert api.requests == []


@pytest.mark.parametrize(
    "change",
    [
        {"model": "gpt-*"},
        {"tools": ["read_fil?"]},
        {"tools": ["[a-z]"]},
        {"user": "telegram:123456"},
        {"task_id": "a b"},
        {"ttl_secs": 86400},
    ],
)
def test_wildcards_raw_users_and_extra_fields_are_refused(
    client: TestClient, api: FakeManagementApi, change: dict[str, Any]
) -> None:
    answer = client.post("/v1/leases", json={**REQUEST, **change}, headers=AUTH)

    assert answer.status_code == 422
    assert "123456" not in answer.text
    assert api.requests == []


def test_a_request_outside_the_policy_is_forbidden(client: TestClient) -> None:
    answer = client.post("/v1/leases", json={**REQUEST, "tools": ["run_command"]}, headers=AUTH)

    assert answer.status_code == 403
    assert "run_command" in answer.json()["detail"]


# --- settings ----------------------------------------------------------------


@pytest.mark.parametrize("missing", ["models", "tools", "gateway_url", "agent_id", "ledger_file"])
def test_there_is_no_open_default(tmp_path: Path, missing: str) -> None:
    values = _settings(tmp_path).model_dump(exclude_unset=True)
    del values[missing]

    with pytest.raises(ValidationError):
        IssuerSettings(**values)


@pytest.mark.parametrize(
    "bad", [{"tools": "[a-z]*"}, {"providers": "mcp"}, {"providers": ""}, {"ttl_secs": 10}]
)
def test_invalid_policies_are_refused(tmp_path: Path, bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _settings(tmp_path, **bad)


def test_the_service_needs_its_key_and_a_long_token(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="NAKAMA_ISSUER_MANAGEMENT_KEY"):
        create_app(_settings(tmp_path, management_key=None))
    with pytest.raises(ValueError, match="32 characters"):
        create_app(_settings(tmp_path, token=SecretStr("short")))
