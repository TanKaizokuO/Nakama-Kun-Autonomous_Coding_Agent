from __future__ import annotations

import json

import httpx
import pytest

from nakama_kun.secrets_broker.store import SecretStore

NPM = "fake-npm-value-0001"
PIP = "fake-pip-value-0002"
REQUEST = {"tool": "run_command", "names": ["NPM_TOKEN"]}


def _ready(broker) -> None:
    broker.put("NPM_TOKEN", NPM + "\n")
    broker.put("PIP_TOKEN", PIP)
    broker.allow({"run_command": ["NPM_TOKEN", "PIP_TOKEN", "ABSENT"]})


def _assert_no_values(logs: list[str], token: str) -> None:
    joined = "".join(logs)
    for value in (NPM, PIP, token):
        assert value not in joined


@pytest.mark.anyio
async def test_returns_allowed_values(broker, logs) -> None:
    _ready(broker)

    response = await broker.post(
        {"tool": "run_command", "names": ["NPM_TOKEN", "PIP_TOKEN", "NPM_TOKEN"]}
    )

    assert response.status_code == 200
    assert response.json() == {"secrets": {"NPM_TOKEN": NPM, "PIP_TOKEN": PIP}}
    assert response.headers["cache-control"] == "no-store"
    assert "decision=allow" in "".join(logs)
    assert "NPM_TOKEN" in "".join(logs)
    _assert_no_values(logs, broker.token)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "authorization",
    [
        None,
        "",
        "Bearer",
        "Bearer ",
        "Bearer wrong-token-0123456789abcdefghij",
        "Bearer test-broker-token-0123456789abcde",
        "Bearer test-broker-token-0123456789abcdef0",
        "Basic test-broker-token-0123456789abcdef",
        "test-broker-token-0123456789abcdef",
    ],
)
async def test_bad_token(broker, logs, authorization: str | None) -> None:
    _ready(broker)

    response = await broker.post(REQUEST, authorization=authorization)

    assert response.status_code == 401
    assert response.headers["cache-control"] == "no-store"
    assert NPM not in response.text
    _assert_no_values(logs, broker.token)


@pytest.mark.anyio
async def test_token_is_checked_before_the_body(broker) -> None:
    response = await broker.post(content=b"not json", authorization=None)

    assert response.status_code == 401


@pytest.mark.anyio
@pytest.mark.parametrize(
    "payload",
    [
        {"tool": "run_command", "names": ["NPM_TOKEN", "OTHER_TOKEN"]},
        {"tool": "read_file", "names": ["NPM_TOKEN"]},
        {"tool": "run_command", "names": ["OTHER_TOKEN"]},
    ],
)
async def test_one_denied_name_returns_nothing(broker, logs, payload) -> None:
    _ready(broker)
    broker.put("OTHER_TOKEN", "fake-other-value-0003")

    response = await broker.post(payload)

    assert response.status_code == 403
    assert response.json() == {"error": "not allowed"}
    assert response.headers["cache-control"] == "no-store"
    assert "decision=deny" in "".join(logs)
    _assert_no_values(logs, broker.token)


@pytest.mark.anyio
async def test_missing_and_invalid_policy_deny(broker) -> None:
    broker.put("NPM_TOKEN", NPM)
    assert (await broker.post(REQUEST)).status_code == 403

    broker.policy_file.write_text('{"tools": {"run_command": "NPM_TOKEN"}}')
    assert (await broker.post(REQUEST)).status_code == 403


@pytest.mark.anyio
async def test_removing_a_permission_takes_effect(broker) -> None:
    _ready(broker)
    assert (await broker.post(REQUEST)).status_code == 200

    broker.allow({})

    assert (await broker.post(REQUEST)).status_code == 403


@pytest.mark.anyio
async def test_one_missing_value_returns_nothing(broker, logs) -> None:
    _ready(broker)

    response = await broker.post(
        {"tool": "run_command", "names": ["NPM_TOKEN", "ABSENT"]}
    )

    assert response.status_code == 404
    assert response.json() == {"error": "no value"}
    assert response.headers["cache-control"] == "no-store"
    _assert_no_values(logs, broker.token)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"{",
        b"[]",
        b'{"tool": "run_command"}',
        b'{"tool": "run_command", "names": []}',
        b'{"tool": "run_command", "names": "NPM_TOKEN"}',
        b'{"tool": "run_command", "names": ["../policy"]}',
        b'{"tool": "run_command", "names": [1]}',
        b'{"tool": 1, "names": ["NPM_TOKEN"]}',
        b'{"tool": "a b", "names": ["NPM_TOKEN"]}',
        b'{"tool": "run_command", "names": ["NPM_TOKEN"], "extra": 1}',
        json.dumps({"tool": "run_command", "names": ["A"] * 33}).encode(),
    ],
)
async def test_bad_requests(broker, content: bytes) -> None:
    _ready(broker)

    response = await broker.post(content=content)

    assert response.status_code == 400
    assert response.json() == {"error": "bad request"}
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.anyio
async def test_oversized_request(broker) -> None:
    response = await broker.post(content=b" " * 20_000)

    assert response.status_code == 413


@pytest.mark.anyio
async def test_no_other_routes(broker) -> None:
    async with httpx.AsyncClient(
        transport=broker.transport(), base_url="http://broker"
    ) as client:
        for path in ("/docs", "/redoc", "/openapi.json", "/", "/v1/secrets/"):
            response = await client.get(path)
            assert response.status_code == 404, path
            assert response.headers["cache-control"] == "no-store"
        assert (await client.get("/v1/secrets")).status_code == 405


@pytest.mark.anyio
async def test_unexpected_error_leaks_nothing(
    broker, logs, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ready(broker)

    def explode(self: SecretStore, name: str) -> str:
        raise RuntimeError(NPM)

    monkeypatch.setattr(SecretStore, "read", explode)

    response = await broker.post(REQUEST)

    assert response.status_code == 500
    assert response.json() == {"error": "internal error"}
    assert "error=RuntimeError" in "".join(logs)
    _assert_no_values(logs, broker.token)
