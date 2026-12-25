"""SecretsClient: fail closed, and redact what it fetched."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote, quote_plus

import httpx
import pytest

from nakama_kun.secrets_broker import SecretsClient, SecretsUnavailable

TOKEN = "test-broker-token-0123456789abcdef"
VALUE = "fake value/+=?&\"q\"\\z-ü-0001"
URL = "http://broker:8766"


def _answering(handler: Callable[[httpx.Request], httpx.Response]) -> SecretsClient:
    return SecretsClient(URL, TOKEN, transport=httpx.MockTransport(handler))


def _serving(values: dict[str, str]) -> SecretsClient:
    return _answering(lambda request: httpx.Response(200, json={"secrets": values}))


async def _holding(*values: str) -> SecretsClient:
    named = {f"S{index}": value for index, value in enumerate(values)}
    client = _serving(named)
    await client.fetch("run_command", list(named))
    return client


def _assert_clean(error: BaseException, *values: str) -> None:
    assert error.__cause__ is None
    assert error.__context__ is None or error.__suppress_context__
    for value in values:
        assert value not in str(error) + repr(error)


@pytest.mark.anyio
async def test_fetch_from_the_broker(broker, logs, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    broker.put("NPM_TOKEN", VALUE)
    broker.allow({"run_command": ["NPM_TOKEN"]})
    client = SecretsClient(URL, broker.token, transport=broker.transport())

    values = await client.fetch("run_command", ["NPM_TOKEN"])

    assert values == {"NPM_TOKEN": VALUE}
    assert client.redact(f"got {VALUE}!") == "got [REDACTED]!"
    for text in ("".join(logs), caplog.text):
        assert VALUE not in text
        assert broker.token not in text


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("tool", "names", "token", "status"),
    [
        ("read_file", ["NPM_TOKEN"], TOKEN, "403"),
        ("run_command", ["NPM_TOKEN", "OTHER"], TOKEN, "403"),
        ("run_command", ["ABSENT"], TOKEN, "404"),
        ("run_command", ["NPM_TOKEN"], "x" * 40, "401"),
    ],
)
async def test_broker_refusals(broker, tool, names, token, status) -> None:
    broker.put("NPM_TOKEN", VALUE)
    broker.allow({"run_command": ["NPM_TOKEN", "ABSENT"]})
    client = SecretsClient(URL, token, transport=broker.transport())

    with pytest.raises(SecretsUnavailable, match=status) as caught:
        await client.fetch(tool, names)

    _assert_clean(caught.value, VALUE, token)
    assert client.redact(VALUE) == VALUE


@pytest.mark.anyio
async def test_connection_error() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(SecretsUnavailable) as caught:
        await _answering(refuse).fetch("run_command", ["NPM_TOKEN"])

    _assert_clean(caught.value, TOKEN)


@pytest.mark.anyio
async def test_timeout() -> None:
    async def hang(request: httpx.Request) -> httpx.Response:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    client = SecretsClient(
        URL, TOKEN, timeout_s=0.05, transport=httpx.MockTransport(hang)
    )

    with pytest.raises(SecretsUnavailable):
        await client.fetch("run_command", ["NPM_TOKEN"])


@pytest.mark.anyio
async def test_redirects_are_not_followed() -> None:
    seen: list[str] = []

    def redirect(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.host)
        return httpx.Response(307, headers={"Location": "http://elsewhere/v1/secrets"})

    with pytest.raises(SecretsUnavailable, match="307"):
        await _answering(redirect).fetch("run_command", ["NPM_TOKEN"])

    assert seen == ["broker"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "body",
    [
        '{"secrets": {"NPM_TOKEN": "fake-leaky-value-9"',
        "[]",
        "{}",
        '{"secrets": []}',
        '{"secrets": {}}',
        '{"secrets": {"OTHER": "fake-leaky-value-9"}}',
        '{"secrets": {"NPM_TOKEN": "fake-leaky-value-9", "MORE": "fake-leaky-value-9"}}',
        '{"secrets": {"NPM_TOKEN": 123456789}}',
        '{"secrets": {"NPM_TOKEN": "tiny"}}',
        '{"secrets": {"NPM_TOKEN": "        "}}',
        '{"secrets": {"NPM_TOKEN": "fake\\u0000leaky-value"}}',
        '{"secrets": {"NPM_TOKEN": "fake-leaky-\\ud800-value"}}',
        pytest.param(
            json.dumps({"secrets": {"NPM_TOKEN": "x" * 40_000}}), id="too-large"
        ),
    ],
)
async def test_unusable_answers(body: str) -> None:
    client = _answering(lambda request: httpx.Response(200, content=body.encode()))

    with pytest.raises(SecretsUnavailable) as caught:
        await client.fetch("run_command", ["NPM_TOKEN"])

    _assert_clean(caught.value, "fake-leaky-value-9")


@pytest.mark.anyio
async def test_bad_arguments_send_nothing() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    client = _answering(fail)

    assert await client.fetch("run_command", []) == {}
    for tool, names in (
        ("run_command", ["../x"]),
        ("run_command", "NPM_TOKEN"),
        ("bad tool", ["NPM_TOKEN"]),
        ("run_command", [f"S{index}" for index in range(33)]),
    ):
        with pytest.raises(SecretsUnavailable, match="invalid"):
            await client.fetch(tool, names)


@pytest.mark.parametrize(
    "url", ["", "broker:8766", "file:///tmp/x", "http://user:pw@broker", "http://b?x=1"]
)
def test_bad_url(url: str) -> None:
    with pytest.raises(SecretsUnavailable):
        SecretsClient(url, TOKEN)


@pytest.mark.parametrize("token", ["", "two words", "line\nbreak"])
def test_bad_token_string(token: str) -> None:
    with pytest.raises(SecretsUnavailable):
        SecretsClient(URL, token)


def test_from_files(tmp_path: Path) -> None:
    path = tmp_path / "token"
    with pytest.raises(SecretsUnavailable):
        SecretsClient.from_files(URL, path)

    path.write_text("short")
    with pytest.raises(SecretsUnavailable):
        SecretsClient.from_files(URL, path)

    path.write_text(TOKEN + "\n")
    assert isinstance(SecretsClient.from_files(URL, path), SecretsClient)


def test_nothing_fetched_changes_nothing() -> None:
    assert _serving({}).redact("plain text") == "plain text"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "encode",
    [
        lambda v: v,
        lambda v: base64.b64encode(v.encode()).decode(),
        lambda v: base64.b64encode(v.encode()).decode().rstrip("="),
        lambda v: base64.urlsafe_b64encode(v.encode()).decode(),
        lambda v: quote(v),
        lambda v: quote(v, safe=""),
        lambda v: re.sub("%[0-9A-F]{2}", lambda m: m[0].lower(), quote(v, safe="")),
        lambda v: quote_plus(v),
        lambda v: json.dumps(v)[1:-1],
        lambda v: json.dumps(v, ensure_ascii=False)[1:-1],
        lambda v: json.dumps(v)[1:-1].replace("/", "\\/"),
    ],
)
async def test_redacts_encoded_forms(encode: Callable[[str], str]) -> None:
    client = await _holding(VALUE)
    encoded = encode(VALUE)

    result = client.redact(f"<{encoded}>")

    assert "[REDACTED]" in result
    assert encoded not in result


@pytest.mark.anyio
@pytest.mark.parametrize("prefix", ["", "a", "ab", "user:"])
@pytest.mark.parametrize("suffix", ["", "\n", "@host"])
async def test_redacts_inside_longer_base64(prefix: str, suffix: str) -> None:
    value = "fake-embedded-value-0123456789"
    client = await _holding(value)
    blob = base64.b64encode(f"{prefix}{value}{suffix}".encode()).decode()

    result = client.redact(blob)

    assert "[REDACTED]" in result
    assert blob[8:30] not in result


@pytest.mark.anyio
async def test_redacts_every_occurrence_also_inside_words() -> None:
    client = await _holding("fake-value-0001")

    result = client.redact("fake-value-0001 xfake-value-0001y")

    assert result == "[REDACTED] x[REDACTED]y"


@pytest.mark.anyio
async def test_overlapping_values_leave_no_tail() -> None:
    client = await _holding("alpha-shared", "shared-omega")

    assert client.redact("<alpha-shared-omega>") == "<[REDACTED]>"


@pytest.mark.anyio
async def test_longer_value_containing_a_shorter_one() -> None:
    client = await _holding("fake-value", "fake-value-extended")

    assert client.redact("fake-value-extended") == "[REDACTED]"


@pytest.mark.anyio
async def test_multiline_value_with_other_line_endings() -> None:
    client = await _holding("first-line-0001\nsecond-line-0002")

    for text in (
        "first-line-0001\nsecond-line-0002",
        "first-line-0001\r\nsecond-line-0002",
    ):
        assert client.redact(text) == "[REDACTED]"


@pytest.mark.anyio
async def test_documented_limits() -> None:
    """These are not caught. A change here must also change docs/SECRETS_BROKER.md."""
    value = "fake-value-0001"
    client = await _holding(value)

    for text in (value.encode().hex(), f"{value[:7]}\n{value[7:]}", value[::-1]):
        assert client.redact(text) == text


@pytest.mark.anyio
async def test_rotated_values_stay_redacted() -> None:
    values = iter(["fake-old-value-1", "fake-new-value-2"])
    client = _answering(
        lambda request: httpx.Response(200, json={"secrets": {"S": next(values)}})
    )
    await client.fetch("run_command", ["S"])
    await client.fetch("run_command", ["S"])

    result = client.redact("fake-old-value-1 fake-new-value-2")

    assert result == "[REDACTED] [REDACTED]"
