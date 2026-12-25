"""Tool-server side of the broker: fetch for one run, then redact the output.

redact() replaces every value fetched by this client, as written and as base64
(standard and URL-safe, also inside a longer encoded string), percent-encoded,
and JSON-escaped. It does not catch hex, compression, encryption, other
encodings, line-wrapped base64, double encoding, or a value split or
interleaved with other text. Redact output before truncating or chunking it.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from urllib.parse import quote, quote_plus

import httpx

from nakama_kun.secrets_broker.config import (
    MAX_NAMES,
    MAX_SECRET_BYTES,
    MIN_SECRET_LENGTH,
    TOOL_NAME,
    ConfigError,
    is_redactable,
    is_secret_name,
    read_token_file,
)
from nakama_kun.security.redaction import MASK

# JSON escaping can grow a byte into six characters.
_MAX_RESPONSE_BYTES = MAX_NAMES * MAX_SECRET_BYTES * 6 + 4096
_PERCENT = re.compile(r"%[0-9A-F]{2}")


class SecretsUnavailable(Exception):
    """No secrets for this run. The message never contains a value or the token."""


def _base64_forms(value: str) -> Iterator[str]:
    raw = value.encode("utf-8")
    for encode in (base64.b64encode, base64.urlsafe_b64encode):
        full = encode(raw).decode("ascii")
        yield full
        yield full.rstrip("=")
        # Inside a longer input the value starts at one of three bit offsets. Keep
        # the characters that depend only on the value's own bytes.
        for offset in range(3):
            encoded = encode(bytes(offset) + raw).decode("ascii")
            yield encoded[(8 * offset + 5) // 6 : 8 * (offset + len(raw)) // 6]


def _forms(value: str) -> set[str]:
    forms: set[str] = set()
    # Shells drop trailing newlines; terminals turn "\n" into "\r\n".
    variants = {
        value,
        value.rstrip("\r\n"),
        value.replace("\r\n", "\n").replace("\n", "\r\n"),
    }
    for variant in variants:
        forms.add(variant)
        forms.update(_base64_forms(variant))
        for encoded in (quote(variant, safe=""), quote(variant), quote_plus(variant)):
            forms.add(encoded)
            forms.add(_PERCENT.sub(lambda match: match.group().lower(), encoded))
        for ensure_ascii in (True, False):
            escaped = json.dumps(variant, ensure_ascii=ensure_ascii)[1:-1]
            forms.add(escaped)
            forms.add(escaped.replace("/", "\\/"))
    return {form for form in forms if len(form) >= MIN_SECRET_LENGTH}


def _parse_values(body: bytes, wanted: Sequence[str]) -> dict[str, str] | None:
    """The values in a 200 answer, or None. Never raises: the errors would hold them."""
    try:
        document = json.loads(body)
        secrets = document["secrets"]
        if not isinstance(secrets, dict) or set(secrets) != set(wanted):
            return None
        for value in secrets.values():
            if not isinstance(value, str) or "\0" in value or not is_redactable(value):
                return None
            if len(value.encode("utf-8")) > MAX_SECRET_BYTES:
                return None
        return {name: secrets[name] for name in wanted}
    except (ValueError, TypeError, KeyError, RecursionError):
        return None


class SecretsClient:
    def __init__(
        self,
        url: str,
        token: str,
        timeout_s: float = 5.0,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        try:
            parsed: httpx.URL | None = httpx.URL(url)
        except (httpx.InvalidURL, TypeError):
            parsed = None
        if (
            parsed is None
            or parsed.scheme not in ("http", "https")
            or not parsed.host
            or parsed.userinfo
            or parsed.query
            or parsed.fragment
        ):
            raise SecretsUnavailable("invalid secrets broker URL")
        if not token or not all(33 <= ord(char) <= 126 for char in token):
            raise SecretsUnavailable("invalid secrets broker token")
        self._endpoint = url.rstrip("/") + "/v1/secrets"
        self._token = token
        self._timeout_s = timeout_s
        self._transport = transport
        self._forms: set[str] = set()

    @classmethod
    def from_files(
        cls,
        url: str,
        token_file: str | Path,
        timeout_s: float = 5.0,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> SecretsClient:
        try:
            token = read_token_file(Path(token_file))
        except ConfigError as exc:
            raise SecretsUnavailable(str(exc)) from None
        return cls(url, token, timeout_s, transport=transport)

    async def fetch(self, tool: str, names: Sequence[str]) -> dict[str, str]:
        """All the named values for *tool*, or SecretsUnavailable."""
        requested = [names] if isinstance(names, str) else list(names)
        if isinstance(names, str) or not all(is_secret_name(n) for n in requested):
            raise SecretsUnavailable("invalid secret name")
        wanted = list(dict.fromkeys(requested))
        if not wanted:
            return {}
        if TOOL_NAME.fullmatch(tool) is None or len(wanted) > MAX_NAMES:
            raise SecretsUnavailable("invalid secrets request")

        status, body, failure = 0, b"", ""
        try:
            status, body = await self._post({"tool": tool, "names": wanted})
        except Exception as exc:  # fail closed, whatever went wrong
            failure = type(exc).__name__
        # Raised outside the handler so no exception that saw the answer is chained.
        if failure:
            raise SecretsUnavailable(f"secrets broker request failed ({failure})")
        if status != 200:
            raise SecretsUnavailable(
                f"secrets broker refused the request (HTTP {status})"
            )
        values = _parse_values(body, wanted)
        # A traceback that records local variables must not find the values.
        del body
        if values is None:
            raise SecretsUnavailable(
                "secrets broker sent an unusable answer (wrong names, or a value"
                f" shorter than {MIN_SECRET_LENGTH} characters)"
            )
        self._remember(values.values())
        return values

    async def _post(self, payload: dict[str, object]) -> tuple[int, bytes]:
        # trust_env=False: no proxy or netrc from the environment may see the token.
        async with (
            asyncio.timeout(self._timeout_s),
            httpx.AsyncClient(
                transport=self._transport,
                timeout=self._timeout_s,
                follow_redirects=False,
                trust_env=False,
            ) as http,
            http.stream(
                "POST",
                self._endpoint,
                json=payload,
                headers={"Authorization": f"Bearer {self._token}"},
            ) as response,
        ):
            if response.status_code != 200:
                return response.status_code, b""
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body.extend(chunk)
                if len(body) > _MAX_RESPONSE_BYTES:
                    raise SecretsUnavailable("answer too large")
            return 200, bytes(body)

    def _remember(self, values: Iterable[str]) -> None:
        # Kept for the life of the client, so a rotated value stays redacted.
        for value in values:
            self._forms.update(_forms(value))

    def redact(self, text: str) -> str:
        """*text* with every fetched value, in the forms above, replaced by MASK."""
        spans: list[tuple[int, int]] = []
        for form in self._forms:
            start = text.find(form)
            while start != -1:
                spans.append((start, start + len(form)))
                start = text.find(form, start + 1)
        if not spans:
            return text
        # Merge overlaps instead of replacing one at a time: otherwise the longer
        # match would leave the tail of a value that overlaps it.
        spans.sort()
        merged = [spans[0]]
        for start, end in spans[1:]:
            last_start, last_end = merged[-1]
            if start <= last_end:
                merged[-1] = (last_start, max(last_end, end))
            else:
                merged.append((start, end))
        parts: list[str] = []
        position = 0
        for start, end in merged:
            parts += (text[position:start], MASK)
            position = end
        parts.append(text[position:])
        return "".join(parts)
