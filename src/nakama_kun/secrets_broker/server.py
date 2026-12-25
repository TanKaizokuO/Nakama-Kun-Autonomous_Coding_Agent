"""HTTP interface: POST /v1/secrets, all names or none. Values are never logged."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from loguru import logger

from nakama_kun.secrets_broker.config import (
    MAX_NAMES,
    TOOL_NAME,
    BrokerConfig,
    is_secret_name,
)
from nakama_kun.secrets_broker.policy import load_policy
from nakama_kun.secrets_broker.store import SecretError, SecretStore

MAX_BODY_BYTES = 16 * 1024


def _error(status: int, message: str) -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
    return JSONResponse({"error": message}, status_code=status, headers=headers)


def _authorized(request: Request, expected: bytes) -> bool:
    scheme, _, presented = request.headers.get("authorization", "").partition(" ")
    # Digests have one length, so the comparison time does not depend on the token.
    digest = hashlib.sha256(presented.encode("latin-1")).digest()
    matches = hmac.compare_digest(digest, expected)
    return matches and scheme.lower() == "bearer"


async def _read_body(request: Request) -> bytes | None:
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_BODY_BYTES:
            return None
    return bytes(body)


def _parse_request(body: bytes) -> tuple[str, list[str]] | None:
    try:
        document = json.loads(body)
    except (ValueError, RecursionError):
        return None
    if not isinstance(document, dict) or set(document) != {"tool", "names"}:
        return None
    tool, names = document["tool"], document["names"]
    if not isinstance(tool, str) or TOOL_NAME.fullmatch(tool) is None:
        return None
    if not isinstance(names, list) or not 1 <= len(names) <= MAX_NAMES:
        return None
    if not all(is_secret_name(name) for name in names):
        return None
    return tool, list(dict.fromkeys(names))


def create_app(config: BrokerConfig) -> FastAPI:
    app = FastAPI(
        docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False
    )
    store = SecretStore(config.secrets_dir)
    expected = hashlib.sha256(config.token.encode("ascii")).digest()

    async def answer(request: Request) -> JSONResponse:
        # The caller is checked before anything it sent is read or parsed.
        if not _authorized(request, expected):
            logger.warning("secrets decision=bad_token")
            return _error(401, "unauthorized")
        body = await _read_body(request)
        if body is None:
            logger.warning("secrets decision=body_too_large")
            return _error(413, "request too large")
        parsed = _parse_request(body)
        if parsed is None:
            # Nothing from the request is logged or echoed: it has not been validated.
            logger.warning("secrets decision=bad_request")
            return _error(400, "bad request")
        tool, names = parsed
        listed = ",".join(names)
        if not load_policy(config.policy_file).allows(tool, names):
            logger.warning("secrets decision=deny tool={} names={}", tool, listed)
            return _error(403, "not allowed")
        values: dict[str, str] = {}
        for name in names:
            try:
                values[name] = store.read(name)
            except SecretError as exc:
                logger.warning(
                    "secrets decision=unavailable tool={} names={} failed={} reason={}",
                    tool,
                    listed,
                    name,
                    str(exc),
                )
                return _error(404, "no value")
        logger.info("secrets decision=allow tool={} names={}", tool, listed)
        return JSONResponse({"secrets": values})

    @app.middleware("http")
    async def no_store(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.post("/v1/secrets")
    async def read_secrets(request: Request) -> JSONResponse:
        try:
            return await answer(request)
        except Exception as exc:
            # No traceback: frames and exception messages here may hold values.
            logger.error("secrets decision=error error={}", type(exc).__name__)
            return _error(500, "internal error")

    return app
