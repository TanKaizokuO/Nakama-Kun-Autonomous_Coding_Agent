"""Async client of the gateway's queue of held tool calls (tool approvals)."""

from __future__ import annotations

import hashlib
import json
from types import TracebackType
from typing import Any, Literal
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError

TIMEOUT_S = 10.0
PAGE_SIZE = 200  # the gateway's maximum

Status = Literal["pending", "approved", "rejected", "expired"]


class HeldCall(BaseModel):
    """One held tool call as the list shows it: without its arguments."""

    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)

    id: str
    tenant_id: str
    agent_id: str
    correlation_id: str
    policy_name: str
    tool_name: str
    resource: str
    hidden: list[str]
    status: Status
    requested_at_ms: int
    expires_at_ms: int
    decided_by: str | None = None


class HeldCallDetail(HeldCall):
    """A held call with the arguments, masked by the gateway."""

    args_masked: Any

    def fingerprint(self) -> str:
        """Covers everything an operator decides on, so a decision binds to what was shown."""
        shown = self.model_dump(exclude={"status", "decided_by"})
        text = json.dumps(shown, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()


class GatewayApiError(Exception):
    """A management API call failed. ``status`` is None when there was no answer."""

    def __init__(self, reason: str, status: int | None = None) -> None:
        super().__init__(reason)
        self.status = status


class ApprovalQueue:
    """Lists, reads and decides held calls. Nothing here repeats a request."""

    def __init__(
        self, url: str, key: SecretStr, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=url.rstrip("/"),
            headers={"authorization": f"Bearer {key.get_secret_value()}"},
            timeout=TIMEOUT_S,
            transport=transport,
            # No proxy from the environment and no redirect may see the key.
            trust_env=False,
            follow_redirects=False,
        )

    async def __aenter__(self) -> ApprovalQueue:
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        await self._client.aclose()

    async def pending(self) -> list[HeldCall]:
        """Every pending call, oldest first."""
        calls: dict[str, HeldCall] = {}
        offset = 0
        while True:
            body = await self._call(
                "GET",
                "/api/v1/tool-approvals",
                params={"status": "pending", "limit": PAGE_SIZE, "offset": offset},
            )
            rows = body.get("data")
            if not isinstance(rows, list):
                raise GatewayApiError("invalid answer")
            for row in rows:
                call = _parse(HeldCall, row)
                calls[call.id] = call
            # A page moves when a call is decided meanwhile; the next poll sees the rest.
            if len(rows) < PAGE_SIZE:
                break
            offset += PAGE_SIZE
        return sorted(calls.values(), key=lambda call: (call.requested_at_ms, call.id))

    async def read(self, approval_id: str) -> HeldCallDetail:
        body = await self._call("GET", _path(approval_id))
        return _matching(HeldCallDetail, body, approval_id)

    # ``approver`` names the person. The gateway stores it as a claim of this client,
    # next to the operator key that it verified.
    async def approve(
        self, approval_id: str, *, acknowledge_hidden: bool, approver: str
    ) -> HeldCall:
        body = await self._call(
            "POST",
            f"{_path(approval_id)}/approve",
            json_body={"acknowledge_hidden": acknowledge_hidden, "approver": approver},
        )
        return _matching(HeldCall, body, approval_id)

    async def reject(self, approval_id: str, *, approver: str) -> HeldCall:
        body = await self._call(
            "POST", f"{_path(approval_id)}/reject", json_body={"approver": approver}
        )
        return _matching(HeldCall, body, approval_id)

    async def _call(
        self,
        method: str,
        path: str,
        params: dict[str, str | int] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            response = await self._client.request(method, path, params=params, json=json_body)
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            raise GatewayApiError(f"no answer ({type(error).__name__})") from error
        try:
            body = response.json()
        except ValueError:
            body = None
        if response.status_code != 200:
            raise GatewayApiError(_reason(body), response.status_code)
        if not isinstance(body, dict):
            raise GatewayApiError("invalid answer")
        return body


def _path(approval_id: str) -> str:
    return f"/api/v1/tool-approvals/{quote(approval_id, safe='')}"


def _reason(body: Any) -> str:
    if not isinstance(body, dict) or not isinstance(body.get("error"), str):
        return "no reason given"
    detail = body.get("detail")
    text = f"{body['error']}: {detail}" if isinstance(detail, str) else body["error"]
    return " ".join(text.split())[:300]


def _parse[T: BaseModel](kind: type[T], data: Any) -> T:
    try:
        return kind.model_validate(data)
    except ValidationError:
        # Without the details: they repeat the arguments of the call.
        raise GatewayApiError("invalid answer") from None


def _matching[T: HeldCall](kind: type[T], body: dict[str, Any], approval_id: str) -> T:
    call = _parse(kind, body.get("data"))
    if call.id != approval_id:
        raise GatewayApiError("the answer is about another call")
    return call
