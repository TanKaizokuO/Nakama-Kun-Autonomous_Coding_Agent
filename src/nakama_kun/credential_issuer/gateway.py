"""The three management API calls that the issuer makes."""

from dataclasses import dataclass
from types import TracebackType
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import SecretStr

TIMEOUT_S = 10.0


class GatewayError(Exception):
    """The gateway did not do what was asked. ``status`` is None without an answer."""

    def __init__(self, reason: str, status: int | None = None) -> None:
        super().__init__(reason)
        self.status = status


@dataclass(frozen=True)
class IssuedCredential:
    credential_id: str
    secret: SecretStr
    expires_at_ms: int


class GatewayAdmin:
    """Issues and revokes credentials of one gateway agent."""

    def __init__(
        self,
        url: str,
        key: SecretStr,
        agent_id: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._agent_id = agent_id
        self._credentials = f"/api/v1/agents/{quote(agent_id, safe='')}/credentials"
        self._client = httpx.AsyncClient(
            base_url=url.rstrip("/"),
            headers={"authorization": f"Bearer {key.get_secret_value()}"},
            timeout=TIMEOUT_S,
            transport=transport,
            # No proxy from the environment and no redirect may see the key.
            trust_env=False,
            follow_redirects=False,
        )

    async def __aenter__(self) -> "GatewayAdmin":
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        await self._client.aclose()

    async def issue(self, ttl_secs: int, scope: dict[str, list[str]]) -> IssuedCredential:
        """Issue a credential; the gateway agent is registered on first use."""
        body = {"ttl_secs": ttl_secs, "scope": scope}
        response = await self._send("POST", self._credentials, body)
        if response.status_code == 404:
            registered = await self._send("POST", "/api/v1/agents", {"id": self._agent_id})
            # 409: somebody else registered it in the meantime.
            if registered.status_code not in (201, 409):
                raise _refusal("register the agent", registered)
            response = await self._send("POST", self._credentials, body)
        if response.status_code != 201:
            raise _refusal("issue a credential", response)
        try:
            data = response.json()["data"]
            credential_id, secret = data["credential_id"], data["credential"]
            expires_at_ms = data["expires_at_ms"]
        except (ValueError, KeyError, TypeError):
            raise GatewayError("the gateway sent an invalid credential answer", 201) from None
        if not (
            isinstance(credential_id, str)
            and isinstance(secret, str)
            and secret
            and isinstance(expires_at_ms, int)
        ):
            raise GatewayError("the gateway sent an invalid credential answer", 201)
        return IssuedCredential(credential_id, SecretStr(secret), expires_at_ms)

    async def revoke(self, credential_id: str) -> None:
        """Safe to repeat; a credential that does not exist counts as revoked."""
        path = f"{self._credentials}/{quote(credential_id, safe='')}"
        response = await self._send("DELETE", path)
        if response.status_code not in (200, 404):
            raise _refusal("revoke a credential", response)

    async def _send(self, method: str, path: str, body: Any = None) -> httpx.Response:
        try:
            return await self._client.request(method, path, json=body)
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            raise GatewayError(f"the gateway cannot be reached: {type(error).__name__}") from error


def _refusal(action: str, response: httpx.Response) -> GatewayError:
    """The gateway's own error code; its bodies hold no secrets on an error."""
    try:
        body = response.json()
    except ValueError:
        body = None
    code = body.get("error") if isinstance(body, dict) else None
    reason = " ".join(code.split())[:200] if isinstance(code, str) else "no reason given"
    return GatewayError(
        f"the gateway did not {action}: HTTP {response.status_code}, {reason}",
        response.status_code,
    )
