"""One short-lived gateway credential per task, fetched from the credential issuer.

The issuer (``nakama_kun.credential_issuer``) is a separate process that holds the
gateway's management key; this process only ever sees credentials of its own tasks.
Without ``NAKAMA_CREDENTIAL_ISSUER_URL`` nothing here is active and the static
``AGENTLEDGER_CREDENTIAL`` is used.

The active credential is a context variable, like the task label, because the web
app shares one provider between concurrent tasks.
"""

import asyncio
import contextlib
import contextvars
from collections.abc import AsyncIterator, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from loguru import logger
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from nakama_kun.ai.exceptions import ConfigurationError, CredentialIssuerError
from nakama_kun.ai.interfaces import LLMProvider
from nakama_kun.ai.task_label import task_label
from nakama_kun.config import find_env_file
from nakama_kun.secret_file import resolve_secret

# Issuing includes a round trip from the issuer to the gateway.
ISSUE_TIMEOUT_S = 20.0


class CredentialIssuerSettings(BaseSettings):
    """Where the agent gets its task credentials."""

    model_config = SettingsConfigDict(
        env_file=find_env_file(),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    url: str | None = Field(default=None, validation_alias="NAKAMA_CREDENTIAL_ISSUER_URL")
    token: SecretStr | None = Field(
        default=None, validation_alias="NAKAMA_CREDENTIAL_ISSUER_TOKEN"
    )
    token_file: str | None = Field(
        default=None, validation_alias="NAKAMA_CREDENTIAL_ISSUER_TOKEN_FILE"
    )

    @property
    def enabled(self) -> bool:
        return bool(self.url and self.url.strip())


@dataclass(frozen=True)
class TaskCredential:
    """The credential of one task; ``repr`` does not show the secrets."""

    lease_id: str
    task_id: str
    credential: SecretStr
    # For MCP requests, when the issuer is set up to give one.
    tool_credential: SecretStr | None
    heartbeat_s: float


_current: contextvars.ContextVar[TaskCredential | None] = contextvars.ContextVar(
    "task_credential", default=None
)


def current_task_credential() -> TaskCredential | None:
    return _current.get()


def _parse_lease(body: Any, task_id: str) -> TaskCredential:
    """Raises ValueError, without the body: it can hold a credential."""
    if not isinstance(body, dict):
        raise ValueError("not an object")
    lease_id, credential = body.get("lease_id"), body.get("credential")
    tool_credential, heartbeat = body.get("tool_credential"), body.get("heartbeat_secs")
    if not (isinstance(lease_id, str) and lease_id):
        raise ValueError("no lease_id")
    if not (isinstance(credential, str) and credential):
        raise ValueError("no credential")
    if tool_credential is not None and not (isinstance(tool_credential, str) and tool_credential):
        raise ValueError("invalid tool_credential")
    if isinstance(heartbeat, bool) or not isinstance(heartbeat, int | float) or heartbeat <= 0:
        raise ValueError("invalid heartbeat_secs")
    return TaskCredential(
        lease_id=lease_id,
        task_id=task_id,
        credential=SecretStr(credential),
        tool_credential=SecretStr(tool_credential) if tool_credential else None,
        heartbeat_s=float(heartbeat),
    )


class TaskCredentialProvider:
    """Client of the credential issuer."""

    def __init__(
        self, url: str, token: SecretStr, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._url = url.strip().rstrip("/")
        self._token = token
        self._transport = transport

    @classmethod
    def from_env(cls) -> "TaskCredentialProvider | None":
        """The configured issuer, or None when the static credential is in use."""
        settings = CredentialIssuerSettings()
        if not settings.enabled or settings.url is None:
            return None
        try:
            token = resolve_secret(
                settings.token, settings.token_file, "NAKAMA_CREDENTIAL_ISSUER_TOKEN"
            )
        except ValueError as error:
            raise ConfigurationError(str(error)) from None
        return cls(settings.url, token)

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            headers={"authorization": f"Bearer {self._token.get_secret_value()}"},
            timeout=ISSUE_TIMEOUT_S,
            transport=self._transport,
            # No proxy from the environment and no redirect may see the token.
            trust_env=False,
            follow_redirects=False,
        )

    @contextlib.asynccontextmanager
    async def scope(
        self, *, task_id: str, user: str, wire: str, model: str, tools: Sequence[str]
    ) -> AsyncIterator[TaskCredential]:
        """Hold a fresh credential for the block and have it revoked afterwards.

        ``user`` is the keyed hash that the gateway also gets.

        Raises:
            CredentialIssuerError: There is no credential, so the task must not start.
        """
        async with self._client() as client:
            lease = await self._issue(
                client,
                {
                    "task_id": task_id,
                    "user": user,
                    "provider": wire,
                    "model": model,
                    "tools": list(tools),
                },
            )
            heartbeat = asyncio.create_task(self._keep_alive(client, lease))
            token = _current.set(lease)
            try:
                yield lease
            finally:
                _current.reset(token)
                heartbeat.cancel()
                await asyncio.gather(heartbeat, return_exceptions=True)
                await self._release(client, lease)

    async def _issue(self, client: httpx.AsyncClient, request: dict[str, Any]) -> TaskCredential:
        """One attempt: a lost answer leaves a lease that lapses without heartbeats."""
        try:
            response = await client.post(f"{self._url}/v1/leases", json=request)
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            raise CredentialIssuerError(
                "The credential issuer cannot be reached "
                f"({type(error).__name__}). The task was not started."
            ) from error
        if response.status_code != 201:
            raise CredentialIssuerError(
                f"The credential issuer refused a credential (HTTP {response.status_code}: "
                f"{_reason(response)}). The task was not started."
            )
        try:
            return _parse_lease(response.json(), request["task_id"])
        except ValueError:
            raise CredentialIssuerError(
                "The credential issuer sent an invalid answer. The task was not started."
            ) from None

    async def _keep_alive(self, client: httpx.AsyncClient, lease: TaskCredential) -> None:
        """Tell the issuer that the task still runs; it revokes the credential otherwise."""
        while True:
            await asyncio.sleep(lease.heartbeat_s)
            try:
                response = await client.post(f"{self._url}/v1/leases/{lease.lease_id}/heartbeat")
            except httpx.HTTPError as error:
                logger.warning(f"Credential heartbeat failed: {type(error).__name__}")
                continue
            if response.status_code == 404:
                # The next model call gets 401 from the gateway, which ends the task.
                logger.warning("The credential issuer has ended this task's credential.")
                return
            if response.status_code != 204:
                logger.warning(f"Credential heartbeat refused: HTTP {response.status_code}")

    async def _release(self, client: httpx.AsyncClient, lease: TaskCredential) -> None:
        """Best effort: without it the lease lapses and the issuer revokes on its own."""
        try:
            response = await client.delete(f"{self._url}/v1/leases/{lease.lease_id}")
            if response.status_code not in (202, 204, 404):
                logger.warning(f"Credential release refused: HTTP {response.status_code}")
        except httpx.HTTPError as error:
            logger.warning(f"Credential release failed: {type(error).__name__}")


def _reason(response: httpx.Response) -> str:
    """The issuer's error text, short and on one line."""
    try:
        body = response.json()
    except ValueError:
        return "no reason given"
    detail = body.get("detail") if isinstance(body, dict) else None
    return " ".join(detail.split())[:300] if isinstance(detail, str) else "no reason given"


def _tool_names(schemas: Iterable[dict[str, Any]]) -> list[str]:
    return sorted({schema["function"]["name"] for schema in schemas})


@contextlib.asynccontextmanager
async def task_credential_scope(
    provider: LLMProvider, tool_schemas: Iterable[dict[str, Any]] = ()
) -> AsyncIterator[TaskCredential | None]:
    """Give the current task its own gateway credential for the block.

    Yields None, and changes nothing, without an issuer or with a provider that is
    not a gateway. A nested scope of the same task shares the outer credential; a
    different task id always gets its own.
    """
    issuer = TaskCredentialProvider.from_env()
    if issuer is None:
        yield None
        return

    # Imported late: presets imports this module.
    from nakama_kun.ai.providers.presets import get_preset, hashed_user

    settings = provider.settings
    preset = get_preset(settings.llm_provider)
    if preset.credential_header is None:
        yield None
        return

    with task_label() as label:
        outer = current_task_credential()
        if outer is not None and outer.task_id == label.task_id:
            yield outer
            return
        async with issuer.scope(
            task_id=label.task_id,
            user=hashed_user(settings, label.user),
            wire=preset.wire,
            model=settings.model,
            tools=_tool_names(tool_schemas),
        ) as lease:
            yield lease
