"""Leases: a gateway credential that lives as long as its task."""

import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from fnmatch import fnmatchcase

from loguru import logger
from pydantic import SecretStr

from nakama_kun.credential_issuer.config import IssuerSettings
from nakama_kun.credential_issuer.gateway import (
    GatewayAdmin,
    GatewayError,
    IssuedCredential,
)
from nakama_kun.credential_issuer.ledger import ISSUED, LeaseLedger

# The clocks of the gateway and of this host may differ by this much.
CLOCK_SKEW_MS = 60_000


class PolicyError(Exception):
    """The request asks for more than the issuer may give."""


class TooManyLeasesError(Exception):
    """The limit of open leases is reached."""


class LedgerError(Exception):
    """The lease could not be recorded, so it was not given out."""


@dataclass
class Lease:
    lease_id: str
    credential_ids: list[str]
    expires_at_ms: int
    # Monotonic time after which a lease without heartbeats is ended.
    renew_by: float
    # Set once the lease is over; a failed revocation is repeated by the sweep.
    end_reason: str | None = None


@dataclass(frozen=True)
class Grant:
    """What the agent gets for a new lease."""

    lease: Lease
    credential: SecretStr
    tool_credential: SecretStr | None


def _wall_ms() -> int:
    return int(time.time() * 1000)


class LeaseManager:
    """Issues, renews and ends leases. For use from one event loop."""

    def __init__(
        self,
        settings: IssuerSettings,
        gateway: GatewayAdmin,
        ledger: LeaseLedger,
        clock: Callable[[], float] = time.monotonic,
        wall_ms: Callable[[], int] = _wall_ms,
    ) -> None:
        self._settings = settings
        self._gateway = gateway
        self._ledger = ledger
        self._clock = clock
        self._wall_ms = wall_ms
        self._leases: dict[str, Lease] = {}
        self._issuing = 0

    @property
    def open_count(self) -> int:
        return len(self._leases)

    def restore(self) -> None:
        """Take over the leases of an earlier run.

        Their tasks may still run, so each gets one more interval to send a heartbeat.
        Raises OSError: without its ledger the issuer must not start.
        """
        for record in self._ledger.open_leases():
            try:
                lease = Lease(
                    lease_id=str(record["lease_id"]),
                    credential_ids=[str(item) for item in record["credential_ids"]],
                    expires_at_ms=int(record["expires_at_ms"]),
                    renew_by=self._clock() + self._settings.lease_secs,
                )
            except (KeyError, TypeError, ValueError):
                logger.warning("Lease ledger: an open lease is damaged and was skipped")
                continue
            self._leases[lease.lease_id] = lease

    def _check_policy(self, provider: str, model: str, tools: list[str]) -> None:
        if provider not in self._settings.providers:
            raise PolicyError(f"provider {provider!r} is not allowed")
        if not any(fnmatchcase(model, pattern) for pattern in self._settings.models):
            raise PolicyError(f"model {model!r} is not allowed")
        refused = [
            tool
            for tool in tools
            if not any(fnmatchcase(tool, pattern) for pattern in self._settings.tools)
        ]
        if refused:
            raise PolicyError(f"tools not allowed: {', '.join(refused)}")

    async def issue(
        self, *, task_id: str, user: str, provider: str, model: str, tools: list[str]
    ) -> Grant:
        """Raises PolicyError, TooManyLeasesError, LedgerError or GatewayError."""
        self._check_policy(provider, model, tools)
        if len(self._leases) + self._issuing >= self._settings.max_leases:
            raise TooManyLeasesError("too many open leases")
        self._issuing += 1
        try:
            issued = await self._issue_credentials(provider, model, tools)
            lease = Lease(
                lease_id=secrets.token_urlsafe(18),
                credential_ids=[item.credential_id for item in issued],
                expires_at_ms=max(item.expires_at_ms for item in issued),
                renew_by=self._clock() + self._settings.lease_secs,
            )
            try:
                self._ledger.append(
                    ISSUED,
                    lease.lease_id,
                    self._wall_ms(),
                    credential_ids=lease.credential_ids,
                    task_id=task_id,
                    user=user,
                    provider=provider,
                    model=model,
                    tools=tools,
                    expires_at_ms=lease.expires_at_ms,
                )
            except OSError as error:
                await self._discard(issued)
                raise LedgerError(f"cannot write the ledger: {type(error).__name__}") from error
            self._leases[lease.lease_id] = lease
        finally:
            self._issuing -= 1
        logger.info(f"Issued a credential for task {task_id}, user {user}, model {model}")
        return Grant(
            lease=lease,
            credential=issued[0].secret,
            tool_credential=issued[1].secret if len(issued) > 1 else None,
        )

    async def _issue_credentials(
        self, provider: str, model: str, tools: list[str]
    ) -> list[IssuedCredential]:
        """The model credential and, if configured, the MCP one.

        Two, because the gateway refuses MCP to any credential whose scope has models.
        """
        ttl = self._settings.ttl_secs
        issued = [
            await self._gateway.issue(
                ttl, {"providers": [provider], "models": [model], "tools": tools}
            )
        ]
        if self._settings.mcp:
            try:
                issued.append(
                    await self._gateway.issue(ttl, {"providers": ["mcp"], "tools": tools})
                )
            except GatewayError:
                await self._discard(issued)
                raise
        return issued

    async def _discard(self, issued: list[IssuedCredential]) -> None:
        """Revoke credentials that nobody received; their time to live is the backstop."""
        for item in issued:
            try:
                await self._gateway.revoke(item.credential_id)
            except GatewayError as error:
                logger.warning(f"Unused credential {item.credential_id} stays valid: {error}")

    def renew(self, lease_id: str) -> bool:
        """False when the lease is unknown or over; it never comes back."""
        lease = self._leases.get(lease_id)
        if lease is None or lease.end_reason is not None:
            return False
        lease.renew_by = self._clock() + self._settings.lease_secs
        return True

    async def end(self, lease_id: str, reason: str) -> bool | None:
        """Revoke. None for an unknown lease, False when the sweep has to try again."""
        lease = self._leases.get(lease_id)
        if lease is None:
            return None
        lease.end_reason = lease.end_reason or reason
        for credential_id in lease.credential_ids:
            try:
                await self._gateway.revoke(credential_id)
            except GatewayError as error:
                logger.warning(f"Credential {credential_id} is not revoked yet: {error}")
                return False
        self._close(lease, "revoked", lease.end_reason)
        return True

    def _close(self, lease: Lease, event: str, reason: str) -> None:
        if self._leases.pop(lease.lease_id, None) is None:
            return  # a concurrent end was faster
        try:
            self._ledger.append(event, lease.lease_id, self._wall_ms(), reason=reason)
        except OSError as error:
            # Harmless: a restart revokes it once more.
            logger.error(f"Lease ledger is not writable: {type(error).__name__}")

    async def sweep(self) -> None:
        """End leases without heartbeats and repeat failed revocations."""
        for lease in list(self._leases.values()):
            if self._wall_ms() >= lease.expires_at_ms + CLOCK_SKEW_MS:
                # The gateway already refuses it.
                self._close(lease, "expired", lease.end_reason or "time to live is over")
            elif lease.end_reason is not None:
                await self.end(lease.lease_id, lease.end_reason)
            elif self._clock() > lease.renew_by:
                logger.warning("A task stopped sending heartbeats; revoking its credential")
                await self.end(lease.lease_id, "no heartbeat")
