"""HTTP interface of the credential issuer."""

import asyncio
import contextlib
import hmac
from collections.abc import AsyncIterator
from typing import Annotated, Any

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from nakama_kun.credential_issuer.config import IssuerSettings
from nakama_kun.credential_issuer.gateway import GatewayAdmin, GatewayError
from nakama_kun.credential_issuer.leases import (
    LeaseManager,
    LedgerError,
    PolicyError,
    TooManyLeasesError,
)
from nakama_kun.credential_issuer.ledger import LeaseLedger

SWEEP_EVERY_S = 5.0

# No wildcards: the gateway would read them as a pattern, wider than what was checked.
ExactName = Annotated[str, Field(min_length=1, max_length=256, pattern=r"^[^*?\[\s]+$")]


class LeaseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(pattern=r"^[A-Za-z0-9._:-]{1,128}$")
    # The keyed hash only, so that no raw user id reaches the ledger.
    user: str = Field(pattern=r"^[0-9a-f]{32}$")
    provider: str = Field(pattern=r"^[a-z0-9]{1,32}$")
    model: ExactName
    tools: list[ExactName] = Field(max_length=100)


async def _sweep_forever(leases: LeaseManager) -> None:
    while True:
        await asyncio.sleep(SWEEP_EVERY_S)
        try:
            await leases.sweep()
        except Exception as error:
            # The loop must survive: it is what ends the leases of crashed tasks.
            logger.error(f"Lease sweep failed: {type(error).__name__}")


def create_app(
    settings: IssuerSettings, transport: httpx.AsyncBaseTransport | None = None
) -> FastAPI:
    """Build the service. Raises ValueError for a missing key or token."""
    key = settings.read_management_key()
    expected = f"Bearer {settings.read_token().get_secret_value()}".encode()
    gateway = GatewayAdmin(settings.gateway_url, key, settings.agent_id, transport)
    leases = LeaseManager(settings, gateway, LeaseLedger(settings.ledger_file))

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        leases.restore()
        async with gateway:
            sweeper = asyncio.create_task(_sweep_forever(leases))
            try:
                yield
            finally:
                # Leases stay open on purpose: a restarted issuer takes them over.
                sweeper.cancel()
                await asyncio.gather(sweeper, return_exceptions=True)

    async def require_token(request: Request) -> None:
        given = request.headers.get("authorization", "").encode()
        if not hmac.compare_digest(given, expected):
            raise HTTPException(status_code=401, detail="invalid token")

    # No generated docs: they would be readable without the token.
    app = FastAPI(
        title="Nakama credential issuer",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.leases = leases

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, error: RequestValidationError) -> JSONResponse:
        # Field names only; the default answer repeats the input.
        fields = sorted({".".join(str(part) for part in item["loc"]) for item in error.errors()})
        return JSONResponse({"detail": f"invalid request: {', '.join(fields)}"}, status_code=422)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/leases", status_code=201, dependencies=[Depends(require_token)])
    async def issue(request: LeaseRequest, response: Response) -> dict[str, Any]:
        try:
            grant = await leases.issue(
                task_id=request.task_id,
                user=request.user,
                provider=request.provider,
                model=request.model,
                tools=request.tools,
            )
        except PolicyError as error:
            logger.warning(f"Refused task {request.task_id}: {error}")
            raise HTTPException(status_code=403, detail=str(error)) from None
        except TooManyLeasesError as error:
            raise HTTPException(status_code=429, detail=str(error)) from None
        except LedgerError as error:
            logger.error(str(error))
            raise HTTPException(status_code=500, detail="the ledger is not writable") from None
        except GatewayError as error:
            logger.error(f"No credential for task {request.task_id}: {error}")
            raise HTTPException(status_code=502, detail=str(error)) from None
        response.headers["cache-control"] = "no-store"
        body: dict[str, Any] = {
            "lease_id": grant.lease.lease_id,
            "credential": grant.credential.get_secret_value(),
            "expires_at_ms": grant.lease.expires_at_ms,
            # Three chances before the lease lapses.
            "heartbeat_secs": settings.lease_secs // 3,
        }
        if grant.tool_credential is not None:
            body["tool_credential"] = grant.tool_credential.get_secret_value()
        return body

    @app.post(
        "/v1/leases/{lease_id}/heartbeat", status_code=204, dependencies=[Depends(require_token)]
    )
    async def heartbeat(lease_id: str) -> Response:
        if not leases.renew(lease_id):
            raise HTTPException(status_code=404, detail="no such lease")
        return Response(status_code=204)

    @app.delete("/v1/leases/{lease_id}", status_code=204, dependencies=[Depends(require_token)])
    async def end(lease_id: str) -> Response:
        ended = await leases.end(lease_id, "task ended")
        if ended is None:
            raise HTTPException(status_code=404, detail="no such lease")
        # 202: the gateway did not answer, the sweep keeps trying.
        return Response(status_code=204 if ended else 202)

    return app
