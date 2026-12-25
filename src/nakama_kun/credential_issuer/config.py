"""Settings of the credential issuer.

Read from the process environment only. The issuer never reads the ``.env`` file of
the agent, and its management key does not belong there.
"""

from typing import Annotated, Any

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from nakama_kun.secret_file import resolve_secret

_MAX_SCOPE_ENTRIES = 100  # the gateway's own limit


class IssuerSettings(BaseSettings):
    """What the issuer may hand out, and to whom."""

    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    host: str = Field(default="127.0.0.1", validation_alias="NAKAMA_ISSUER_HOST")
    port: int = Field(default=8770, ge=1, le=65535, validation_alias="NAKAMA_ISSUER_PORT")
    # Root of the management API, for example http://server:4001.
    gateway_url: str = Field(min_length=1, validation_alias="NAKAMA_ISSUER_GATEWAY_URL")
    # Gateway agent that every credential belongs to.
    agent_id: str = Field(
        pattern=r"^[A-Za-z0-9._:-]{1,128}$", validation_alias="NAKAMA_ISSUER_AGENT_ID"
    )
    # Append-only record of leases; also how a restarted issuer finds open ones.
    ledger_file: str = Field(min_length=1, validation_alias="NAKAMA_ISSUER_LEDGER_FILE")

    management_key: SecretStr | None = Field(
        default=None, validation_alias="NAKAMA_ISSUER_MANAGEMENT_KEY"
    )
    management_key_file: str | None = Field(
        default=None, validation_alias="NAKAMA_ISSUER_MANAGEMENT_KEY_FILE"
    )
    token: SecretStr | None = Field(default=None, validation_alias="NAKAMA_ISSUER_TOKEN")
    token_file: str | None = Field(default=None, validation_alias="NAKAMA_ISSUER_TOKEN_FILE")

    # Exact names, or patterns with * and ?. Required: there is no "anything" default.
    models: Annotated[list[str], NoDecode] = Field(validation_alias="NAKAMA_ISSUER_MODELS")
    tools: Annotated[list[str], NoDecode] = Field(validation_alias="NAKAMA_ISSUER_TOOLS")
    providers: Annotated[list[str], NoDecode] = Field(
        default=["openai"], validation_alias="NAKAMA_ISSUER_PROVIDERS"
    )
    # Also issue a second credential per task, for MCP requests only.
    mcp: bool = Field(default=False, validation_alias="NAKAMA_ISSUER_MCP")

    ttl_secs: int = Field(default=2100, ge=60, le=86400, validation_alias="NAKAMA_ISSUER_TTL_SECS")
    lease_secs: int = Field(
        default=120, ge=30, le=3600, validation_alias="NAKAMA_ISSUER_LEASE_SECS"
    )
    max_leases: int = Field(default=20, ge=1, le=1000, validation_alias="NAKAMA_ISSUER_MAX_LEASES")

    @field_validator("models", "tools", "providers", mode="before")
    @classmethod
    def _split(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @field_validator("models", "tools")
    @classmethod
    def _plain_patterns(cls, value: list[str]) -> list[str]:
        if len(value) > _MAX_SCOPE_ENTRIES:
            raise ValueError(f"at most {_MAX_SCOPE_ENTRIES} entries")
        if any("[" in pattern for pattern in value):
            raise ValueError("only * and ? are wildcards; [ is not supported")
        return value

    @field_validator("providers")
    @classmethod
    def _model_providers(cls, value: list[str]) -> list[str]:
        if not value or not set(value) <= {"openai", "anthropic"}:
            raise ValueError("must list openai, anthropic or both")
        return value

    def read_management_key(self) -> SecretStr:
        return resolve_secret(
            self.management_key, self.management_key_file, "NAKAMA_ISSUER_MANAGEMENT_KEY"
        )

    def read_token(self) -> SecretStr:
        """The token of the agent; short ones are refused."""
        token = resolve_secret(self.token, self.token_file, "NAKAMA_ISSUER_TOKEN")
        if len(token.get_secret_value()) < 32:
            raise ValueError("NAKAMA_ISSUER_TOKEN must have at least 32 characters")
        return token
