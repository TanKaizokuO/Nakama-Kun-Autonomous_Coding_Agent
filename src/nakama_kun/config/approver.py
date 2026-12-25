"""Settings of the gateway approval bot (``python -m nakama_kun.telegram.approver``)."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from nakama_kun.config.telegram import _parse_id_list
from nakama_kun.secret_file import resolve_secret


class ApproverSettings(BaseSettings):
    """Who may decide held tool calls, and with which operator key.

    Every name differs from the agent's own Telegram settings, so neither process can
    pick up the bot, the operators or the key of the other by accident.
    """

    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    # Its own bot: Telegram gives each update to one poller, and the agent must not
    # hold a token that can post into the operators' chats.
    bot_token: SecretStr | None = Field(
        default=None, validation_alias="NAKAMA_APPROVER_BOT_TOKEN"
    )
    bot_token_file: str | None = Field(
        default=None, validation_alias="NAKAMA_APPROVER_BOT_TOKEN_FILE"
    )
    # A tenant credential of the gateway with the role tenant_admin.
    operator_key: SecretStr | None = Field(
        default=None, validation_alias="NAKAMA_APPROVER_OPERATOR_KEY"
    )
    operator_key_file: str | None = Field(
        default=None, validation_alias="NAKAMA_APPROVER_OPERATOR_KEY_FILE"
    )
    # Root of the management API, for example http://server:4001.
    gateway_url: str = Field(min_length=1, validation_alias="NAKAMA_APPROVER_GATEWAY_URL")
    # Both are required for a decision, as for the agent's bot.
    chat_ids: Annotated[set[int], NoDecode] = Field(
        min_length=1, validation_alias="NAKAMA_APPROVER_CHAT_IDS"
    )
    user_ids: Annotated[set[int], NoDecode] = Field(
        min_length=1, validation_alias="NAKAMA_APPROVER_USER_IDS"
    )
    # Which person decided what: the gateway only knows the operator key.
    audit_file: str = Field(min_length=1, validation_alias="NAKAMA_APPROVER_AUDIT_FILE")
    poll_secs: float = Field(
        default=3.0, ge=1, le=60, validation_alias="NAKAMA_APPROVER_POLL_SECS"
    )

    @field_validator("chat_ids", "user_ids", mode="before")
    @classmethod
    def _parse_ids(cls, value: Any) -> set[int]:
        return _parse_id_list(value)

    def read_bot_token(self) -> SecretStr:
        return resolve_secret(self.bot_token, self.bot_token_file, "NAKAMA_APPROVER_BOT_TOKEN")

    def read_operator_key(self) -> SecretStr:
        return resolve_secret(
            self.operator_key, self.operator_key_file, "NAKAMA_APPROVER_OPERATOR_KEY"
        )

    def may_decide(self, chat_id: int | None, user_id: int | None) -> bool:
        """Both the chat and the person must be listed; a missing one is refused."""
        return chat_id in self.chat_ids and user_id in self.user_ids
