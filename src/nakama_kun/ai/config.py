from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from nakama_kun.ai.exceptions import ConfigurationError
from nakama_kun.config import find_env_file


def _default_provider() -> str:
    # Imported late: the providers package itself imports this module.
    from nakama_kun.ai.providers.presets import DEFAULT_PROVIDER

    return DEFAULT_PROVIDER


class AISettings(BaseSettings):
    """Configuration system for nakama_kun's AI layer."""

    model_config = SettingsConfigDict(
        env_file=find_env_file(),
        env_file_encoding="utf-8",
        extra="ignore",
        # Lets code pass the field names as keywords, not only the env names.
        populate_by_name=True,
    )

    llm_provider: str = Field(
        default_factory=_default_provider, validation_alias="LLM_PROVIDER"
    )
    llm_model: str | None = Field(default=None, validation_alias="LLM_MODEL")
    llm_base_url: str | None = Field(default=None, validation_alias="LLM_BASE_URL")
    llm_api_key: SecretStr | None = Field(default=None, validation_alias="LLM_API_KEY")
    agentledger_credential: SecretStr | None = Field(
        default=None, validation_alias="AGENTLEDGER_CREDENTIAL"
    )
    # Keys the hash of the user label, so it stays the same across credentials.
    user_label_key: SecretStr | None = Field(
        default=None, validation_alias="NAKAMA_USER_LABEL_KEY"
    )
    hf_token: str | None = Field(default=None, validation_alias="HF_TOKEN")
    # Overrides the capability table, mainly for local models.
    llm_supports_tools: bool | None = Field(
        default=None, validation_alias="LLM_SUPPORTS_TOOLS"
    )

    # How long the provider may stay silent. A local model on a CPU can need minutes.
    llm_timeout_s: float = Field(
        default=60.0, gt=0, allow_inf_nan=False, validation_alias="LLM_TIMEOUT_S"
    )

    @field_validator("llm_provider")
    @classmethod
    def _normalize_provider(cls, value: str) -> str:
        return value.strip().lower()

    @property
    def model(self) -> str:
        """Model id to send to the provider, with friendly names resolved."""
        from nakama_kun.ai.providers.presets import get_preset
        from nakama_kun.ai.registry.models import get_model_identifier

        name = self.llm_model or get_preset(self.llm_provider).default_model
        if not name:
            raise ConfigurationError(
                f"No model configured for provider '{self.llm_provider}'. Set LLM_MODEL."
            )
        return get_model_identifier(self.llm_provider, name)

    @property
    def base_url(self) -> str:
        """API root of the configured provider."""
        from nakama_kun.ai.providers.presets import get_preset

        url = self.llm_base_url or get_preset(self.llm_provider).base_url
        if not url:
            raise ConfigurationError(
                f"No base URL configured for provider '{self.llm_provider}'. Set LLM_BASE_URL."
            )
        return url
