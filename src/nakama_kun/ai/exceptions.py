"""Custom exception classes for nakama_kun's AI/LLM integration."""


class AIError(Exception):
    """Base exception for all AI/LLM operations."""

    pass


class ConfigurationError(AIError):
    """Raised when configuration is invalid or missing."""

    pass


class APIKeyNotFoundError(ConfigurationError):
    """Raised when an API key is missing."""

    pass


class CredentialIssuerError(AIError):
    """Raised when a task gets no gateway credential, so it must not start."""

    pass


class GatewayRefusedError(AIError):
    """Raised when the gateway will refuse this agent until an operator acts.

    ``code`` is the gateway's own error code, for example ``agent_blocked``.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class RateLimitError(AIError):
    """Raised when LLM provider rate limits are exceeded."""

    pass


class NetworkError(AIError):
    """Raised when unable to reach the provider."""

    pass


class InvalidModelError(AIError):
    """Raised when the configured model is invalid or unavailable."""

    pass
