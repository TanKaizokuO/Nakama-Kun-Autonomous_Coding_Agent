import asyncio
from unittest.mock import AsyncMock, MagicMock

import openai
import pytest

from nakama_kun.ai.config import AISettings
from nakama_kun.ai.exceptions import (
    AIError,
    APIKeyNotFoundError,
    InvalidModelError,
    NetworkError,
    RateLimitError,
)
from nakama_kun.ai.models.message import Message
from nakama_kun.ai.providers.openai_compatible import OpenAICompatibleProvider
from nakama_kun.ai.services.chat_service import ChatService


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear environment variables to ensure hermetic tests."""
    for name in (
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "AGENTLEDGER_CREDENTIAL",
        "GATEWAY_CREDENTIAL",
    ):
        monkeypatch.delenv(name, raising=False)


def test_ai_settings_default() -> None:
    settings = AISettings(_env_file=None, llm_api_key="secret-key")
    assert settings.model == "openai/gpt-5"
    assert settings.base_url == "https://openrouter.ai/api/v1"


def test_ai_settings_aliases() -> None:
    settings = AISettings(_env_file=None, llm_api_key="secret-key", llm_model="claude")
    # The property should map the friendly name via the registry
    assert settings.model == "anthropic/claude-sonnet-4"


def test_missing_api_key() -> None:
    settings = AISettings(_env_file=None, llm_api_key=None)
    provider = OpenAICompatibleProvider(settings)

    async def run_test() -> None:
        # Raised as itself, not wrapped into a generic AIError.
        with pytest.raises(APIKeyNotFoundError, match="openrouter.*LLM_API_KEY"):
            await provider.generate([Message(role="user", content="Ping")])

    asyncio.run(run_test())


def test_chat_service_chat_flow() -> None:
    settings = AISettings(_env_file=None, llm_api_key="test-key")
    provider = OpenAICompatibleProvider(settings)

    # Mock provider generate
    mock_response = MagicMock()
    mock_response.content = "This is a test response."
    mock_response.model = "openai/gpt-5"
    mock_response.usage.prompt_tokens = 10
    mock_response.usage.completion_tokens = 20
    mock_response.usage.total_tokens = 30
    mock_response.latency = 0.5
    mock_response.choices = [
        MagicMock(
            finish_reason="stop",
            message=MagicMock(
                content="This is a test response.", tool_calls=None
            ),
        )
    ]

    provider.generate = AsyncMock(return_value=mock_response)
    chat_service = ChatService(provider)

    async def run_test() -> None:
        response = await chat_service.chat("Ping")
        assert response.content == "This is a test response."
        assert len(chat_service.history) == 2
        assert chat_service.history[0].role == "user"
        assert chat_service.history[0].content == "Ping"
        assert chat_service.history[1].role == "assistant"
        assert chat_service.history[1].content == "This is a test response."

    asyncio.run(run_test())


def _status_error(cls: type[openai.APIStatusError]) -> openai.APIStatusError:
    return cls(message="boom", response=MagicMock(), body=None)


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (_status_error(openai.RateLimitError), RateLimitError),
        (openai.APIConnectionError(message="Conn error", request=MagicMock()), NetworkError),
        (_status_error(openai.AuthenticationError), APIKeyNotFoundError),
        (_status_error(openai.NotFoundError), InvalidModelError),
        (_status_error(openai.InternalServerError), AIError),
        (ValueError("boom"), AIError),
    ],
)
def test_provider_exception_mapping(raised: Exception, expected: type[AIError]) -> None:
    settings = AISettings(_env_file=None, llm_api_key="test-key")
    provider = OpenAICompatibleProvider(settings)

    # We mock the internal AsyncOpenAI client
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=raised)
    provider._client = mock_client
    messages = [Message(role="user", content="Ping")]

    async def stream() -> None:
        async for _ in provider.generate_stream(messages):
            pass

    async def run_test() -> None:
        for call in (provider.generate(messages), stream(), provider.verify_connectivity()):
            with pytest.raises(AIError) as exc_info:
                await call
            assert type(exc_info.value) is expected
            assert "openrouter" in str(exc_info.value)

    asyncio.run(run_test())
