"""Remote embeddings must only ever use the RAG subsystem's own credentials."""

from __future__ import annotations

import pytest

from nakama_kun.config.rag import RAGSettings
from nakama_kun.rag import (
    BGEM3EmbeddingProvider,
    OpenAIEmbeddingProvider,
    get_embedding_provider,
)

_DEFAULT_BASE_URLS = [
    ("openai", "https://api.openai.com/v1"),
    ("openrouter", "https://openrouter.ai/api/v1"),
]


@pytest.fixture(autouse=True)
def llm_credentials_only(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LLM_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(name, "llm-key")
    monkeypatch.setenv("LLM_BASE_URL", "http://llm.invalid/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://llm.invalid/v1")
    monkeypatch.delenv("RAG_EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("RAG_EMBEDDING_BASE_URL", raising=False)
    # Keep the local fallback from loading a real model.
    monkeypatch.setattr("nakama_kun.rag.model_manager.load_bgem3_model", lambda: None)


@pytest.mark.parametrize("provider_type", ["openai", "openrouter"])
def test_without_a_rag_key_embeddings_stay_local(
    monkeypatch: pytest.MonkeyPatch, provider_type: str
) -> None:
    monkeypatch.setenv("RAG_EMBEDDING_PROVIDER", provider_type)

    provider = get_embedding_provider(RAGSettings())

    assert isinstance(provider, BGEM3EmbeddingProvider)


@pytest.mark.parametrize(("provider_type", "base_url"), _DEFAULT_BASE_URLS)
def test_rag_key_goes_to_the_matching_service(
    monkeypatch: pytest.MonkeyPatch, provider_type: str, base_url: str
) -> None:
    monkeypatch.setenv("RAG_EMBEDDING_PROVIDER", provider_type)
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "rag-key")

    provider = get_embedding_provider(RAGSettings())

    assert isinstance(provider, OpenAIEmbeddingProvider)
    assert (provider.api_key, provider.base_url) == ("rag-key", base_url)


def test_explicit_embedding_base_url_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "rag-key")
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "http://embeddings.invalid/v1")

    provider = get_embedding_provider(RAGSettings())

    assert isinstance(provider, OpenAIEmbeddingProvider)
    assert (provider.api_key, provider.base_url) == ("rag-key", "http://embeddings.invalid/v1")
