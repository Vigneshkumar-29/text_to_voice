"""Unit tests for OllamaLLMClient using httpx.MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from src.config import AppConfig
from src.services.llm_client import (
    LLMModelNotFoundError,
    LLMServiceError,
    LLMUnavailableError,
    OllamaLLMClient,
)


def _mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_health_check_ready() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(
            200,
            json={"models": [{"name": "llama3.1:latest"}, {"name": "mistral:latest"}]},
        )

    cfg = AppConfig(ollama_model="llama3.1:latest")
    client = OllamaLLMClient(cfg, http_client=_mock_client(handler))

    status = client.check_health()

    assert status.available is True
    assert status.model_ready is True
    assert status.available_models == ("llama3.1:latest", "mistral:latest")


def test_health_check_missing_model_and_unreachable() -> None:
    def missing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": [{"name": "phi3:latest"}]})

    cfg = AppConfig(ollama_model="llama3.1:latest")
    status_missing = OllamaLLMClient(cfg, http_client=_mock_client(missing_handler)).check_health()
    assert status_missing.available is True
    assert status_missing.model_ready is False
    assert "ollama pull" in status_missing.message

    def unreachable_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    status_down = OllamaLLMClient(cfg, http_client=_mock_client(unreachable_handler)).check_health()
    assert status_down.available is False
    assert status_down.model_ready is False


def test_chat_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["model"] == "llama3.1:latest"
        assert payload["stream"] is False
        assert payload["messages"] == [
            {"role": "system", "content": "Normalize text for speech."},
            {"role": "user", "content": "Dr. Smith paid $42."},
        ]
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "  Doctor Smith paid forty-two dollars.  "}},
        )

    cfg = AppConfig(ollama_model="llama3.1:latest")
    client = OllamaLLMClient(cfg, http_client=_mock_client(handler))

    reply = client.chat("Normalize text for speech.", "Dr. Smith paid $42.")
    assert reply == "Doctor Smith paid forty-two dollars."


def test_chat_error_handling() -> None:
    cfg = AppConfig(ollama_model="llama3.1:latest")

    def not_found_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'llama3.1:latest' not found"})

    with pytest.raises(LLMModelNotFoundError):
        OllamaLLMClient(cfg, http_client=_mock_client(not_found_handler)).chat("sys", "hi")

    def connect_err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMUnavailableError, match="ollama serve"):
        OllamaLLMClient(cfg, http_client=_mock_client(connect_err_handler)).chat("sys", "hi")

    def empty_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "   "}})

    with pytest.raises(LLMServiceError, match="empty"):
        OllamaLLMClient(cfg, http_client=_mock_client(empty_handler)).chat("sys", "hi")
