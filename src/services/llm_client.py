"""Local LLM client for Ollama (llama3.1:latest)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from src.config import AppConfig


class LLMServiceError(Exception):
    """Base error raised by the local Ollama LLM service."""


class LLMUnavailableError(LLMServiceError):
    """Raised when the local Ollama server cannot be reached or times out."""


class LLMModelNotFoundError(LLMServiceError):
    """Raised when the configured Ollama model is not installed locally."""


@dataclass(frozen=True)
class OllamaHealthStatus:
    """Connectivity and model readiness snapshot for the local Ollama server."""

    available: bool
    model_ready: bool
    available_models: tuple[str, ...]
    message: str


def _model_matches(configured_model: str, installed_models: list[str]) -> bool:
    target = configured_model.strip()
    if target in installed_models:
        return True
    if ":" not in target and f"{target}:latest" in installed_models:
        return True
    return False


class OllamaLLMClient:
    """HTTP client communicating with a local Ollama instance."""

    def __init__(
        self,
        config: AppConfig,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._config = config
        self._http_client = http_client

    def _build_client(self, timeout: float) -> httpx.Client:
        return httpx.Client(
            base_url=self._config.ollama_base_url,
            timeout=timeout,
        )

    def check_health(self) -> OllamaHealthStatus:
        """Check if Ollama is reachable and whether the configured model is available."""
        probe_timeout = min(self._config.ollama_timeout_seconds, 5.0)
        try:
            if self._http_client is not None:
                response = self._http_client.get(
                    f"{self._config.ollama_base_url}/api/tags",
                    timeout=probe_timeout,
                )
            else:
                with self._build_client(probe_timeout) as client:
                    response = client.get("/api/tags")
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError as exc:
            return OllamaHealthStatus(
                available=False,
                model_ready=False,
                available_models=(),
                message=f"Ollama not reachable at {self._config.ollama_base_url}: {exc}",
            )
        except ValueError as exc:
            return OllamaHealthStatus(
                available=False,
                model_ready=False,
                available_models=(),
                message=f"Invalid JSON from Ollama /api/tags: {exc}",
            )

        raw_models = payload.get("models") if isinstance(payload, dict) else None
        model_names: list[str] = []
        if isinstance(raw_models, list):
            for entry in raw_models:
                if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                    model_names.append(entry["name"])

        ready = _model_matches(self._config.ollama_model, model_names)
        if ready:
            msg = f"Connected to Ollama ({self._config.ollama_model} ready)."
        else:
            msg = (
                f"Ollama is running, but '{self._config.ollama_model}' was not found. "
                f"Run: ollama pull {self._config.ollama_model}"
            )

        return OllamaHealthStatus(
            available=True,
            model_ready=ready,
            available_models=tuple(model_names),
            message=msg,
        )

    def chat(
        self,
        system_prompt: str,
        user_message: str,
        *,
        temperature: float = 0.3,
        max_tokens: int | None = None,
    ) -> str:
        """Send a non-streaming chat completion request to local Ollama."""
        cleaned_user = user_message.strip()
        if not cleaned_user:
            raise ValueError("user_message must not be empty.")
        if not (0.0 <= temperature <= 2.0):
            raise ValueError(f"temperature must be between 0.0 and 2.0, got {temperature}.")

        messages: list[dict[str, str]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": cleaned_user})

        options: dict[str, Any] = {"temperature": float(temperature)}
        if max_tokens is not None:
            if max_tokens <= 0:
                raise ValueError(f"max_tokens must be > 0, got {max_tokens}.")
            options["num_predict"] = int(max_tokens)

        body: dict[str, Any] = {
            "model": self._config.ollama_model,
            "messages": messages,
            "stream": False,
            "options": options,
        }

        try:
            if self._http_client is not None:
                response = self._http_client.post(
                    f"{self._config.ollama_base_url}/api/chat",
                    json=body,
                    timeout=self._config.ollama_timeout_seconds,
                )
            else:
                with self._build_client(self._config.ollama_timeout_seconds) as client:
                    response = client.post("/api/chat", json=body)
        except (httpx.ConnectError, httpx.TimeoutException) as exc:
            raise LLMUnavailableError(
                f"Cannot reach local Ollama at {self._config.ollama_base_url}. "
                "Ensure Ollama is running (e.g. `ollama serve`)."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMServiceError(f"HTTP error communicating with Ollama: {exc}") from exc

        if response.status_code == 404:
            raise LLMModelNotFoundError(
                f"Model '{self._config.ollama_model}' not found in Ollama. "
                f"Pull it with `ollama pull {self._config.ollama_model}`."
            )

        try:
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            detail = response.text.strip()
            if "not found" in detail.lower():
                raise LLMModelNotFoundError(
                    f"Model '{self._config.ollama_model}' not found in Ollama."
                ) from exc
            raise LLMServiceError(
                f"Ollama returned HTTP {response.status_code}: {detail or exc}"
            ) from exc
        except ValueError as exc:
            raise LLMServiceError("Ollama returned invalid JSON response.") from exc

        if isinstance(data, dict) and isinstance(data.get("error"), str):
            err_msg = data["error"]
            if "not found" in err_msg.lower():
                raise LLMModelNotFoundError(err_msg)
            raise LLMServiceError(f"Ollama error: {err_msg}")

        message = data.get("message") if isinstance(data, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise LLMServiceError("Ollama returned an empty response.")

        return content.strip()
