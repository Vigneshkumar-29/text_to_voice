"""Application configuration loaded from environment variables and .env files."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final
from urllib.parse import urlparse

from dotenv import load_dotenv

DEFAULT_HF_MODEL_ID: Final[str] = "hexgrad/Kokoro-82M"
DEFAULT_HF_PROVIDER: Final[str] = "fal-ai"
DEFAULT_HF_TIMEOUT_SECONDS: Final[float] = 60.0
DEFAULT_HF_MAX_RETRIES: Final[int] = 2

DEFAULT_OLLAMA_BASE_URL: Final[str] = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL: Final[str] = "llama3.1:latest"
DEFAULT_OLLAMA_TIMEOUT_SECONDS: Final[float] = 60.0

DEFAULT_MAX_CHUNK_CHARS: Final[int] = 450
DEFAULT_APP_TITLE: Final[str] = "Kokoro Text-to-Voice Agent"


def _parse_positive_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}.") from exc
    if value <= 0:
        raise ValueError(f"Environment variable {name} must be > 0, got {value}.")
    return value


def _parse_positive_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc
    if value <= 0:
        raise ValueError(f"Environment variable {name} must be > 0, got {value}.")
    return value


def _parse_non_negative_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc
    if value < 0:
        raise ValueError(f"Environment variable {name} must be >= 0, got {value}.")
    return value


def _normalize_http_url(name: str, raw_url: str) -> str:
    cleaned = raw_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"Environment variable {name} must be a valid http(s) URL, got {raw_url!r}."
        )
    return cleaned


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration for TTS, local Ollama LLM, and UI."""

    hf_token: str = ""
    hf_model_id: str = DEFAULT_HF_MODEL_ID
    hf_provider: str = DEFAULT_HF_PROVIDER
    hf_timeout_seconds: float = DEFAULT_HF_TIMEOUT_SECONDS
    hf_max_retries: int = DEFAULT_HF_MAX_RETRIES

    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    ollama_timeout_seconds: float = DEFAULT_OLLAMA_TIMEOUT_SECONDS

    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS
    app_title: str = DEFAULT_APP_TITLE

    def __post_init__(self) -> None:
        object.__setattr__(self, "hf_token", self.hf_token.strip())
        object.__setattr__(self, "hf_model_id", self.hf_model_id.strip())
        object.__setattr__(self, "hf_provider", self.hf_provider.strip())
        object.__setattr__(self, "ollama_model", self.ollama_model.strip())
        object.__setattr__(self, "app_title", self.app_title.strip())
        object.__setattr__(
            self,
            "ollama_base_url",
            _normalize_http_url("OLLAMA_BASE_URL", self.ollama_base_url),
        )

        if not self.hf_model_id:
            raise ValueError("hf_model_id must not be empty.")
        if not self.hf_provider:
            raise ValueError("hf_provider must not be empty.")
        if self.hf_timeout_seconds <= 0:
            raise ValueError("hf_timeout_seconds must be > 0.")
        if self.hf_max_retries < 0:
            raise ValueError("hf_max_retries must be >= 0.")
        if not self.ollama_model:
            raise ValueError("ollama_model must not be empty.")
        if self.ollama_timeout_seconds <= 0:
            raise ValueError("ollama_timeout_seconds must be > 0.")
        if self.max_chunk_chars <= 0:
            raise ValueError("max_chunk_chars must be > 0.")

    @property
    def has_hf_token(self) -> bool:
        """Return True when a non-empty Hugging Face token is configured."""
        return bool(self.hf_token.strip())

    @property
    def masked_hf_token(self) -> str:
        """Return a redacted representation of the token safe for display/logging."""
        token = self.hf_token.strip()
        if not token:
            return "<not set>"
        if len(token) <= 8:
            return "***"
        return f"{token[:4]}...{token[-4:]}"

    def with_overrides(self, **kwargs: object) -> AppConfig:
        """Return a new validated AppConfig with selected fields replaced."""
        return replace(self, **kwargs)

    def __repr__(self) -> str:
        return (
            f"AppConfig(hf_token={self.masked_hf_token!r}, "
            f"hf_model_id={self.hf_model_id!r}, "
            f"hf_provider={self.hf_provider!r}, "
            f"ollama_base_url={self.ollama_base_url!r}, "
            f"ollama_model={self.ollama_model!r}, "
            f"max_chunk_chars={self.max_chunk_chars})"
        )


def _get_env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


def load_config(
    env_path: str | Path | None = None,
    hf_token_override: str | None = None,
) -> AppConfig:
    """Load configuration from `.env` (if present) and process environment variables."""
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)

    raw_token = (
        hf_token_override
        if hf_token_override is not None
        else os.getenv("HF_TOKEN", "")
    )

    ollama_url = _normalize_http_url(
        "OLLAMA_BASE_URL",
        _get_env_str("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
    )

    return AppConfig(
        hf_token=raw_token.strip(),
        hf_model_id=_get_env_str("HF_MODEL_ID", DEFAULT_HF_MODEL_ID),
        hf_provider=_get_env_str("HF_PROVIDER", DEFAULT_HF_PROVIDER),
        hf_timeout_seconds=_parse_positive_float(
            "HF_TIMEOUT_SECONDS", DEFAULT_HF_TIMEOUT_SECONDS
        ),
        hf_max_retries=_parse_non_negative_int("HF_MAX_RETRIES", DEFAULT_HF_MAX_RETRIES),
        ollama_base_url=ollama_url,
        ollama_model=_get_env_str("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        ollama_timeout_seconds=_parse_positive_float(
            "OLLAMA_TIMEOUT_SECONDS", DEFAULT_OLLAMA_TIMEOUT_SECONDS
        ),
        max_chunk_chars=_parse_positive_int("MAX_CHUNK_CHARS", DEFAULT_MAX_CHUNK_CHARS),
        app_title=_get_env_str("APP_TITLE", DEFAULT_APP_TITLE),
    )
