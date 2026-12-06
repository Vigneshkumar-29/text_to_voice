"""Tests for application configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import (
    DEFAULT_HF_MODEL_ID,
    DEFAULT_HF_PROVIDER,
    DEFAULT_LOCAL_MODEL_PATH,
    DEFAULT_LOCAL_VOICES_PATH,
    DEFAULT_MAX_CHUNK_CHARS,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_TTS_BACKEND,
    AppConfig,
    load_config,
)


def test_load_config_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in (
        "TTS_BACKEND",
        "LOCAL_MODEL_PATH",
        "LOCAL_VOICES_PATH",
        "HF_TOKEN",
        "HF_MODEL_ID",
        "HF_PROVIDER",
        "HF_TIMEOUT_SECONDS",
        "HF_MAX_RETRIES",
        "OLLAMA_BASE_URL",
        "OLLAMA_MODEL",
        "OLLAMA_TIMEOUT_SECONDS",
        "MAX_CHUNK_CHARS",
        "APP_TITLE",
    ):
        monkeypatch.delenv(key, raising=False)

    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    cfg = load_config(env_path=empty_env)

    assert cfg.tts_backend == DEFAULT_TTS_BACKEND
    assert cfg.local_model_path == DEFAULT_LOCAL_MODEL_PATH
    assert cfg.local_voices_path == DEFAULT_LOCAL_VOICES_PATH
    assert cfg.hf_token == ""
    assert cfg.has_hf_token is False
    assert cfg.masked_hf_token == "<not set>"
    assert cfg.hf_model_id == DEFAULT_HF_MODEL_ID
    assert cfg.hf_provider == DEFAULT_HF_PROVIDER
    assert cfg.ollama_base_url == DEFAULT_OLLAMA_BASE_URL
    assert cfg.ollama_model == DEFAULT_OLLAMA_MODEL
    assert cfg.max_chunk_chars == DEFAULT_MAX_CHUNK_CHARS


def test_load_config_from_env_and_token_masking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HF_TOKEN", "  hf_1234567890abcdef  ")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/")
    monkeypatch.setenv("MAX_CHUNK_CHARS", "600")

    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    cfg = load_config(env_path=empty_env)

    assert cfg.hf_token == "hf_1234567890abcdef"
    assert cfg.has_hf_token is True
    assert cfg.masked_hf_token == "hf_1...cdef"
    assert "1234567890ab" not in repr(cfg)
    assert cfg.ollama_base_url == "http://127.0.0.1:11434"
    assert cfg.max_chunk_chars == 600


def test_load_config_token_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_env_token_value")
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    cfg = load_config(env_path=empty_env, hf_token_override="  hf_session_override  ")
    assert cfg.hf_token == "hf_session_override"


def test_invalid_env_values_raise(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    monkeypatch.setenv("MAX_CHUNK_CHARS", "not-an-int")
    with pytest.raises(ValueError, match="MAX_CHUNK_CHARS"):
        load_config(env_path=empty_env)

    monkeypatch.setenv("MAX_CHUNK_CHARS", "450")
    monkeypatch.setenv("OLLAMA_BASE_URL", "ftp://localhost:11434")
    with pytest.raises(ValueError, match="OLLAMA_BASE_URL"):
        load_config(env_path=empty_env)


def test_app_config_with_overrides_validates() -> None:
    cfg = AppConfig()
    updated = cfg.with_overrides(ollama_base_url="http://localhost:11434/", max_chunk_chars=300)
    assert updated.ollama_base_url == "http://localhost:11434"
    assert updated.max_chunk_chars == 300

    with pytest.raises(ValueError, match="max_chunk_chars"):
        cfg.with_overrides(max_chunk_chars=0)

    with pytest.raises(ValueError, match="tts_backend"):
        cfg.with_overrides(tts_backend="unknown")
