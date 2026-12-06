"""Unit tests for KokoroTTSClient using mocked Hugging Face InferenceClient."""

from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import pytest
from huggingface_hub.errors import HfHubHTTPError, InferenceTimeoutError

from src.config import AppConfig
from src.services.tts_client import (
    KokoroTTSClient,
    TTSAuthenticationError,
    TTSConfigurationError,
    TTSRateLimitError,
    TTSTimeoutError,
    detect_audio_format,
)

FAKE_WAV_BYTES = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00"


def _http_error(status_code: int, message: str = "HTTP error") -> HfHubHTTPError:
    request = httpx.Request("POST", "https://router.huggingface.co/fal-ai")
    response = httpx.Response(status_code, text=message, request=request)
    return HfHubHTTPError(message, response=response)


def test_detect_audio_format() -> None:
    assert detect_audio_format(FAKE_WAV_BYTES) == ("wav", "audio/wav")
    assert detect_audio_format(b"fLaC\x00\x00\x00\x22") == ("flac", "audio/flac")
    assert detect_audio_format(b"ID3\x03\x00") == ("mp3", "audio/mpeg")
    assert detect_audio_format(b"\xff\xfb\x90\x00") == ("mp3", "audio/mpeg")
    assert detect_audio_format(b"OggS\x00\x02") == ("ogg", "audio/ogg")
    assert detect_audio_format(b"unknown-bytes") == ("bin", "application/octet-stream")


def test_synthesize_success_passes_voice_and_speed() -> None:
    mock_hf = MagicMock()
    mock_hf.text_to_speech.return_value = FAKE_WAV_BYTES

    cfg = AppConfig(hf_token="hf_test_token")
    client = KokoroTTSClient(cfg, client=mock_hf, sleep_fn=lambda _: None)

    result = client.synthesize("Hello world", voice="af_heart", speed=1.1)

    assert result.audio_bytes == FAKE_WAV_BYTES
    assert result.audio_format == "wav"
    assert result.mime_type == "audio/wav"
    assert result.model_id == "hexgrad/Kokoro-82M"
    assert result.voice == "af_heart"
    mock_hf.text_to_speech.assert_called_once_with(
        "Hello world",
        model="hexgrad/Kokoro-82M",
        extra_body={"voice": "af_heart", "speed": 1.1},
    )


def test_synthesize_requires_token_and_valid_inputs() -> None:
    client = KokoroTTSClient(AppConfig(hf_token=""), client=MagicMock())
    with pytest.raises(TTSConfigurationError, match="HF_TOKEN"):
        client.synthesize("Hello")

    client_with_token = KokoroTTSClient(AppConfig(hf_token="hf_ok"), client=MagicMock())
    with pytest.raises(TTSConfigurationError, match="empty"):
        client_with_token.synthesize("   ")

    with pytest.raises(TTSConfigurationError, match="speed"):
        client_with_token.synthesize("Hello", speed=3.5)


def test_synthesize_auth_error_does_not_retry() -> None:
    mock_hf = MagicMock()
    mock_hf.text_to_speech.side_effect = _http_error(401, "Unauthorized")
    sleeps: list[float] = []

    cfg = AppConfig(hf_token="hf_bad_token", hf_max_retries=2)
    client = KokoroTTSClient(cfg, client=mock_hf, sleep_fn=sleeps.append)

    with pytest.raises(TTSAuthenticationError, match="401/403"):
        client.synthesize("Hello world")

    assert mock_hf.text_to_speech.call_count == 1
    assert sleeps == []


def test_synthesize_retries_transient_429_then_succeeds() -> None:
    mock_hf = MagicMock()
    mock_hf.text_to_speech.side_effect = [
        _http_error(429, "Rate limit"),
        FAKE_WAV_BYTES,
    ]
    sleeps: list[float] = []

    cfg = AppConfig(hf_token="hf_ok", hf_max_retries=2)
    client = KokoroTTSClient(cfg, client=mock_hf, sleep_fn=sleeps.append)

    result = client.synthesize("Retry test")

    assert result.audio_bytes == FAKE_WAV_BYTES
    assert mock_hf.text_to_speech.call_count == 2
    assert sleeps == [1.0]


def test_synthesize_raises_rate_limit_and_timeout_after_retries() -> None:
    mock_hf = MagicMock()
    mock_hf.text_to_speech.side_effect = _http_error(429, "Still rate limited")
    cfg = AppConfig(hf_token="hf_ok", hf_max_retries=1)
    client = KokoroTTSClient(cfg, client=mock_hf, sleep_fn=lambda _: None)

    with pytest.raises(TTSRateLimitError, match="429"):
        client.synthesize("Hello")
    assert mock_hf.text_to_speech.call_count == 2

    mock_timeout = MagicMock()
    mock_timeout.text_to_speech.side_effect = InferenceTimeoutError("Timed out")
    timeout_client = KokoroTTSClient(cfg, client=mock_timeout, sleep_fn=lambda _: None)

    with pytest.raises(TTSTimeoutError, match="timed out"):
        timeout_client.synthesize("Hello")
    assert mock_timeout.text_to_speech.call_count == 2
