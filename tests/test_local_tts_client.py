"""Unit tests for LocalKokoroTTSClient and TTS backend factory."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.config import AppConfig
from src.services.local_tts_client import (
    LocalKokoroTTSClient,
    _resolve_lang_for_voice,
    build_tts_client,
)
from src.services.tts_client import KokoroTTSClient, TTSConfigurationError, detect_audio_format


class FakeKokoroEngine:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def create(
        self,
        text: str,
        voice: str,
        speed: float = 1.0,
        lang: str = "en-us",
    ) -> tuple[np.ndarray, int]:
        self.calls.append({"text": text, "voice": voice, "speed": speed, "lang": lang})
        samples = np.zeros(2400, dtype=np.float32)
        return samples, 24000


def test_resolve_lang_for_voice() -> None:
    assert _resolve_lang_for_voice("af_heart") == "en-us"
    assert _resolve_lang_for_voice("am_adam") == "en-us"
    assert _resolve_lang_for_voice("bf_emma") == "en-gb"
    assert _resolve_lang_for_voice("bm_george") == "en-gb"


def test_local_synthesize_returns_valid_wav_and_passes_voice_lang() -> None:
    engine = FakeKokoroEngine()
    cfg = AppConfig(tts_backend="local")
    client = LocalKokoroTTSClient(cfg, engine=engine)

    result = client.synthesize("Hello from local Kokoro.", voice="bf_emma", speed=1.15)

    assert result.audio_format == "wav"
    assert result.mime_type == "audio/wav"
    assert result.provider == "local-onnx"
    assert result.voice == "bf_emma"
    assert detect_audio_format(result.audio_bytes) == ("wav", "audio/wav")
    assert engine.calls == [
        {
            "text": "Hello from local Kokoro.",
            "voice": "bf_emma",
            "speed": 1.15,
            "lang": "en-gb",
        }
    ]


def test_local_synthesize_validates_inputs_and_missing_files(tmp_path: Path) -> None:
    cfg = AppConfig(
        tts_backend="local",
        local_model_path=str(tmp_path / "missing.onnx"),
        local_voices_path=str(tmp_path / "missing.bin"),
    )
    client = LocalKokoroTTSClient(cfg)

    with pytest.raises(TTSConfigurationError, match="not found"):
        client.synthesize("Hello")

    fake_client = LocalKokoroTTSClient(cfg, engine=FakeKokoroEngine())
    with pytest.raises(TTSConfigurationError, match="empty"):
        fake_client.synthesize("   ")
    with pytest.raises(TTSConfigurationError, match="speed"):
        fake_client.synthesize("Hello", speed=2.5)


def test_build_tts_client_selects_configured_backend() -> None:
    assert isinstance(build_tts_client(AppConfig(tts_backend="local")), LocalKokoroTTSClient)
    assert isinstance(build_tts_client(AppConfig(tts_backend="huggingface")), KokoroTTSClient)
