"""Local Text-to-Speech client using kokoro-onnx and weights stored in ./models."""

from __future__ import annotations

import io
import threading
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf

from src.config import AppConfig
from src.services.tts_client import (
    KokoroTTSClient,
    TTSConfigurationError,
    TTSResult,
    TTSServiceError,
)


class _KokoroEngine(Protocol):
    def create(
        self,
        text: str,
        voice: str,
        speed: float = 1.0,
        lang: str = "en-us",
    ) -> tuple[np.ndarray, int]: ...


_ENGINE_CACHE: dict[tuple[Path, Path], _KokoroEngine] = {}
_ENGINE_LOCK = threading.Lock()


def _resolve_lang_for_voice(voice: str) -> str:
    """Infer kokoro-onnx phonemizer language code from the Kokoro voice prefix."""
    return "en-gb" if voice.strip().lower().startswith("b") else "en-us"


def _load_kokoro_engine(model_path: Path, voices_path: Path) -> _KokoroEngine:
    key = (model_path.resolve(), voices_path.resolve())
    with _ENGINE_LOCK:
        cached = _ENGINE_CACHE.get(key)
        if cached is not None:
            return cached

        from kokoro_onnx import Kokoro

        engine = Kokoro(str(key[0]), str(key[1]))
        _ENGINE_CACHE[key] = engine
        return engine


class LocalKokoroTTSClient:
    """Offline Text-to-Speech client backed by local Kokoro ONNX model files."""

    def __init__(
        self,
        config: AppConfig,
        *,
        engine: _KokoroEngine | None = None,
    ) -> None:
        self._config = config
        self._engine = engine

    def _get_engine(self) -> _KokoroEngine:
        if self._engine is not None:
            return self._engine

        model_path = self._config.resolved_local_model_path
        voices_path = self._config.resolved_local_voices_path
        if not model_path.is_file() or not voices_path.is_file():
            raise TTSConfigurationError(
                "Local Kokoro model files were not found. Expected:\n"
                f"- {model_path}\n"
                f"- {voices_path}"
            )

        try:
            return _load_kokoro_engine(model_path, voices_path)
        except Exception as exc:
            raise TTSServiceError(f"Failed to load local Kokoro model: {exc}") from exc

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
    ) -> TTSResult:
        """Synthesize speech locally as WAV bytes without calling external APIs."""
        cleaned_text = text.strip()
        if not cleaned_text:
            raise TTSConfigurationError("Input text must not be empty.")

        effective_speed = 1.0 if speed is None else float(speed)
        if not (0.5 <= effective_speed <= 2.0):
            raise TTSConfigurationError(
                f"Speech speed must be between 0.5 and 2.0, got {effective_speed}."
            )

        selected_voice = voice.strip() if voice and voice.strip() else "af_heart"
        lang = _resolve_lang_for_voice(selected_voice)

        engine = self._get_engine()
        try:
            samples, sample_rate = engine.create(
                cleaned_text,
                voice=selected_voice,
                speed=effective_speed,
                lang=lang,
            )
        except Exception as exc:
            raise TTSServiceError(f"Local Kokoro synthesis failed: {exc}") from exc

        wav_buffer = io.BytesIO()
        sf.write(wav_buffer, samples, sample_rate, format="WAV", subtype="PCM_16")
        audio_bytes = wav_buffer.getvalue()
        if not audio_bytes:
            raise TTSServiceError("Local Kokoro synthesis produced empty audio.")

        return TTSResult(
            audio_bytes=audio_bytes,
            audio_format="wav",
            mime_type="audio/wav",
            model_id=self._config.resolved_local_model_path.name,
            provider="local-onnx",
            voice=selected_voice,
        )


def build_tts_client(config: AppConfig) -> LocalKokoroTTSClient | KokoroTTSClient:
    """Instantiate the configured TTS backend (local ONNX or remote Hugging Face API)."""
    if config.tts_backend == "local":
        return LocalKokoroTTSClient(config)
    return KokoroTTSClient(config)
