"""Text-to-Speech client for Hugging Face Inference Providers (hexgrad/Kokoro-82M)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

import httpx
import requests
from huggingface_hub import InferenceClient
from huggingface_hub.errors import HfHubHTTPError, InferenceTimeoutError

from src.config import AppConfig

TRANSIENT_STATUS_CODES: Final[frozenset[int]] = frozenset({408, 429, 500, 502, 503, 504})
AUTH_STATUS_CODES: Final[frozenset[int]] = frozenset({401, 403})

KOKORO_VOICES: Final[dict[str, str]] = {
    "af_heart": "Heart (US Female)",
    "af_bella": "Bella (US Female)",
    "af_nicole": "Nicole (US Female)",
    "af_sarah": "Sarah (US Female)",
    "af_sky": "Sky (US Female)",
    "am_adam": "Adam (US Male)",
    "am_michael": "Michael (US Male)",
    "bf_emma": "Emma (UK Female)",
    "bf_isabella": "Isabella (UK Female)",
    "bm_george": "George (UK Male)",
    "bm_lewis": "Lewis (UK Male)",
}


class TTSServiceError(Exception):
    """Base error raised when Text-to-Speech synthesis fails."""


class TTSConfigurationError(TTSServiceError):
    """Raised when TTS inputs or credentials are missing or invalid."""


class TTSAuthenticationError(TTSServiceError):
    """Raised when the Hugging Face API rejects the configured token."""


class TTSRateLimitError(TTSServiceError):
    """Raised when Hugging Face rate limits are exceeded after retries."""


class TTSTimeoutError(TTSServiceError):
    """Raised when the Hugging Face TTS request times out."""


@dataclass(frozen=True)
class TTSResult:
    """Synthesized audio payload and metadata returned by KokoroTTSClient."""

    audio_bytes: bytes
    audio_format: str
    mime_type: str
    model_id: str
    provider: str
    voice: str | None = None


def detect_audio_format(data: bytes) -> tuple[str, str]:
    """Identify audio container format and MIME type from magic bytes."""
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return ("wav", "audio/wav")
    if data.startswith(b"fLaC"):
        return ("flac", "audio/flac")
    if data.startswith(b"OggS"):
        return ("ogg", "audio/ogg")
    if data.startswith(b"ID3") or (
        len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0
    ):
        return ("mp3", "audio/mpeg")
    return ("bin", "application/octet-stream")


def _extract_status_code(exc: HfHubHTTPError) -> int | None:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return int(status) if isinstance(status, int) else None


class KokoroTTSClient:
    """Wrapper around `huggingface_hub.InferenceClient` for remote Kokoro-82M TTS."""

    def __init__(
        self,
        config: AppConfig,
        *,
        client: InferenceClient | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._config = config
        self._client = client
        self._sleep = sleep_fn

    def _get_client(self) -> InferenceClient:
        if self._client is not None:
            return self._client
        return InferenceClient(
            provider=self._config.hf_provider,
            api_key=self._config.hf_token,
            timeout=self._config.hf_timeout_seconds,
        )

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
    ) -> TTSResult:
        """Synthesize speech audio bytes for `text` via the Hugging Face API."""
        if not self._config.has_hf_token:
            raise TTSConfigurationError(
                "Hugging Face token (HF_TOKEN) is not configured. "
                "Add it to .env or enter it in the sidebar."
            )

        cleaned_text = text.strip()
        if not cleaned_text:
            raise TTSConfigurationError("Input text must not be empty.")

        if speed is not None and not (0.5 <= speed <= 2.0):
            raise TTSConfigurationError(
                f"Speech speed must be between 0.5 and 2.0, got {speed}."
            )

        extra_body: dict[str, Any] = {}
        if voice and voice.strip():
            extra_body["voice"] = voice.strip()
        if speed is not None:
            extra_body["speed"] = float(speed)

        client = self._get_client()
        max_attempts = self._config.hf_max_retries + 1

        for attempt in range(max_attempts):
            try:
                audio_bytes = client.text_to_speech(
                    cleaned_text,
                    model=self._config.hf_model_id,
                    extra_body=extra_body or None,
                )
            except InferenceTimeoutError as exc:
                if attempt < max_attempts - 1:
                    self._sleep(min(2.0**attempt, 8.0))
                    continue
                raise TTSTimeoutError(
                    "Hugging Face TTS request timed out. Please try again or shorten the text."
                ) from exc
            except HfHubHTTPError as exc:
                status = _extract_status_code(exc)
                if status in AUTH_STATUS_CODES:
                    raise TTSAuthenticationError(
                        "Hugging Face rejected HF_TOKEN (401/403). "
                        "Verify your token and Inference Providers permissions."
                    ) from exc
                if status in TRANSIENT_STATUS_CODES and attempt < max_attempts - 1:
                    self._sleep(min(2.0**attempt, 8.0))
                    continue
                if status == 429:
                    raise TTSRateLimitError(
                        "Hugging Face API rate limit reached (429). Please wait and retry."
                    ) from exc
                raise TTSServiceError(
                    f"Hugging Face TTS request failed (HTTP {status or 'unknown'}): {exc}"
                ) from exc
            except (httpx.TimeoutException, requests.Timeout) as exc:
                if attempt < max_attempts - 1:
                    self._sleep(min(2.0**attempt, 8.0))
                    continue
                raise TTSTimeoutError("Network timeout while contacting Hugging Face TTS.") from exc
            except (httpx.HTTPError, requests.RequestException, OSError) as exc:
                if attempt < max_attempts - 1:
                    self._sleep(min(2.0**attempt, 8.0))
                    continue
                raise TTSServiceError(f"Network error contacting Hugging Face TTS: {exc}") from exc

            if not isinstance(audio_bytes, (bytes, bytearray)) or len(audio_bytes) == 0:
                raise TTSServiceError("Hugging Face TTS returned empty or invalid audio bytes.")

            raw_bytes = bytes(audio_bytes)
            audio_format, mime_type = detect_audio_format(raw_bytes)
            return TTSResult(
                audio_bytes=raw_bytes,
                audio_format=audio_format,
                mime_type=mime_type,
                model_id=self._config.hf_model_id,
                provider=self._config.hf_provider,
                voice=extra_body.get("voice"),
            )

        raise TTSServiceError("Hugging Face TTS failed after exhausting retries.")
