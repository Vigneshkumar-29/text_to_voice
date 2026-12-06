"""External service clients for Hugging Face TTS and local Ollama LLM."""

from src.services.llm_client import (
    LLMModelNotFoundError,
    LLMServiceError,
    LLMUnavailableError,
    OllamaHealthStatus,
    OllamaLLMClient,
)
from src.services.local_tts_client import LocalKokoroTTSClient, build_tts_client
from src.services.tts_client import (
    KOKORO_VOICES,
    KokoroTTSClient,
    TTSAuthenticationError,
    TTSConfigurationError,
    TTSRateLimitError,
    TTSResult,
    TTSServiceError,
    TTSTimeoutError,
    detect_audio_format,
)

__all__ = [
    "KOKORO_VOICES",
    "KokoroTTSClient",
    "LocalKokoroTTSClient",
    "build_tts_client",
    "TTSResult",
    "TTSServiceError",
    "TTSConfigurationError",
    "TTSAuthenticationError",
    "TTSRateLimitError",
    "TTSTimeoutError",
    "detect_audio_format",
    "OllamaLLMClient",
    "OllamaHealthStatus",
    "LLMServiceError",
    "LLMUnavailableError",
    "LLMModelNotFoundError",
]
