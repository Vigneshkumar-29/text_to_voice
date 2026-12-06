"""External service clients for Hugging Face TTS and local Ollama LLM."""

from src.services.llm_client import (
    LLMModelNotFoundError,
    LLMServiceError,
    LLMUnavailableError,
    OllamaHealthStatus,
    OllamaLLMClient,
)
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
