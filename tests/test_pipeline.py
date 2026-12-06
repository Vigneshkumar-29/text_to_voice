"""Unit tests for the end-to-end TextToVoiceAgent pipeline."""

from __future__ import annotations

import io
import wave
from unittest.mock import MagicMock

import pytest

from src.agent.pipeline import TextToVoiceAgent
from src.agent.prompts import AgentMode, ScriptStyle
from src.config import AppConfig
from src.services.tts_client import TTSResult


def _make_wav(num_frames: int = 2400, framerate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(framerate)
        writer.writeframes(b"\x00\x01" * num_frames)
    return buf.getvalue()


def test_pipeline_direct_mode_skips_llm_and_chunks_tts() -> None:
    cfg = AppConfig(hf_token="hf_test", max_chunk_chars=30)
    wav = _make_wav(num_frames=2400, framerate=24000)

    mock_tts = MagicMock()
    mock_tts.synthesize.return_value = TTSResult(
        audio_bytes=wav,
        audio_format="wav",
        mime_type="audio/wav",
        model_id=cfg.hf_model_id,
        provider=cfg.hf_provider,
        voice="af_heart",
    )
    mock_llm = MagicMock()

    agent = TextToVoiceAgent(cfg, tts_client=mock_tts, llm_client=mock_llm)
    progress_events: list[tuple[int, int]] = []

    result = agent.run(
        "Hello first sentence. Hello second sentence.",
        mode=AgentMode.DIRECT,
        voice="af_heart",
        speed=1.0,
        pause_ms=50,
        on_progress=lambda cur, tot: progress_events.append((cur, tot)),
    )

    mock_llm.chat.assert_not_called()
    assert result.prepared.used_llm is False
    assert result.synthesis.chunks_count == 2
    assert progress_events == [(1, 2), (2, 2)]
    assert result.synthesis.audio_format == "wav"
    assert result.synthesis.duration_seconds == pytest.approx(0.25)


def test_pipeline_ai_modes_use_local_llm_then_tts() -> None:
    cfg = AppConfig(hf_token="hf_test", max_chunk_chars=450)
    wav = _make_wav(num_frames=4800, framerate=24000)

    mock_tts = MagicMock()
    mock_tts.synthesize.return_value = TTSResult(
        audio_bytes=wav,
        audio_format="wav",
        mime_type="audio/wav",
        model_id=cfg.hf_model_id,
        provider=cfg.hf_provider,
        voice="am_adam",
    )
    mock_llm = MagicMock()
    mock_llm.chat.return_value = "Doctor Smith noted forty-two percent growth."

    agent = TextToVoiceAgent(cfg, tts_client=mock_tts, llm_client=mock_llm)

    polished = agent.prepare_script(
        "Dr. Smith noted 42% growth.",
        mode=AgentMode.SPEECH_POLISH,
    )
    assert polished.used_llm is True
    assert polished.spoken_text == "Doctor Smith noted forty-two percent growth."
    mock_llm.chat.assert_called_once()

    mock_llm.chat.reset_mock()
    mock_llm.chat.return_value = "Welcome back to the podcast. Today we explore Kokoro."
    run_res = agent.run(
        "Explain Kokoro TTS briefly",
        mode=AgentMode.SCRIPT_WRITER,
        style=ScriptStyle.PODCAST,
        voice="am_adam",
    )
    assert run_res.prepared.used_llm is True
    assert run_res.prepared.style == ScriptStyle.PODCAST
    mock_tts.synthesize.assert_called_once_with(
        "Welcome back to the podcast. Today we explore Kokoro.",
        voice="am_adam",
        speed=None,
    )


def test_pipeline_rejects_empty_input() -> None:
    agent = TextToVoiceAgent(AppConfig(hf_token="hf_test"), tts_client=MagicMock(), llm_client=MagicMock())
    with pytest.raises(ValueError, match="empty"):
        agent.prepare_script("   ")
    with pytest.raises(ValueError, match="empty"):
        agent.synthesize_speech("   ")
