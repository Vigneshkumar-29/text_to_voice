"""End-to-end Text-to-Voice agent pipeline combining local Llama 3.1 and Kokoro-82M."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from src.agent.prompts import (
    AgentMode,
    ScriptStyle,
    build_script_writer_prompt,
    build_speech_polish_prompt,
)
from src.config import AppConfig
from src.services.llm_client import OllamaLLMClient
from src.services.local_tts_client import LocalKokoroTTSClient, build_tts_client
from src.services.tts_client import KokoroTTSClient
from src.utils.audio_utils import merge_audio_chunks
from src.utils.text_chunker import chunk_text


@dataclass(frozen=True)
class PreparedScript:
    """Result of the optional Llama 3.1 script preparation stage."""

    source_text: str
    spoken_text: str
    mode: AgentMode
    style: ScriptStyle
    used_llm: bool


@dataclass(frozen=True)
class SynthesisOutput:
    """Result of chunked TTS synthesis and audio merging."""

    spoken_text: str
    audio_bytes: bytes
    audio_format: str
    mime_type: str
    duration_seconds: float | None
    chunks_count: int
    voice: str | None
    speed: float | None


@dataclass(frozen=True)
class AgentRunResult:
    """Full pipeline result combining script preparation and audio synthesis."""

    prepared: PreparedScript
    synthesis: SynthesisOutput


ProgressCallback = Callable[[int, int], None]


class TextToVoiceAgent:
    """Coordinates optional local Llama 3.1 prep and remote Kokoro-82M synthesis."""

    def __init__(
        self,
        config: AppConfig,
        *,
        tts_client: KokoroTTSClient | LocalKokoroTTSClient | None = None,
        llm_client: OllamaLLMClient | None = None,
    ) -> None:
        self._config = config
        self._tts = tts_client or build_tts_client(config)
        self._llm = llm_client or OllamaLLMClient(config)

    def prepare_script(
        self,
        user_input: str,
        *,
        mode: AgentMode = AgentMode.DIRECT,
        style: ScriptStyle = ScriptStyle.NARRATOR,
    ) -> PreparedScript:
        """Prepare user input for TTS, optionally rewriting it via local Llama 3.1."""
        cleaned = user_input.strip()
        if not cleaned:
            raise ValueError("Input text must not be empty.")

        if mode == AgentMode.DIRECT:
            return PreparedScript(
                source_text=cleaned,
                spoken_text=cleaned,
                mode=mode,
                style=style,
                used_llm=False,
            )

        if mode == AgentMode.SPEECH_POLISH:
            system_prompt = build_speech_polish_prompt()
            temperature = 0.2
        elif mode == AgentMode.SCRIPT_WRITER:
            system_prompt = build_script_writer_prompt(style)
            temperature = 0.6
        else:
            raise ValueError(f"Unsupported agent mode: {mode!r}")

        spoken_text = self._llm.chat(
            system_prompt=system_prompt,
            user_message=cleaned,
            temperature=temperature,
        )

        return PreparedScript(
            source_text=cleaned,
            spoken_text=spoken_text,
            mode=mode,
            style=style,
            used_llm=True,
        )

    def synthesize_speech(
        self,
        spoken_text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
        pause_ms: int = 80,
        on_progress: ProgressCallback | None = None,
    ) -> SynthesisOutput:
        """Chunk `spoken_text`, synthesize via Kokoro-82M, and merge audio chunks."""
        chunks = chunk_text(spoken_text, max_chars=self._config.max_chunk_chars)
        if not chunks:
            raise ValueError("Spoken text must not be empty.")

        total = len(chunks)
        audio_parts: list[bytes] = []

        for index, chunk in enumerate(chunks, start=1):
            if on_progress is not None:
                on_progress(index, total)
            result = self._tts.synthesize(chunk, voice=voice, speed=speed)
            audio_parts.append(result.audio_bytes)

        merged = merge_audio_chunks(audio_parts, pause_ms=pause_ms)

        return SynthesisOutput(
            spoken_text=spoken_text.strip(),
            audio_bytes=merged.audio_bytes,
            audio_format=merged.audio_format,
            mime_type=merged.mime_type,
            duration_seconds=merged.duration_seconds,
            chunks_count=total,
            voice=voice,
            speed=speed,
        )

    def run(
        self,
        user_input: str,
        *,
        mode: AgentMode = AgentMode.DIRECT,
        style: ScriptStyle = ScriptStyle.NARRATOR,
        voice: str | None = None,
        speed: float | None = None,
        pause_ms: int = 80,
        on_progress: ProgressCallback | None = None,
    ) -> AgentRunResult:
        """Execute full text preparation + speech synthesis in a single call."""
        prepared = self.prepare_script(user_input, mode=mode, style=style)
        synthesis = self.synthesize_speech(
            prepared.spoken_text,
            voice=voice,
            speed=speed,
            pause_ms=pause_ms,
            on_progress=on_progress,
        )
        return AgentRunResult(prepared=prepared, synthesis=synthesis)
