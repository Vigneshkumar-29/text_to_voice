"""Audio inspection and multi-chunk concatenation utilities."""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass

from src.services.tts_client import detect_audio_format


class AudioMergeError(Exception):
    """Raised when synthesized audio chunks cannot be merged cleanly."""


@dataclass(frozen=True)
class MergedAudio:
    """Combined audio output with container metadata and optional duration."""

    audio_bytes: bytes
    audio_format: str
    mime_type: str
    duration_seconds: float | None


def estimate_wav_duration_seconds(audio_bytes: bytes) -> float | None:
    """Return exact duration in seconds for valid WAV bytes, or None otherwise."""
    fmt, _ = detect_audio_format(audio_bytes)
    if fmt != "wav":
        return None
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as reader:
            framerate = reader.getframerate()
            if framerate <= 0:
                return None
            return reader.getnframes() / float(framerate)
    except (wave.Error, EOFError):
        return None


def _strip_id3v2_header(mp3_bytes: bytes) -> bytes:
    """Strip an ID3v2 header from an MP3 chunk so concatenated streams play cleanly."""
    if len(mp3_bytes) < 10 or not mp3_bytes.startswith(b"ID3"):
        return mp3_bytes
    # ID3v2 tag size uses 4 syncsafe 7-bit bytes at offsets 6..9.
    size = (
        ((mp3_bytes[6] & 0x7F) << 21)
        | ((mp3_bytes[7] & 0x7F) << 14)
        | ((mp3_bytes[8] & 0x7F) << 7)
        | (mp3_bytes[9] & 0x7F)
    )
    offset = 10 + size
    return mp3_bytes[offset:] if offset < len(mp3_bytes) else mp3_bytes


def _merge_wav_chunks(chunks: list[bytes], pause_ms: int) -> MergedAudio:
    if pause_ms < 0:
        raise ValueError(f"pause_ms must be >= 0, got {pause_ms}.")

    reference_params: tuple[int, int, int] | None = None
    pcm_frames: list[bytes] = []

    for index, chunk in enumerate(chunks):
        try:
            with wave.open(io.BytesIO(chunk), "rb") as reader:
                params = (
                    reader.getnchannels(),
                    reader.getsampwidth(),
                    reader.getframerate(),
                )
                frames = reader.readframes(reader.getnframes())
        except (wave.Error, EOFError) as exc:
            raise AudioMergeError(f"Invalid WAV data in chunk {index + 1}: {exc}") from exc

        if reference_params is None:
            reference_params = params
        elif params != reference_params:
            raise AudioMergeError(
                "Cannot merge WAV chunks with mismatched audio parameters: "
                f"{reference_params} vs {params}."
            )

        if index > 0 and pause_ms > 0:
            nchannels, sampwidth, framerate = reference_params
            silence_frames = int(framerate * (pause_ms / 1000.0))
            if silence_frames > 0:
                pcm_frames.append(b"\x00" * (silence_frames * nchannels * sampwidth))

        pcm_frames.append(frames)

    assert reference_params is not None
    nchannels, sampwidth, framerate = reference_params

    out_buffer = io.BytesIO()
    with wave.open(out_buffer, "wb") as writer:
        writer.setnchannels(nchannels)
        writer.setsampwidth(sampwidth)
        writer.setframerate(framerate)
        writer.writeframes(b"".join(pcm_frames))

    merged_bytes = out_buffer.getvalue()
    return MergedAudio(
        audio_bytes=merged_bytes,
        audio_format="wav",
        mime_type="audio/wav",
        duration_seconds=estimate_wav_duration_seconds(merged_bytes),
    )


def _merge_mp3_chunks(chunks: list[bytes]) -> MergedAudio:
    parts = [chunks[0]]
    parts.extend(_strip_id3v2_header(chunk) for chunk in chunks[1:])
    return MergedAudio(
        audio_bytes=b"".join(parts),
        audio_format="mp3",
        mime_type="audio/mpeg",
        duration_seconds=None,
    )


def merge_audio_chunks(chunks: list[bytes], *, pause_ms: int = 0) -> MergedAudio:
    """Merge one or more synthesized audio byte chunks into a single audio payload."""
    non_empty = [chunk for chunk in chunks if chunk]
    if not non_empty:
        raise AudioMergeError("No audio chunks provided to merge.")

    if len(non_empty) == 1:
        single = non_empty[0]
        fmt, mime = detect_audio_format(single)
        return MergedAudio(
            audio_bytes=single,
            audio_format=fmt,
            mime_type=mime,
            duration_seconds=estimate_wav_duration_seconds(single),
        )

    detected_formats = {detect_audio_format(chunk)[0] for chunk in non_empty}
    if len(detected_formats) > 1:
        raise AudioMergeError(
            f"Cannot merge chunks with mixed audio formats: {sorted(detected_formats)}."
        )

    fmt = next(iter(detected_formats))
    if fmt == "wav":
        return _merge_wav_chunks(non_empty, pause_ms=pause_ms)
    if fmt == "mp3":
        return _merge_mp3_chunks(non_empty)

    raise AudioMergeError(
        f"Multi-chunk concatenation is not supported for '{fmt}' audio. "
        "Shorten text or increase MAX_CHUNK_CHARS to fit in a single request."
    )
