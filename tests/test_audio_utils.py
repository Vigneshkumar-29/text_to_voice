"""Unit tests for audio container inspection and merging utilities."""

from __future__ import annotations

import io
import wave

import pytest

from src.utils.audio_utils import (
    AudioMergeError,
    estimate_wav_duration_seconds,
    merge_audio_chunks,
)


def _make_wav_bytes(
    *,
    num_frames: int = 2400,
    framerate: int = 24000,
    nchannels: int = 1,
    sampwidth: int = 2,
    fill_byte: bytes = b"\x01",
) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setnchannels(nchannels)
        writer.setsampwidth(sampwidth)
        writer.setframerate(framerate)
        writer.writeframes(fill_byte * (num_frames * nchannels * sampwidth))
    return buf.getvalue()


def test_estimate_wav_duration_and_single_chunk() -> None:
    wav_bytes = _make_wav_bytes(num_frames=12000, framerate=24000)
    assert estimate_wav_duration_seconds(wav_bytes) == pytest.approx(0.5)
    assert estimate_wav_duration_seconds(b"ID3\x03\x00\x00\x00\x00\x00\x00\xff\xfb") is None

    merged = merge_audio_chunks([wav_bytes])
    assert merged.audio_bytes == wav_bytes
    assert merged.audio_format == "wav"
    assert merged.mime_type == "audio/wav"
    assert merged.duration_seconds == pytest.approx(0.5)


def test_merge_multiple_wav_chunks_with_pause() -> None:
    chunk_a = _make_wav_bytes(num_frames=2400, framerate=24000)  # 0.1s
    chunk_b = _make_wav_bytes(num_frames=4800, framerate=24000)  # 0.2s

    merged = merge_audio_chunks([chunk_a, chunk_b], pause_ms=100)  # +0.1s pause

    assert merged.audio_format == "wav"
    assert merged.mime_type == "audio/wav"
    assert merged.duration_seconds == pytest.approx(0.4)


def test_merge_wav_mismatched_params_raises() -> None:
    chunk_a = _make_wav_bytes(framerate=24000)
    chunk_b = _make_wav_bytes(framerate=16000)

    with pytest.raises(AudioMergeError, match="mismatched"):
        merge_audio_chunks([chunk_a, chunk_b])


def test_merge_mp3_chunks_strips_subsequent_id3() -> None:
    # ID3v2 header with syncsafe size = 4 bytes ("TAG1") followed by MP3 frame
    chunk_1 = b"ID3\x03\x00\x00\x00\x00\x00\x04TAG1\xff\xfb\x90\x00AAA"
    chunk_2 = b"ID3\x03\x00\x00\x00\x00\x00\x04TAG2\xff\xfb\x90\x00BBB"

    merged = merge_audio_chunks([chunk_1, chunk_2])
    assert merged.audio_format == "mp3"
    assert merged.mime_type == "audio/mpeg"
    assert merged.audio_bytes == chunk_1 + b"\xff\xfb\x90\x00BBB"


def test_merge_errors_on_empty_or_mixed_formats() -> None:
    with pytest.raises(AudioMergeError, match="No audio chunks"):
        merge_audio_chunks([])

    wav_chunk = _make_wav_bytes()
    mp3_chunk = b"\xff\xfb\x90\x00frame"
    with pytest.raises(AudioMergeError, match="mixed"):
        merge_audio_chunks([wav_chunk, mp3_chunk])

    flac_chunk = b"fLaC\x00\x00\x00\x22"
    with pytest.raises(AudioMergeError, match="not supported"):
        merge_audio_chunks([flac_chunk, flac_chunk])
