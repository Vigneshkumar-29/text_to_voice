"""Streamlit session state, bounded audio cache, and generation history helpers."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import MutableMapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from src.agent.pipeline import SynthesisOutput

CACHE_KEY = "tts_audio_cache"
HISTORY_KEY = "tts_history"
LATEST_OUTPUT_KEY = "latest_tts_output"
EDITABLE_SCRIPT_KEY = "editable_script"
PREPARED_SOURCE_KEY = "prepared_source_snapshot"
OLLAMA_HEALTH_KEY = "ollama_health_cache"


@dataclass(frozen=True)
class HistoryItem:
    """Single completed Text-to-Voice generation stored in session history."""

    item_id: str
    created_at: str
    mode_label: str
    voice: str
    speed: float
    spoken_text: str
    audio_bytes: bytes
    audio_format: str
    mime_type: str
    duration_seconds: float | None
    chunks_count: int


def make_cache_key(
    *,
    spoken_text: str,
    voice: str | None,
    speed: float | None,
    pause_ms: int,
    model_id: str,
    provider: str,
) -> str:
    """Build a deterministic SHA-256 key for caching synthesized audio."""
    normalized_speed = f"{speed:.2f}" if speed is not None else "default"
    raw = "|".join(
        [
            model_id.strip(),
            provider.strip(),
            (voice or "default").strip(),
            normalized_speed,
            str(pause_ms),
            spoken_text.strip(),
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def init_session_state(session_state: MutableMapping[str, Any]) -> None:
    """Ensure required session state keys exist with safe defaults."""
    session_state.setdefault(CACHE_KEY, {})
    session_state.setdefault(HISTORY_KEY, [])
    session_state.setdefault(LATEST_OUTPUT_KEY, None)
    session_state.setdefault(EDITABLE_SCRIPT_KEY, "")
    session_state.setdefault(PREPARED_SOURCE_KEY, "")
    session_state.setdefault(OLLAMA_HEALTH_KEY, None)


def get_cached_synthesis(
    session_state: MutableMapping[str, Any],
    cache_key: str,
) -> SynthesisOutput | None:
    """Return cached SynthesisOutput for `cache_key` if present."""
    cache = session_state.get(CACHE_KEY)
    if not isinstance(cache, dict):
        return None
    item = cache.get(cache_key)
    return item if isinstance(item, SynthesisOutput) else None


def store_cached_synthesis(
    session_state: MutableMapping[str, Any],
    cache_key: str,
    output: SynthesisOutput,
    *,
    max_entries: int = 12,
) -> None:
    """Store `output` in a bounded in-memory session cache."""
    if max_entries <= 0:
        raise ValueError(f"max_entries must be > 0, got {max_entries}.")

    cache = session_state.setdefault(CACHE_KEY, {})
    if cache_key in cache:
        del cache[cache_key]
    cache[cache_key] = output

    while len(cache) > max_entries:
        oldest_key = next(iter(cache))
        del cache[oldest_key]


def append_history(
    session_state: MutableMapping[str, Any],
    *,
    mode_label: str,
    output: SynthesisOutput,
    max_items: int = 10,
) -> HistoryItem:
    """Prepend a completed generation to session history and cap its length."""
    if max_items <= 0:
        raise ValueError(f"max_items must be > 0, got {max_items}.")

    timestamp = datetime.now().strftime("%H:%M:%S")
    item_id = uuid.uuid4().hex[:8]

    item = HistoryItem(
        item_id=item_id,
        created_at=timestamp,
        mode_label=mode_label,
        voice=output.voice or "default",
        speed=output.speed if output.speed is not None else 1.0,
        spoken_text=output.spoken_text,
        audio_bytes=output.audio_bytes,
        audio_format=output.audio_format,
        mime_type=output.mime_type,
        duration_seconds=output.duration_seconds,
        chunks_count=output.chunks_count,
    )

    history: list[HistoryItem] = list(session_state.get(HISTORY_KEY, []))
    history.insert(0, item)
    session_state[HISTORY_KEY] = history[:max_items]
    return item
