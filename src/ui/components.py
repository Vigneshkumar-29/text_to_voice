"""Streamlit UI components for configuring and running the Text-to-Voice agent."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from src.agent.pipeline import SynthesisOutput, TextToVoiceAgent
from src.agent.prompts import MODE_LABELS, STYLE_LABELS, AgentMode, ScriptStyle
from src.config import AppConfig
from src.services.llm_client import (
    LLMModelNotFoundError,
    LLMServiceError,
    LLMUnavailableError,
    OllamaHealthStatus,
    OllamaLLMClient,
)
from src.services.tts_client import (
    KOKORO_VOICES,
    TTSAuthenticationError,
    TTSConfigurationError,
    TTSRateLimitError,
    TTSServiceError,
    TTSTimeoutError,
)
from src.ui.state import (
    EDITABLE_SCRIPT_KEY,
    HISTORY_KEY,
    LATEST_OUTPUT_KEY,
    OLLAMA_HEALTH_KEY,
    PREPARED_SOURCE_KEY,
    HistoryItem,
    append_history,
    get_cached_synthesis,
    make_cache_key,
    store_cached_synthesis,
)
from src.utils.audio_utils import AudioMergeError
from src.utils.text_chunker import chunk_text


@dataclass(frozen=True)
class SidebarSettings:
    """User-selected controls from the Streamlit sidebar."""

    tts_backend: str
    hf_token_override: str | None
    voice: str
    speed: float
    pause_ms: int
    mode: AgentMode
    style: ScriptStyle
    ollama_model: str


def _get_ollama_health(config: AppConfig, *, force_refresh: bool = False) -> OllamaHealthStatus:
    cached = st.session_state.get(OLLAMA_HEALTH_KEY)
    if (
        not force_refresh
        and isinstance(cached, tuple)
        and len(cached) == 2
        and cached[0] == (config.ollama_base_url, config.ollama_model)
    ):
        return cached[1]

    status = OllamaLLMClient(config).check_health()
    st.session_state[OLLAMA_HEALTH_KEY] = (
        (config.ollama_base_url, config.ollama_model),
        status,
    )
    return status


def render_sidebar(base_config: AppConfig) -> SidebarSettings:
    """Render sidebar settings for TTS engine, Kokoro voice, and Ollama."""
    with st.sidebar:
        st.header("Configuration")

        st.subheader("TTS Engine")
        backend_options = ["local", "huggingface"]
        default_backend_idx = 0 if base_config.tts_backend == "local" else 1
        selected_backend = st.radio(
            "Backend",
            options=backend_options,
            format_func=lambda b: (
                "Local Kokoro (Free & Offline)"
                if b == "local"
                else "Hugging Face API (Remote)"
            ),
            index=default_backend_idx,
        )

        hf_token_override: str | None = None
        if selected_backend == "local":
            if base_config.has_local_model_files:
                st.success(
                    f"Local model ready ({base_config.resolved_local_model_path.parent})"
                )
            else:
                st.error(
                    f"Model files missing in {base_config.resolved_local_model_path.parent}"
                )
        else:
            if base_config.has_hf_token:
                st.success(f"Env token loaded ({base_config.masked_hf_token})")
            else:
                st.warning("HF_TOKEN not found in .env / environment.")

            session_token = st.text_input(
                "Session HF Token (optional override)",
                type="password",
                placeholder="hf_...",
                help="Stored only in this browser session. Leaves .env untouched.",
            ).strip()
            hf_token_override = session_token if session_token else None

        st.divider()
        st.subheader("Kokoro-82M Voice")
        voice_ids = list(KOKORO_VOICES.keys())
        selected_voice = st.selectbox(
            "Voice",
            options=voice_ids,
            format_func=lambda vid: f"{KOKORO_VOICES[vid]} ({vid})",
            index=0,
        )
        speed = st.slider(
            "Speech Speed",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.05,
        )
        pause_ms = st.slider(
            "Pause Between Chunks (ms)",
            min_value=0,
            max_value=400,
            value=80,
            step=20,
            help="Inserted between synthesized WAV segments on long text.",
        )

        st.divider()
        st.subheader("Local AI Agent (Ollama)")
        modes = list(AgentMode)
        selected_mode = st.radio(
            "Agent Mode",
            options=modes,
            format_func=lambda m: MODE_LABELS[m],
            index=0,
        )

        selected_style = ScriptStyle.NARRATOR
        if selected_mode == AgentMode.SCRIPT_WRITER:
            styles = list(ScriptStyle)
            selected_style = st.selectbox(
                "Script Style",
                options=styles,
                format_func=lambda s: STYLE_LABELS[s],
                index=0,
            )

        ollama_model = (
            st.text_input(
                "Ollama Model",
                value=base_config.ollama_model,
                help=f"Server: {base_config.ollama_base_url}",
            ).strip()
            or base_config.ollama_model
        )

        probe_config = base_config.with_overrides(ollama_model=ollama_model)
        refresh = st.button("Check Ollama Status", use_container_width=True)
        health = _get_ollama_health(probe_config, force_refresh=refresh)

        if health.available and health.model_ready:
            st.success(health.message)
        elif health.available:
            st.warning(health.message)
        else:
            st.info(
                "Ollama offline — Direct TTS works normally; start Ollama to use AI modes."
            )

    return SidebarSettings(
        tts_backend=selected_backend,
        hf_token_override=hf_token_override,
        voice=selected_voice,
        speed=speed,
        pause_ms=pause_ms,
        mode=selected_mode,
        style=selected_style,
        ollama_model=ollama_model,
    )


def _handle_prepare_script(
    agent: TextToVoiceAgent,
    raw_text: str,
    settings: SidebarSettings,
) -> bool:
    """Run local Llama 3.1 preparation and update editable script state."""
    try:
        with st.spinner(f"Preparing spoken script with {settings.ollama_model}..."):
            prepared = agent.prepare_script(
                raw_text,
                mode=settings.mode,
                style=settings.style,
            )
    except (LLMUnavailableError, LLMModelNotFoundError, LLMServiceError, ValueError) as exc:
        st.error(str(exc))
        return False

    st.session_state[EDITABLE_SCRIPT_KEY] = prepared.spoken_text
    st.session_state[PREPARED_SOURCE_KEY] = raw_text.strip()
    return True


def _synthesize_with_cache(
    agent: TextToVoiceAgent,
    config: AppConfig,
    spoken_text: str,
    settings: SidebarSettings,
) -> tuple[SynthesisOutput | None, bool]:
    """Return `(output, from_cache)` by checking session cache before synthesizing."""
    active_model = (
        config.resolved_local_model_path.name
        if config.tts_backend == "local"
        else config.hf_model_id
    )
    active_provider = "local-onnx" if config.tts_backend == "local" else config.hf_provider
    cache_key = make_cache_key(
        spoken_text=spoken_text,
        voice=settings.voice,
        speed=settings.speed,
        pause_ms=settings.pause_ms,
        model_id=active_model,
        provider=active_provider,
    )
    cached = get_cached_synthesis(st.session_state, cache_key)
    if cached is not None:
        return cached, True

    initial_status = (
        "Running local Kokoro ONNX model..."
        if config.tts_backend == "local"
        else "Contacting Hugging Face Kokoro-82M API..."
    )
    progress_bar = st.progress(0.0, text=initial_status)

    def _on_progress(current: int, total: int) -> None:
        progress_bar.progress(
            current / total,
            text=f"Synthesizing audio chunk {current} of {total}...",
        )

    try:
        output = agent.synthesize_speech(
            spoken_text,
            voice=settings.voice,
            speed=settings.speed,
            pause_ms=settings.pause_ms,
            on_progress=_on_progress,
        )
    except (
        TTSConfigurationError,
        TTSAuthenticationError,
        TTSRateLimitError,
        TTSTimeoutError,
        TTSServiceError,
        AudioMergeError,
        ValueError,
    ) as exc:
        progress_bar.empty()
        st.error(str(exc))
        return None, False

    progress_bar.empty()
    store_cached_synthesis(st.session_state, cache_key, output)
    return output, False


def _render_output_panel(output: SynthesisOutput, *, from_cache: bool) -> None:
    st.subheader("Generated Audio")
    if from_cache:
        st.caption("Served from session cache (no duplicate Hugging Face API call).")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Duration",
        f"{output.duration_seconds:.2f}s" if output.duration_seconds is not None else "N/A",
    )
    col2.metric("Chunks", str(output.chunks_count))
    col3.metric("Format", output.audio_format.upper())
    col4.metric("Voice", output.voice or "Default")

    st.audio(output.audio_bytes, format=output.mime_type)

    ext = output.audio_format if output.audio_format != "bin" else "wav"
    st.download_button(
        label=f"Download Audio (.{ext})",
        data=output.audio_bytes,
        file_name=f"kokoro_speech.{ext}",
        mime=output.mime_type,
        use_container_width=True,
    )


def _render_history_section() -> None:
    history: list[HistoryItem] = st.session_state.get(HISTORY_KEY, [])
    if not history:
        return

    st.divider()
    header_col, clear_col = st.columns([4, 1])
    header_col.subheader(f"Recent Generations ({len(history)})")
    if clear_col.button("Clear History", use_container_width=True):
        st.session_state[HISTORY_KEY] = []
        st.rerun()

    for item in history:
        preview = item.spoken_text[:70] + ("..." if len(item.spoken_text) > 70 else "")
        title = f"[{item.created_at}] {item.voice} ({item.speed:.2f}x) — {preview}"
        with st.expander(title, expanded=False):
            st.caption(
                f"Mode: {item.mode_label} | Chunks: {item.chunks_count} | "
                f"Format: {item.audio_format.upper()}"
            )
            st.write(item.spoken_text)
            st.audio(item.audio_bytes, format=item.mime_type)
            ext = item.audio_format if item.audio_format != "bin" else "wav"
            st.download_button(
                label=f"Download (.{ext})",
                data=item.audio_bytes,
                file_name=f"kokoro_{item.item_id}.{ext}",
                mime=item.mime_type,
                key=f"dl_{item.item_id}",
            )


def _synthesize_and_record(
    agent: TextToVoiceAgent,
    config: AppConfig,
    target_text: str,
    settings: SidebarSettings,
) -> None:
    """Synthesize `target_text` (or serve from cache) and append to session history."""
    output, from_cache = _synthesize_with_cache(agent, config, target_text, settings)
    if output is not None:
        st.session_state[LATEST_OUTPUT_KEY] = (output, from_cache)
        append_history(
            st.session_state,
            mode_label=MODE_LABELS[settings.mode],
            output=output,
        )


def render_main_workspace(config: AppConfig, settings: SidebarSettings) -> None:
    """Render the main Text-to-Voice editor, AI script preview, player, and history."""
    agent = TextToVoiceAgent(config)
    is_ai_mode = settings.mode != AgentMode.DIRECT

    input_label = (
        "Enter topic, prompt, or rough notes for Llama 3.1"
        if settings.mode == AgentMode.SCRIPT_WRITER
        else "Enter text to convert to speech"
    )
    placeholder = (
        "Example: Explain how solar panels work in a warm 60-second podcast intro."
        if settings.mode == AgentMode.SCRIPT_WRITER
        else "The answer to the universe is 42."
    )

    prepare_clicked = False
    quick_synth_clicked = False
    direct_synth_clicked = False

    # Use st.form so Streamlit does not require or display "Press Ctrl+Enter to apply".
    with st.form("tts_input_form", clear_on_submit=False):
        raw_text = st.text_area(
            input_label,
            height=160,
            placeholder=placeholder,
            key="raw_input_text",
        )
        if is_ai_mode:
            btn_col1, btn_col2 = st.columns(2)
            prepare_clicked = btn_col1.form_submit_button(
                "1. Prepare Script with Llama 3.1",
                use_container_width=True,
            )
            quick_synth_clicked = btn_col2.form_submit_button(
                "Prepare & Generate Voice",
                type="primary",
                use_container_width=True,
            )
        else:
            direct_synth_clicked = st.form_submit_button(
                "Generate Voice (Kokoro-82M)",
                type="primary",
                use_container_width=True,
            )

    if raw_text.strip():
        preview_chunks = chunk_text(raw_text, max_chars=config.max_chunk_chars)
        st.caption(
            f"{len(raw_text.strip())} characters | "
            f"Estimated TTS chunks (direct): {len(preview_chunks)}"
        )

    if prepare_clicked:
        if not raw_text.strip():
            st.warning("Please enter some text or a prompt first.")
        else:
            _handle_prepare_script(agent, raw_text, settings)

    if quick_synth_clicked:
        if not raw_text.strip():
            st.warning("Please enter some text or a prompt first.")
        elif _handle_prepare_script(agent, raw_text, settings):
            prepared_text = st.session_state.get(EDITABLE_SCRIPT_KEY, "").strip()
            if prepared_text:
                _synthesize_and_record(agent, config, prepared_text, settings)

    if direct_synth_clicked:
        if not raw_text.strip():
            st.warning("Please enter some text first.")
        else:
            _synthesize_and_record(agent, config, raw_text.strip(), settings)

    if is_ai_mode:
        with st.form("tts_script_form", clear_on_submit=False):
            editable_script = st.text_area(
                "Spoken Script Preview (editable before TTS)",
                height=160,
                key=EDITABLE_SCRIPT_KEY,
                placeholder="Click '1. Prepare Script with Llama 3.1' to generate or polish text here...",
            )
            synth_preview_clicked = st.form_submit_button(
                "2. Generate Voice from Script (Kokoro-82M)",
                type="primary",
                use_container_width=True,
            )

        if editable_script.strip():
            script_chunks = chunk_text(editable_script, max_chars=config.max_chunk_chars)
            st.caption(
                f"Prepared script: {len(editable_script.strip())} characters | "
                f"{len(script_chunks)} TTS chunk(s)"
            )
            prepared_source = st.session_state.get(PREPARED_SOURCE_KEY, "")
            if prepared_source and raw_text.strip() and prepared_source != raw_text.strip():
                st.caption(
                    "Source text changed since last preparation — click "
                    "'1. Prepare Script with Llama 3.1' to regenerate."
                )

        if synth_preview_clicked:
            if not editable_script.strip():
                st.warning("Prepared script is empty. Prepare a script or enter text above.")
            else:
                _synthesize_and_record(agent, config, editable_script.strip(), settings)

    latest = st.session_state.get(LATEST_OUTPUT_KEY)
    if isinstance(latest, tuple) and len(latest) == 2 and isinstance(latest[0], SynthesisOutput):
        _render_output_panel(latest[0], from_cache=bool(latest[1]))

    _render_history_section()
