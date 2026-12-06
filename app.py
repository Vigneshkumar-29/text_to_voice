"""Streamlit entrypoint for the Kokoro Text-to-Voice Agent."""

from __future__ import annotations

import streamlit as st

from src.config import load_config
from src.ui.components import render_main_workspace, render_sidebar
from src.ui.state import init_session_state


def main() -> None:
    """Configure page, resolve runtime settings, and render the application."""
    base_config = load_config()

    st.set_page_config(
        page_title=base_config.app_title,
        page_icon=":studio_microphone:",
        layout="wide",
    )

    init_session_state(st.session_state)

    st.title(base_config.app_title)
    caption_placeholder = st.empty()

    settings = render_sidebar(base_config)

    active_config = base_config.with_overrides(
        tts_backend=settings.tts_backend,
        hf_token=settings.hf_token_override or base_config.hf_token,
        ollama_model=settings.ollama_model,
    )

    if active_config.tts_backend == "local":
        caption_placeholder.caption(
            f"Local Kokoro ONNX (`{active_config.local_model_path}`) — Offline & Free "
            "| Optional local AI prep via Ollama"
        )
    else:
        caption_placeholder.caption(
            f"Remote TTS via Hugging Face `{active_config.hf_model_id}` ({active_config.hf_provider}) "
            "| Optional local AI prep via Ollama"
        )

    render_main_workspace(active_config, settings)


if __name__ == "__main__":
    main()
