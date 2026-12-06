"""Unit tests for UI session state helpers, app entrypoint, and workspace components."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.agent.pipeline import PreparedScript, SynthesisOutput
from src.agent.prompts import AgentMode, ScriptStyle
from src.config import AppConfig
from src.services.llm_client import OllamaHealthStatus
from src.ui import components
from src.ui.state import (
    CACHE_KEY,
    EDITABLE_SCRIPT_KEY,
    HISTORY_KEY,
    LATEST_OUTPUT_KEY,
    append_history,
    get_cached_synthesis,
    init_session_state,
    make_cache_key,
    store_cached_synthesis,
)


def _sample_output(text: str = "Hello world", audio: bytes = b"RIFF1234WAVE") -> SynthesisOutput:
    return SynthesisOutput(
        spoken_text=text,
        audio_bytes=audio,
        audio_format="wav",
        mime_type="audio/wav",
        duration_seconds=0.5,
        chunks_count=1,
        voice="af_heart",
        speed=1.0,
    )


def test_make_cache_key_is_deterministic_and_sensitive() -> None:
    key_a = make_cache_key(
        spoken_text="  Hello world  ",
        voice="af_heart",
        speed=1.0,
        pause_ms=80,
        model_id="hexgrad/Kokoro-82M",
        provider="fal-ai",
    )
    key_b = make_cache_key(
        spoken_text="Hello world",
        voice="af_heart",
        speed=1.0,
        pause_ms=80,
        model_id="hexgrad/Kokoro-82M",
        provider="fal-ai",
    )
    key_c = make_cache_key(
        spoken_text="Hello world",
        voice="am_adam",
        speed=1.0,
        pause_ms=80,
        model_id="hexgrad/Kokoro-82M",
        provider="fal-ai",
    )

    assert key_a == key_b
    assert key_a != key_c


def test_bounded_session_cache() -> None:
    state: dict = {}
    init_session_state(state)

    out_1 = _sample_output("One")
    out_2 = _sample_output("Two")
    out_3 = _sample_output("Three")

    store_cached_synthesis(state, "k1", out_1, max_entries=2)
    store_cached_synthesis(state, "k2", out_2, max_entries=2)
    store_cached_synthesis(state, "k3", out_3, max_entries=2)

    assert get_cached_synthesis(state, "k1") is None
    assert get_cached_synthesis(state, "k2") == out_2
    assert get_cached_synthesis(state, "k3") == out_3
    assert len(state[CACHE_KEY]) == 2


def test_history_prepends_and_caps_entries() -> None:
    state: dict = {}
    init_session_state(state)

    append_history(state, mode_label="Direct", output=_sample_output("First"), max_items=2)
    append_history(state, mode_label="Direct", output=_sample_output("Second"), max_items=2)
    append_history(state, mode_label="Direct", output=_sample_output("Third"), max_items=2)

    history = state[HISTORY_KEY]
    assert len(history) == 2
    assert [item.spoken_text for item in history] == ["Third", "Second"]
    assert len({item.item_id for item in history}) == 2


def _make_fake_st(
    *,
    raw_text: str = "",
    button_clicks: dict[str, bool] | None = None,
) -> SimpleNamespace:
    session_state: dict = {}
    init_session_state(session_state)
    clicks = button_clicks or {}
    instantiated_keys: set[str] = set()
    errors: list[str] = []

    def _text_area(label: str, **kwargs):
        key = kwargs.get("key")
        if key:
            instantiated_keys.add(key)
            if key == "raw_input_text":
                return raw_text
            return session_state.get(key, "")
        return ""

    def _button(label: str, **kwargs):
        return clicks.get(label, False)

    def _columns(spec):
        count = spec if isinstance(spec, int) else len(spec)
        return [
            SimpleNamespace(
                button=_button,
                form_submit_button=_button,
                metric=lambda *a, **kw: None,
                subheader=lambda *a, **kw: None,
            )
            for _ in range(count)
        ]

    progress_obj = SimpleNamespace(progress=lambda *a, **kw: None, empty=lambda: None)

    return SimpleNamespace(
        session_state=session_state,
        instantiated_keys=instantiated_keys,
        errors=errors,
        sidebar=nullcontext(),
        form=lambda *a, **kw: nullcontext(),
        form_submit_button=_button,
        set_page_config=MagicMock(),
        title=MagicMock(),
        caption=MagicMock(),
        empty=lambda: SimpleNamespace(caption=MagicMock()),
        header=MagicMock(),
        subheader=MagicMock(),
        divider=MagicMock(),
        success=MagicMock(),
        warning=MagicMock(),
        info=MagicMock(),
        error=lambda msg: errors.append(str(msg)),
        write=MagicMock(),
        audio=MagicMock(),
        download_button=MagicMock(),
        text_input=lambda *a, **kw: kw.get("value", ""),
        selectbox=lambda label, options, **kw: options[0],
        radio=lambda label, options, **kw: options[0],
        slider=lambda label, **kw: kw.get("value", 1.0),
        text_area=_text_area,
        button=_button,
        columns=_columns,
        spinner=lambda *a, **kw: nullcontext(),
        progress=lambda *a, **kw: progress_obj,
        expander=lambda *a, **kw: nullcontext(),
        rerun=MagicMock(),
    )


def test_app_main_runs_cleanly_with_mocked_streamlit(monkeypatch: pytest.MonkeyPatch) -> None:
    import app

    fake_st = _make_fake_st()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(components, "st", fake_st)
    monkeypatch.setattr(app, "load_config", lambda: AppConfig(hf_token="hf_test"))
    monkeypatch.setattr(
        components.OllamaLLMClient,
        "check_health",
        lambda self: OllamaHealthStatus(
            available=True,
            model_ready=True,
            available_models=("llama3.1:latest",),
            message="Connected to Ollama (llama3.1:latest ready).",
        ),
    )

    app.main()

    fake_st.set_page_config.assert_called_once()
    fake_st.title.assert_called_once_with("Kokoro Text-to-Voice Agent")
    assert fake_st.errors == []


def test_ai_mode_prepares_script_before_rendering_editable_widget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_st = _make_fake_st(
        raw_text="Explain Kokoro briefly.",
        button_clicks={"Prepare & Generate Voice": True},
    )
    monkeypatch.setattr(components, "st", fake_st)

    prepared_before_widget: list[bool] = []

    class FakeAgent:
        def __init__(self, config: AppConfig) -> None:
            self.config = config

        def prepare_script(self, user_input: str, *, mode: AgentMode, style: ScriptStyle):
            prepared_before_widget.append(EDITABLE_SCRIPT_KEY not in fake_st.instantiated_keys)
            return PreparedScript(
                source_text=user_input,
                spoken_text="Kokoro is a fast speech model.",
                mode=mode,
                style=style,
                used_llm=True,
            )

        def synthesize_speech(self, spoken_text: str, **kwargs):
            return _sample_output(spoken_text)

    monkeypatch.setattr(components, "TextToVoiceAgent", FakeAgent)

    settings = components.SidebarSettings(
        tts_backend="local",
        hf_token_override=None,
        voice="af_heart",
        speed=1.0,
        pause_ms=80,
        mode=AgentMode.SCRIPT_WRITER,
        style=ScriptStyle.NARRATOR,
        ollama_model="llama3.1:latest",
    )

    components.render_main_workspace(AppConfig(hf_token="hf_test"), settings)

    assert prepared_before_widget == [True]
    assert fake_st.session_state[EDITABLE_SCRIPT_KEY] == "Kokoro is a fast speech model."
    assert fake_st.session_state[LATEST_OUTPUT_KEY][0].spoken_text == "Kokoro is a fast speech model."
    assert len(fake_st.session_state[HISTORY_KEY]) == 1
    assert fake_st.errors == []
