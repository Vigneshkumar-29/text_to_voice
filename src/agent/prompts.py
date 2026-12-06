"""Agent modes, script styles, and system prompts for local Llama 3.1."""

from __future__ import annotations

from enum import Enum
from typing import Final


class AgentMode(str, Enum):
    """How user input is prepared before sending to Kokoro-82M TTS."""

    DIRECT = "direct"
    SPEECH_POLISH = "speech_polish"
    SCRIPT_WRITER = "script_writer"


class ScriptStyle(str, Enum):
    """Spoken delivery persona used in Script Writer mode."""

    NARRATOR = "narrator"
    PODCAST = "podcast"
    BRIEFING = "briefing"
    STORYTELLER = "storyteller"


MODE_LABELS: Final[dict[AgentMode, str]] = {
    AgentMode.DIRECT: "Direct (No AI — exact text)",
    AgentMode.SPEECH_POLISH: "Speech Polish (Llama 3.1 cleanup)",
    AgentMode.SCRIPT_WRITER: "Script Writer (Llama 3.1 prompt → script)",
}

STYLE_LABELS: Final[dict[ScriptStyle, str]] = {
    ScriptStyle.NARRATOR: "Clear Narrator",
    ScriptStyle.PODCAST: "Podcast Host",
    ScriptStyle.BRIEFING: "Concise Briefing",
    ScriptStyle.STORYTELLER: "Storyteller",
}

_STYLE_INSTRUCTIONS: Final[dict[ScriptStyle, str]] = {
    ScriptStyle.NARRATOR: (
        "Adopt a calm, clear, authoritative documentary narrator tone with smooth transitions."
    ),
    ScriptStyle.PODCAST: (
        "Adopt a warm, conversational, engaging podcast host tone that feels natural aloud."
    ),
    ScriptStyle.BRIEFING: (
        "Adopt a crisp, focused executive briefing tone—high signal, concise sentences, zero fluff."
    ),
    ScriptStyle.STORYTELLER: (
        "Adopt a vivid, expressive storyteller tone with natural pacing and rhythm."
    ),
}

_COMMON_TTS_RULES: Final[str] = (
    "Output ONLY the final spoken script—no preamble, no explanations, no titles, "
    "no markdown formatting (*, #, `, bullet points), no stage directions like [pause] or "
    "[music], and no quotation marks around the entire response. "
    "Write out symbols, numbers, currencies, percentages, and awkward abbreviations "
    "in a natural spoken form (for example, 'Dr.' -> 'Doctor', '$42' -> 'forty-two dollars', "
    "'50%' -> 'fifty percent')."
)


def build_speech_polish_prompt() -> str:
    """Return system prompt that normalizes raw text for natural TTS pronunciation."""
    return (
        "You are a speech preparation editor optimizing text for a Text-to-Speech engine.\n"
        "Preserve the user's exact meaning, facts, and structure, while cleaning up formatting "
        "and phrasing so it sounds completely natural when read aloud.\n"
        "Remove URLs, raw code syntax, emojis, and markdown artifacts, or paraphrase them cleanly "
        "if essential to the sentence.\n"
        f"{_COMMON_TTS_RULES}"
    )


def build_script_writer_prompt(style: ScriptStyle = ScriptStyle.NARRATOR) -> str:
    """Return system prompt that turns a topic or notes into a spoken script."""
    style_rule = _STYLE_INSTRUCTIONS[style]
    return (
        "You are an expert audio scriptwriter crafting text specifically to be spoken aloud by "
        "a Text-to-Speech voice.\n"
        f"{style_rule}\n"
        "Use short-to-medium sentences with natural punctuation for breathing pauses.\n"
        f"{_COMMON_TTS_RULES}"
    )
