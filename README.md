# Kokoro Text-to-Voice Agent

A Streamlit Text-to-Voice conversion agent powered by **Kokoro-82M** (running **locally & offline** via `kokoro-onnx` in `./models`, with an optional remote Hugging Face Inference Providers backend) and optional local AI script preparation using **Llama 3.1 (`llama3.1:latest`)** via Ollama.

## Features

- **Local Kokoro-82M (Default, Free & Offline):** Runs `kokoro-v1.0.onnx` + `voices-v1.0.bin` directly from `D:\Code\text-voice\models\` using `kokoro-onnx`—no API credits or `HF_TOKEN` needed.
- **Optional Remote Hugging Face API:** Switchable in the sidebar to `hexgrad/Kokoro-82M` via `InferenceClient(provider="fal-ai")`.
- **Three Agent Modes:**
  - **Direct (No AI):** Sends your exact text straight to Kokoro-82M.
  - **Speech Polish (Llama 3.1):** Normalizes numbers, symbols, abbreviations, and markdown into natural spoken prose.
  - **Script Writer (Llama 3.1):** Turns a topic or notes into a spoken script (*Narrator*, *Podcast Host*, *Briefing*, *Storyteller*).
- **Editable Script Preview:** Review or adjust AI-generated text before synthesizing audio.
- **Long-Text Chunking & Audio Merging:** Automatically splits long text at sentence boundaries and merges synthesized WAV/MP3 chunks cleanly.
- **Session Cache & History:** Avoids duplicate synthesis for identical inputs and keeps recent audio generations ready for replay or download.

## Setup

1. **Create and activate a virtual environment (Python 3.11+):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install --no-cache-dir -r requirements.txt
   ```

2. **Download local Kokoro model files into `./models` (gitignored):**
   ```powershell
   New-Item -ItemType Directory -Path models -Force | Out-Null
   Invoke-WebRequest -Uri "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx" -OutFile "models\kokoro-v1.0.onnx"
   Invoke-WebRequest -Uri "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin" -OutFile "models\voices-v1.0.bin"
   ```

3. **Optional — Configure `.env` (for Ollama or remote HF API):**
   ```powershell
   Copy-Item .env.example .env
   ```
   *(Local Kokoro mode works out of the box without `HF_TOKEN`.)*

4. **Optional — Start local Ollama for AI modes:**
   ```powershell
   ollama pull llama3.1:latest
   ollama serve
   ```

## Run the App

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

## Run Tests

```powershell
.venv\Scripts\python.exe -m pytest
```
