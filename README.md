# Kokoro Text-to-Voice Agent

A Streamlit Text-to-Voice conversion agent powered remotely by Hugging Face [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M) via Inference Providers (`fal-ai`)—with **no local TTS model download**—and optional local AI script preparation using **Llama 3.1 (`llama3.1:latest`)** via Ollama.

## Features

- **Remote Kokoro-82M Synthesis:** Uses `huggingface_hub.InferenceClient(provider="fal-ai", api_key=...)` with your `HF_TOKEN`.
- **Three Agent Modes:**
  - **Direct (No AI):** Sends your exact text straight to Kokoro-82M.
  - **Speech Polish (Llama 3.1):** Normalizes numbers, symbols, abbreviations, and markdown into natural spoken prose.
  - **Script Writer (Llama 3.1):** Turns a topic or notes into a spoken script (*Narrator*, *Podcast Host*, *Briefing*, *Storyteller*).
- **Editable Script Preview:** Review or adjust AI-generated text before calling the TTS API.
- **Long-Text Chunking & Audio Merging:** Automatically splits long text at sentence boundaries and merges synthesized WAV/MP3 chunks cleanly.
- **Session Cache & History:** Avoids duplicate HF API calls for identical inputs and keeps recent audio generations ready for replay or download.

## Setup

1. **Create and activate a virtual environment (Python 3.11+):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your Hugging Face token:
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env`:
   ```env
   HF_TOKEN=hf_your_real_token_here
   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_MODEL=llama3.1:latest
   ```
   *(Alternatively, you can paste `HF_TOKEN` for the current session in the Streamlit sidebar.)*

3. **Optional — Start local Ollama for AI modes:**
   ```powershell
   ollama pull llama3.1:latest
   ollama serve
   ```
   *(Direct TTS mode works even if Ollama is not running.)*

## Run the App

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

## Run Tests

```powershell
.venv\Scripts\python.exe -m pytest
```
