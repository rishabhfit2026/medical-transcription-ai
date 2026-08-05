# AI Medical Transcription & Summary

Live medical transcription system: captures audio from the microphone, converts speech to
text in real time using **Whisper** (with **Voice Activity Detection** for automatic
speech chunking), and then sends the transcript to a **Large Language Model (Claude)**
that extracts patient details, chief complaints, symptoms, medical history, and clinical
observations, and generates a structured clinical summary.

## Features

- 🎙️ **Live microphone capture** in the browser (Web Audio API)
- 🔊 **Voice Activity Detection (VAD)** — energy-based VAD auto-chunks speech at natural
  pauses, so text appears while the conversation is still happening
- 📝 **Real-time transcript display** with live word and chunk counters
- 💾 **Save Recording** — download the full session audio as a WAV file
- 🧬 **AI Medical Summary** — one click sends the transcript to Claude, which returns:
  patient name/age/gender, clinical summary, chief complaints, symptoms, medical
  history, clinical observations, and a clinical impression
- ✅ **Structured outputs** — the LLM response is schema-validated JSON (no fragile parsing)

## Architecture

```
Browser (HTML/CSS/JS)                     FastAPI backend (Python)
┌─────────────────────────┐               ┌─────────────────────────────┐
│ Mic → Web Audio API     │  WAV chunk    │ POST /api/transcribe        │
│  → energy-based VAD     │ ────────────▶ │  → faster-whisper (base.en) │
│  → auto speech chunks   │  ◀──────────  │  → text                     │
│                         │    text       │                             │
│ Transcript panel        │               │                             │
│                         │  transcript   │ POST /api/summarize         │
│ "Process with AI" ────────────────────▶ │  → Claude (claude-opus-5)   │
│ Summary panel  ◀───────────────────────    → structured JSON summary  │
└─────────────────────────┘               └─────────────────────────────┘
```

- **ASR**: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) running locally
  (`base.en`, int8 on CPU) — **completely free**, no API, no audio leaves the machine.
- **VAD**: two layers — client-side energy VAD for chunking, plus Whisper's built-in
  Silero VAD filter server-side.
- **LLM**: pluggable — the app auto-detects whichever provider is configured:

  | Provider | Cost | Setup |
  |---|---|---|
  | **Groq** (recommended) | **Free** (free tier, no credit card) | free key from [console.groq.com](https://console.groq.com) |
  | **Ollama** | **Free** (runs fully local, no key) | install from [ollama.com](https://ollama.com), `ollama pull llama3.2` |
  | Anthropic Claude | Paid | `ANTHROPIC_API_KEY` |

  All providers return schema-validated JSON, so the summary panel always renders.

## Setup (100% free)

Requires Python 3.10+.

```bash
# 1. Create a virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure the (free) LLM
cp .env.example .env
# Get a FREE API key at https://console.groq.com (no credit card needed)
# and set GROQ_API_KEY=... in .env
#   — or install Ollama and run `ollama pull llama3.2` (no key needed at all)

# 3. Run the server (first start downloads the Whisper model, ~75 MB)
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in Chrome/Edge/Firefox, allow microphone access,
click **Start Mic**, and speak. When done, click **Process Transcript with AI**.

> Note: browsers only allow microphone access on `localhost` or HTTPS origins.

## Project Structure

```
├── backend/
│   ├── main.py            # FastAPI app: routes + static file serving
│   ├── transcription.py   # faster-whisper ASR
│   └── summarizer.py      # Claude medical extraction (structured outputs)
├── frontend/
│   ├── index.html         # Two-panel UI (transcription | AI summary)
│   ├── style.css
│   └── app.js             # Mic capture, VAD chunking, WAV encoding, API calls
├── requirements.txt
└── .env.example
```

## API

| Endpoint          | Method | Body                       | Response                          |
|-------------------|--------|----------------------------|-----------------------------------|
| `/api/transcribe` | POST   | multipart `audio` (WAV)    | `{ "text": "..." }`               |
| `/api/summarize`  | POST   | `{ "transcript": "..." }`  | structured medical summary JSON   |

Example summary response:

```json
{
  "patient_name": "Dr Tushar",
  "age": "30",
  "gender": "Male",
  "chief_complaints": ["persistent headache for 3 days"],
  "symptoms": ["throbbing headache", "nausea", "light sensitivity"],
  "medical_history": ["no known allergies"],
  "clinical_observations": ["BP 120/80"],
  "clinical_impression": "Likely migraine; recommend neurological evaluation if persistent",
  "summary": "30-year-old male presenting with a 3-day history of throbbing headache..."
}
```

## Disclaimer

This is a technical demo. It is **not a medical device** and its output must not be
used for actual clinical decision-making without review by a qualified professional.
