"""FastAPI backend: live transcription (Whisper) + AI medical summary (Claude)."""

import logging
import os
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.transcription import get_model, transcribe_audio
from backend.summarizer import summarize_transcript

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Medical Transcription")

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@app.on_event("startup")
def warm_up():
    """Load the Whisper model at startup so the first chunk isn't slow."""
    get_model()


@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    """Transcribe one VAD-detected speech chunk (WAV) to text."""
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio chunk")
    try:
        text = transcribe_audio(audio_bytes)
    except Exception as exc:
        logger.exception("Transcription failed")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}")
    return {"text": text}


class SummarizeRequest(BaseModel):
    transcript: str


@app.post("/api/summarize")
def summarize(req: SummarizeRequest):
    """Send the full transcript to Claude for medical extraction + summary."""
    transcript = req.transcript.strip()
    if not transcript:
        raise HTTPException(status_code=400, detail="Transcript is empty")
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="ANTHROPIC_API_KEY is not set. Add it to the .env file.",
        )
    try:
        result = summarize_transcript(transcript)
    except anthropic.AuthenticationError:
        raise HTTPException(status_code=503, detail="Invalid Anthropic API key.")
    except anthropic.RateLimitError:
        raise HTTPException(status_code=429, detail="Rate limited — retry shortly.")
    except anthropic.APIStatusError as exc:
        logger.exception("Claude API error")
        raise HTTPException(status_code=502, detail=f"Claude API error: {exc.message}")
    except anthropic.APIConnectionError:
        raise HTTPException(status_code=502, detail="Could not reach the Claude API.")
    return result.model_dump()


@app.get("/")
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/", StaticFiles(directory=FRONTEND_DIR), name="static")
