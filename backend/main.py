"""FastAPI backend: live transcription (Whisper) + AI medical summary (Claude)."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.transcription import get_model, transcribe_audio
from backend.summarizer import ProviderNotConfigured, summarize_transcript

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the Whisper model at startup so the first chunk isn't slow."""
    get_model()
    yield


app = FastAPI(title="AI Medical Transcription", lifespan=lifespan)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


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
    try:
        result = summarize_transcript(transcript)
    except ProviderNotConfigured as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else 502
        if status == 401:
            raise HTTPException(status_code=503, detail="Invalid API key for the LLM provider.")
        if status == 429:
            raise HTTPException(status_code=429, detail="LLM rate limit hit — wait a moment and retry.")
        logger.exception("LLM provider error")
        raise HTTPException(status_code=502, detail=f"LLM provider error (HTTP {status}).")
    except requests.RequestException:
        raise HTTPException(status_code=502, detail="Could not reach the LLM provider.")
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return result.model_dump()


@app.get("/")
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/", StaticFiles(directory=FRONTEND_DIR), name="static")
