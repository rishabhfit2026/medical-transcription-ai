"""Speech-to-text using faster-whisper (local Whisper inference)."""

import io
import logging

from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)

MODEL_SIZE = "base.en"

_model: WhisperModel | None = None


def get_model() -> WhisperModel:
    """Lazily load the Whisper model (downloads on first use)."""
    global _model
    if _model is None:
        logger.info("Loading Whisper model '%s'...", MODEL_SIZE)
        _model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
        logger.info("Whisper model loaded.")
    return _model


def transcribe_audio(audio_bytes: bytes) -> str:
    """Transcribe a WAV/webm audio chunk to text."""
    model = get_model()
    segments, _info = model.transcribe(
        io.BytesIO(audio_bytes),
        language="en",
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
    )
    return " ".join(seg.text.strip() for seg in segments).strip()
