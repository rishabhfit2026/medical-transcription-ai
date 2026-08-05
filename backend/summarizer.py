"""Medical information extraction + clinical summary via the Claude API."""

import logging
from typing import List, Optional

import anthropic
from pydantic import BaseModel

logger = logging.getLogger(__name__)

MODEL = "claude-opus-5"

SYSTEM_PROMPT = """You are a clinical documentation assistant. You are given the raw \
transcript of a doctor-patient conversation captured by a speech-to-text system \
(it may contain transcription errors, filler words, and missing punctuation).

Extract the medical information faithfully from the transcript:
- Patient details (name, age, gender) — only if explicitly stated.
- Chief complaints: the main reasons the patient came in, in the patient's terms.
- Symptoms: all symptoms mentioned, with duration/severity when stated.
- Medical history: past conditions, surgeries, medications, allergies, family history.
- Clinical observations: findings, vitals, or examination notes the clinician states.
- Clinical impression: the likely assessment/diagnosis if one is stated or strongly \
implied; otherwise a cautious differential phrased as a possibility.
- Summary: a concise, structured clinical summary (3-6 sentences) suitable for a \
medical record.

Do not invent information that is not in the transcript. Use null or empty lists \
for anything not mentioned."""


class MedicalSummary(BaseModel):
    patient_name: Optional[str]
    age: Optional[str]
    gender: Optional[str]
    chief_complaints: List[str]
    symptoms: List[str]
    medical_history: List[str]
    clinical_observations: List[str]
    clinical_impression: Optional[str]
    summary: str


def summarize_transcript(transcript: str) -> MedicalSummary:
    """Send the transcript to Claude and return structured medical data."""
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

    response = client.messages.parse(
        model=MODEL,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Transcript of the consultation:\n\n{transcript}",
            }
        ],
        output_format=MedicalSummary,
    )
    return response.parsed_output
