"""Medical information extraction + clinical summary via an LLM.

Supports three providers (auto-detected, or forced with LLM_PROVIDER):
  - groq      — FREE tier, no credit card (https://console.groq.com) — set GROQ_API_KEY
  - ollama    — FREE, fully local, no key (https://ollama.com) — needs `ollama serve`
  - anthropic — paid Claude API — set ANTHROPIC_API_KEY
"""

import json
import logging
import os
from typing import List, Optional

import requests
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
ANTHROPIC_MODEL = "claude-opus-5"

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
for anything not mentioned. Respond ONLY with a JSON object matching this schema:
{"patient_name": string|null, "age": string|null, "gender": string|null, \
"chief_complaints": [string], "symptoms": [string], "medical_history": [string], \
"clinical_observations": [string], "clinical_impression": string|null, "summary": string}"""


class MedicalSummary(BaseModel):
    patient_name: Optional[str] = None
    age: Optional[str] = None
    gender: Optional[str] = None
    chief_complaints: List[str] = []
    symptoms: List[str] = []
    medical_history: List[str] = []
    clinical_observations: List[str] = []
    clinical_impression: Optional[str] = None
    summary: str = ""


class ProviderNotConfigured(Exception):
    """No usable LLM provider is available."""


def _ollama_running() -> bool:
    try:
        requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        return True
    except requests.RequestException:
        return False


def detect_provider() -> str:
    forced = os.getenv("LLM_PROVIDER", "").strip().lower()
    if forced:
        return forced
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if _ollama_running():
        return "ollama"
    raise ProviderNotConfigured(
        "No LLM provider configured. Free options: (1) get a free API key at "
        "https://console.groq.com and set GROQ_API_KEY in .env, or (2) install "
        "Ollama (https://ollama.com), run `ollama pull llama3.2`, and keep "
        "`ollama serve` running. Paid option: set ANTHROPIC_API_KEY."
    )


def summarize_transcript(transcript: str) -> MedicalSummary:
    provider = detect_provider()
    logger.info("Summarizing with provider: %s", provider)
    user_msg = f"Transcript of the consultation:\n\n{transcript}"

    if provider == "groq":
        raw = _call_groq(user_msg)
    elif provider == "ollama":
        raw = _call_ollama(user_msg)
    elif provider == "anthropic":
        return _call_anthropic(user_msg)
    else:
        raise ProviderNotConfigured(f"Unknown LLM_PROVIDER '{provider}'")

    try:
        return MedicalSummary.model_validate(raw)
    except ValidationError as exc:
        logger.error("Model returned invalid JSON structure: %s", exc)
        raise RuntimeError("The AI model returned an unexpected format — try again.")


def _call_groq(user_msg: str) -> dict:
    """Groq free tier — OpenAI-compatible chat completions with JSON mode."""
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
        json={
            "model": GROQ_MODEL,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        },
        timeout=120,
    )
    resp.raise_for_status()
    return json.loads(resp.json()["choices"][0]["message"]["content"])


def _call_ollama(user_msg: str) -> dict:
    """Local Ollama — structured output enforced via the JSON schema `format`."""
    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "stream": False,
            "format": MedicalSummary.model_json_schema(),
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        },
        timeout=600,
    )
    resp.raise_for_status()
    return json.loads(resp.json()["message"]["content"])


def _call_anthropic(user_msg: str) -> MedicalSummary:
    """Anthropic Claude with schema-validated structured outputs."""
    import anthropic

    client = anthropic.Anthropic()
    response = client.messages.parse(
        model=ANTHROPIC_MODEL,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
        output_format=MedicalSummary,
    )
    return response.parsed_output
