/* Live medical transcription: mic capture + energy-based VAD auto-chunking,
   chunks sent to the backend Whisper model, transcript sent to Claude for
   the AI medical summary. */

// ---------- DOM ----------
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const clearBtn = document.getElementById("clearBtn");
const saveBtn = document.getElementById("saveBtn");
const processBtn = document.getElementById("processBtn");
const clearSummaryBtn = document.getElementById("clearSummaryBtn");
const transcriptEl = document.getElementById("transcript");
const interimEl = document.getElementById("interim");
const statusEl = document.getElementById("status");
const wordCountEl = document.getElementById("wordCount");
const chunkCountEl = document.getElementById("chunkCount");

// ---------- Audio / VAD state ----------
const TARGET_RATE = 16000;        // Whisper input rate
const SILENCE_THRESHOLD = 0.012;  // RMS below this = silence
const SILENCE_HANGOVER_MS = 800;  // silence duration that closes a chunk
const MIN_CHUNK_MS = 400;         // discard chunks shorter than this
const MAX_CHUNK_MS = 15000;       // force-flush very long speech

let audioCtx = null;
let mediaStream = null;
let processor = null;
let sourceNode = null;

let recording = false;
let speechBuffer = [];      // Float32 samples of the current chunk
let fullRecording = [];     // everything captured, for Save Recording
let captureRate = 48000;    // actual AudioContext sample rate, set on start
let inSpeech = false;
let silenceMs = 0;
let speechMs = 0;
let chunkCount = 0;
let pendingUploads = 0;

// ---------- Controls ----------
startBtn.addEventListener("click", startMic);
stopBtn.addEventListener("click", stopMic);
clearBtn.addEventListener("click", () => {
  transcriptEl.value = "";
  updateWordCount();
  chunkCount = 0;
  chunkCountEl.textContent = "0";
});
saveBtn.addEventListener("click", saveRecording);
processBtn.addEventListener("click", processTranscript);
clearSummaryBtn.addEventListener("click", clearSummary);
transcriptEl.addEventListener("input", updateWordCount);

async function startMic() {
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true },
    });
  } catch (err) {
    setStatus("Microphone access denied — allow mic permission and retry.", "error");
    return;
  }

  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  captureRate = audioCtx.sampleRate;
  sourceNode = audioCtx.createMediaStreamSource(mediaStream);
  processor = audioCtx.createScriptProcessor(4096, 1, 1);

  processor.onaudioprocess = (e) => {
    if (!recording) return;
    const input = e.inputBuffer.getChannelData(0);
    handleAudioFrame(new Float32Array(input));
  };

  sourceNode.connect(processor);
  processor.connect(audioCtx.destination);

  recording = true;
  inSpeech = false;
  silenceMs = 0;
  speechMs = 0;
  speechBuffer = [];

  startBtn.disabled = true;
  stopBtn.disabled = false;
  setStatus("● Recording — speak naturally. VAD is auto-chunking your speech.", "recording");
}

function stopMic() {
  recording = false;
  if (inSpeech) flushChunk(); // don't lose the trailing utterance

  if (processor) { processor.disconnect(); processor = null; }
  if (sourceNode) { sourceNode.disconnect(); sourceNode = null; }
  if (mediaStream) { mediaStream.getTracks().forEach((t) => t.stop()); mediaStream = null; }
  if (audioCtx) { audioCtx.close(); audioCtx = null; }

  startBtn.disabled = false;
  stopBtn.disabled = true;
  saveBtn.disabled = fullRecording.length === 0;
  interimEl.textContent = "";
  setStatus("Stopped. Click 'Process Transcript with AI' to generate the summary.");
}

// ---------- VAD ----------
function handleAudioFrame(frame) {
  fullRecording.push(frame);

  let sum = 0;
  for (let i = 0; i < frame.length; i++) sum += frame[i] * frame[i];
  const rms = Math.sqrt(sum / frame.length);
  const frameMs = (frame.length / audioCtx.sampleRate) * 1000;

  if (rms >= SILENCE_THRESHOLD) {
    // speech
    if (!inSpeech) {
      inSpeech = true;
      speechMs = 0;
      interimEl.textContent = "🗣 Speech detected — listening...";
    }
    silenceMs = 0;
    speechMs += frameMs;
    speechBuffer.push(frame);
    if (speechMs >= MAX_CHUNK_MS) flushChunk();
  } else if (inSpeech) {
    // trailing silence inside an utterance — keep a little for natural cuts
    silenceMs += frameMs;
    speechBuffer.push(frame);
    if (silenceMs >= SILENCE_HANGOVER_MS) flushChunk();
  }
}

function flushChunk() {
  const chunkFrames = speechBuffer;
  speechBuffer = [];
  inSpeech = false;
  const durMs = speechMs;
  silenceMs = 0;
  speechMs = 0;

  if (durMs < MIN_CHUNK_MS || chunkFrames.length === 0) {
    interimEl.textContent = "";
    return;
  }

  const wav = encodeWav(mergeAndResample(chunkFrames, captureRate, TARGET_RATE), TARGET_RATE);
  interimEl.textContent = "⏳ Transcribing chunk...";
  uploadChunk(wav);
}

async function uploadChunk(wavBlob) {
  pendingUploads++;
  try {
    const form = new FormData();
    form.append("audio", wavBlob, "chunk.wav");
    const res = await fetch("/api/transcribe", { method: "POST", body: form });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    const data = await res.json();
    if (data.text) {
      transcriptEl.value = (transcriptEl.value + " " + data.text).trim();
      transcriptEl.scrollTop = transcriptEl.scrollHeight;
      chunkCount++;
      chunkCountEl.textContent = String(chunkCount);
      updateWordCount();
    }
  } catch (err) {
    setStatus("Transcription error: " + err.message, "error");
  } finally {
    pendingUploads--;
    if (recording) {
      setStatus("● Recording — speak naturally. VAD is auto-chunking your speech.", "recording");
    }
    if (pendingUploads === 0 && interimEl.textContent.startsWith("⏳")) {
      interimEl.textContent = "";
    }
  }
}

// ---------- Audio utils ----------
function mergeAndResample(frames, fromRate, toRate) {
  let total = 0;
  for (const f of frames) total += f.length;
  const merged = new Float32Array(total);
  let off = 0;
  for (const f of frames) { merged.set(f, off); off += f.length; }

  if (fromRate === toRate) return merged;
  const ratio = fromRate / toRate;
  const outLen = Math.floor(merged.length / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    out[i] = merged[Math.floor(i * ratio)];
  }
  return out;
}

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);          // PCM
  view.setUint16(22, 1, true);          // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);

  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function saveRecording() {
  if (fullRecording.length === 0) return;
  const rate = 16000;
  const wav = encodeWav(mergeAndResample(fullRecording, captureRate, rate), rate);
  const url = URL.createObjectURL(wav);
  const a = document.createElement("a");
  a.href = url;
  a.download = `recording-${new Date().toISOString().replace(/[:.]/g, "-")}.wav`;
  a.click();
  URL.revokeObjectURL(url);
}

// ---------- AI summary ----------
async function processTranscript() {
  const transcript = transcriptEl.value.trim();
  if (!transcript) {
    setStatus("Nothing to process — record or type a transcript first.", "error");
    return;
  }
  processBtn.disabled = true;
  processBtn.textContent = "⏳ Analyzing with AI...";
  setStatus("Sending transcript to the AI model...");

  try {
    const res = await fetch("/api/summarize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ transcript }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || res.statusText);
    renderSummary(data);
    setStatus("✅ AI medical summary generated.");
  } catch (err) {
    setStatus("AI processing failed: " + err.message, "error");
  } finally {
    processBtn.disabled = false;
    processBtn.textContent = "⚡ Process Transcript with AI";
  }
}

function renderSummary(d) {
  document.getElementById("patientName").textContent = d.patient_name || "—";
  document.getElementById("patientAge").textContent = d.age || "—";
  document.getElementById("patientGender").textContent = d.gender || "—";
  document.getElementById("summaryBox").value = d.summary || "";

  renderTags("complaints", d.chief_complaints, "No complaints extracted", "");
  renderTags("symptoms", d.symptoms, "No symptoms extracted", "warn");
  renderTags("history", d.medical_history, "No history extracted", "info");
  renderTags("observations", d.clinical_observations, "No observations extracted", "info");

  const imp = document.getElementById("impression");
  if (d.clinical_impression) {
    imp.textContent = d.clinical_impression;
    imp.classList.remove("empty");
  } else {
    imp.textContent = "No diagnosis inferred";
    imp.classList.add("empty");
  }
}

function renderTags(id, items, emptyText, tagClass) {
  const el = document.getElementById(id);
  el.innerHTML = "";
  if (!items || items.length === 0) {
    el.classList.add("empty");
    el.textContent = emptyText;
    return;
  }
  el.classList.remove("empty");
  for (const item of items) {
    const span = document.createElement("span");
    span.className = "tag" + (tagClass ? " " + tagClass : "");
    span.textContent = item;
    el.appendChild(span);
  }
}

function clearSummary() {
  document.getElementById("patientName").textContent = "—";
  document.getElementById("patientAge").textContent = "—";
  document.getElementById("patientGender").textContent = "—";
  document.getElementById("summaryBox").value = "";
  renderTags("complaints", [], "No complaints extracted yet");
  renderTags("symptoms", [], "No symptoms extracted yet");
  renderTags("history", [], "No history extracted yet");
  renderTags("observations", [], "No observations extracted yet");
  const imp = document.getElementById("impression");
  imp.textContent = "No diagnosis inferred";
  imp.classList.add("empty");
}

// ---------- Misc ----------
function updateWordCount() {
  const words = transcriptEl.value.trim().split(/\s+/).filter(Boolean);
  wordCountEl.textContent = String(words.length);
}

function setStatus(msg, cls) {
  statusEl.textContent = msg;
  statusEl.className = "status" + (cls ? " " + cls : "");
}
