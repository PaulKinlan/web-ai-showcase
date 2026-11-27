// Interactive controller for /showcases/voice-deck/ (Tactile Voice Memo Cassette Deck).
// Chains three real on-device models in isolated Web Workers (sharing existing local workers
// and Cache Storage — zero duplicate downloads, zero bundled audio files):
//   1. Silero VAD v5 (~2.2 MB, onnxruntime-web WASM) — neural speech segmentation
//   2. Moonshine Base (~68 MB, transformers.js q8 WASM/WebGPU) — fast speech-to-text
//   3. Kokoro 82M (~92 MB, kokoro-js q8 WASM/WebGPU) — demo tape synth & transcript playback

import { createModelLoader } from "/web-ai-showcase/lib/model-loader.js";
import { hydrateShowCode } from "/web-ai-showcase/lib/show-code.js";
import { VadEngine } from "/web-ai-showcase/models/silero-vad/vad.js";
import { decodeToMono16k, MoonshineEngine } from "/web-ai-showcase/models/moonshine-asr/moonshine.js";
import { KokoroEngine } from "/web-ai-showcase/models/kokoro-text-to-speech/kokoro.js";
import {
  computeSpoolRadii,
  computeWaveformPeaks,
  concatPcmWithPause,
  encodeMonoWav,
  formatTimecode,
  formatTranscriptMarkdown,
  resampleLinear,
  sliceVadSegments,
  TAPE_PRESETS,
  TARGET_ASR_RATE,
} from "./deck-core.mjs";

hydrateShowCode();

const $ = (id) => document.getElementById(id);

const vadEngine = new VadEngine();
const asrEngine = new MoonshineEngine();
const ttsEngine = new KokoroEngine();

const state = {
  vadReady: false,
  asrReady: false,
  ttsReady: false,
  busy: false,
  activePreset: "design",
  tapeTitle: TAPE_PRESETS.design.title,
  tapeLabel: TAPE_PRESETS.design.label,
  pcm16k: null, // Float32Array @ 16 kHz mono (fed to Silero VAD + Moonshine ASR)
  playPcm: null, // Float32Array @ playRate (high-quality playback / WAV export)
  playRate: 24000,
  durationSec: 0,
  peaks: new Float32Array(160),
  vadProbs: null, // Float32Array per 512-sample frame @ 16 kHz
  vadFrameSec: 512 / 16000,
  vadSegments: [],
  speechRatio: null,
  transcripts: [], // [{ index, start, end, text, ms, rtf, tokens }]
  timings: { ttsMs: null, vadMs: null, asrMs: null, asrRtf: null },
  // Transport & animation
  playing: false,
  recording: false,
  playbackRate: 1.0,
  playOffsetSec: 0,
  playStartCtxTime: 0,
  reelAngle: 0,
  vuNeedle: 0,
  vadNeedle: 0,
  ledMode: "STANDBY",
  wavUrl: null,
};

let audioCtx = null;
let playSource = null;
let analyser = null;
let analyserBuf = null;
let micStream = null;
let micRecorder = null;
let micChunks = [];
let micSource = null;
let rafId = null;
let lastFrameTime = performance.now();

const reduceMotion = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

function ensureAudioContext() {
  if (!audioCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AC();
  }
  if (audioCtx.state === "suspended") {
    audioCtx.resume().catch(() => {});
  }
  return audioCtx;
}

function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

function setStatus(msg, isErr = false) {
  const el = $("deckStatus");
  el.textContent = msg;
  el.className = isErr ? "status err" : "status";
}

function updateControls() {
  const hasTape = Boolean(state.pcm16k && state.pcm16k.length > 0);
  $("playBtn").disabled = !hasTape || state.recording;
  $("stopBtn").disabled = !state.playing && !state.recording;
  $("rewBtn").disabled = !hasTape || state.recording;
  $("downloadWavBtn").disabled = !hasTape;
  $("runPipelineBtn").disabled = !hasTape || !state.vadReady || !state.asrReady || state.busy;
  $("synthTapeBtn").disabled = !state.ttsReady || state.busy || state.recording;
  $("speakBackBtn").disabled = !state.ttsReady || state.busy || state.transcripts.length === 0;
  $("copyMdBtn").disabled = state.transcripts.length === 0;
  $("downloadMdBtn").disabled = state.transcripts.length === 0;
  $("playBtn").textContent = state.playing ? "❚❚ Pause" : "▶ Play";
  $("playBtn").setAttribute("aria-pressed", String(state.playing));
  $("recBtn").textContent = state.recording ? "■ Stop Rec" : "● Rec Mic";
  $("recBtn").setAttribute("aria-pressed", String(state.recording));
  for (const btn of $("presetRow").querySelectorAll("button[data-preset]")) {
    btn.disabled = !state.ttsReady || state.busy || state.recording;
    btn.setAttribute("aria-pressed", String(btn.dataset.preset === state.activePreset));
  }
}

function currentPlayheadSec() {
  if (state.playing && audioCtx) {
    const elapsed = (audioCtx.currentTime - state.playStartCtxTime) * state.playbackRate;
    return Math.min(state.durationSec, Math.max(0, state.playOffsetSec + elapsed));
  }
  return Math.min(state.durationSec, Math.max(0, state.playOffsetSec));
}

function stopPlayback(resetOffset = false) {
  if (playSource) {
    try {
      playSource.onended = null;
      playSource.stop();
      playSource.disconnect();
    } catch {
      // Already stopped.
    }
    playSource = null;
  }
  if (state.playing) {
    state.playOffsetSec = resetOffset ? 0 : currentPlayheadSec();
    state.playing = false;
  } else if (resetOffset) {
    state.playOffsetSec = 0;
  }
  if (!state.recording && !state.busy) state.ledMode = "STANDBY";
  updateControls();
}

function startPlayback(fromSec = state.playOffsetSec) {
  if (!state.playPcm || !state.playPcm.length) return;
  stopPlayback(false);
  const ctx = ensureAudioContext();
  const buf = ctx.createBuffer(1, state.playPcm.length, state.playRate);
  buf.getChannelData(0).set(state.playPcm);

  analyser = ctx.createAnalyser();
  analyser.fftSize = 1024;
  analyserBuf = new Float32Array(analyser.fftSize);

  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.playbackRate.value = state.playbackRate;
  src.connect(analyser);
  analyser.connect(ctx.destination);

  const clampedStart = fromSec >= state.durationSec - 0.05 ? 0 : Math.max(0, fromSec);
  state.playOffsetSec = clampedStart;
  state.playStartCtxTime = ctx.currentTime;
  state.playing = true;
  state.ledMode = "PLAY";
  playSource = src;

  src.onended = () => {
    if (playSource === src) {
      playSource = null;
      state.playing = false;
      state.playOffsetSec = 0;
      if (!state.busy) state.ledMode = "STANDBY";
      updateControls();
    }
  };
  src.start(0, clampedStart);
  updateControls();
}

function loadTapeAudio({ playPcm, playRate, pcm16k, title, label }) {
  stopPlayback(true);
  state.playPcm = playPcm;
  state.playRate = playRate;
  state.pcm16k = pcm16k;
  state.durationSec = pcm16k.length / TARGET_ASR_RATE;
  state.tapeTitle = title;
  state.tapeLabel = label;
  state.peaks = computeWaveformPeaks(pcm16k, 160);
  state.vadProbs = null;
  state.vadSegments = [];
  state.speechRatio = null;
  state.transcripts = [];
  state.playOffsetSec = 0;

  if (state.wavUrl) URL.revokeObjectURL(state.wavUrl);
  const wavBuf = encodeMonoWav(playPcm, playRate);
  state.wavUrl = URL.createObjectURL(new Blob([wavBuf], { type: "audio/wav" }));

  renderTranscriptCard();
  renderMetrics();
  drawRibbon();
  updateControls();
}

function renderMetrics() {
  $("mDur").textContent = state.durationSec > 0 ? `${state.durationSec.toFixed(2)} s` : "—";
  $("mSpeech").textContent = state.speechRatio != null
    ? `${Math.round(state.speechRatio * 100)}% (${state.vadSegments.length} segs)`
    : "—";
  $("mVadMs").textContent = state.timings.vadMs != null ? `${state.timings.vadMs} ms` : "—";
  $("mAsrMs").textContent = state.timings.asrMs != null
    ? `${state.timings.asrMs} ms (${state.timings.asrRtf ?? "—"}× RTF)`
    : "—";
  $("mTtsMs").textContent = state.timings.ttsMs != null ? `${state.timings.ttsMs} ms` : "—";
}

function renderTranscriptCard() {
  const list = $("transcriptList");
  if (!state.transcripts.length) {
    list.innerHTML = `<p class="muted">Synthesize a demo tape, record your mic, or drop a local audio file — then Silero VAD slices speech bursts and Moonshine Base prints timestamped notes here.</p>`;
    return;
  }
  list.innerHTML = state.transcripts
    .map(
      (entry) =>
        `<article class="memo-entry">` +
        `<div class="memo-entry-head">` +
        `<button type="button" class="time-jump" data-jump="${entry.start.toFixed(3)}" aria-label="Jump tape to ${formatTimecode(entry.start)}">▶ ${formatTimecode(entry.start)} – ${formatTimecode(entry.end)}</button>` +
        `<span class="memo-meta">Segment #${entry.index} · ${entry.ms} ms · ${entry.tokens ?? "—"} tok</span>` +
        `</div>` +
        `<p class="memo-text" contenteditable="true" data-idx="${entry.index - 1}" aria-label="Editable transcript for segment ${entry.index}">${escapeHTML(entry.text)}</p>` +
        `</article>`,
    )
    .join("");
}

async function runVadAndTranscribe() {
  if (!state.pcm16k || !state.vadReady || !state.asrReady || state.busy) return;
  state.busy = true;
  state.ledMode = "VAD";
  updateControls();
  setStatus("Stage 1 · Silero VAD v5 scanning 512-sample frames for speech segments…");

  try {
    const vadRes = await vadEngine.run(state.pcm16k, { threshold: 0.45 });
    state.vadProbs = vadRes.probs;
    state.vadFrameSec = vadRes.frameSec || 512 / TARGET_ASR_RATE;
    state.vadSegments = vadRes.segments || [];
    state.speechRatio = vadRes.speechRatio ?? 0;
    state.timings.vadMs = vadRes.ms;
    drawRibbon();
    renderMetrics();

    let slices = sliceVadSegments(state.pcm16k, state.vadSegments, { padSec: 0.14, mergeGapSec: 0.25 });
    if (!slices.length && state.pcm16k.length > 0) {
      // Fallback: transcribe whole clip if VAD saw quiet/low-amplitude audio
      slices = [{
        index: 1,
        start: 0,
        end: state.durationSec,
        durationSec: state.durationSec,
        pcm: state.pcm16k,
      }];
    }

    state.ledMode = "ASR";
    setStatus(`Stage 2 · Moonshine Base transcribing ${slices.length} VAD speech segment${slices.length === 1 ? "" : "s"}…`);

    const results = [];
    let totalAsrMs = 0;
    let totalSpeechSec = 0;
    for (const sl of slices) {
      const asrRes = await asrEngine.transcribe(sl.pcm, sl.durationSec);
      totalAsrMs += asrRes.ms || 0;
      totalSpeechSec += sl.durationSec;
      results.push({
        index: sl.index,
        start: sl.start,
        end: sl.end,
        text: asrRes.text || "(inaudible)",
        ms: asrRes.ms || 0,
        tokens: asrRes.tokens,
        rtf: asrRes.rtf,
      });
    }
    state.transcripts = results;
    state.timings.asrMs = totalAsrMs;
    state.timings.asrRtf = totalSpeechSec > 0 ? (totalAsrMs / 1000 / totalSpeechSec).toFixed(2) : "—";
    renderTranscriptCard();
    renderMetrics();
    const silencePct = Math.max(0, Math.round((1 - (state.speechRatio || 0)) * 100));
    setStatus(
      `Done · Silero VAD found ${slices.length} segment${slices.length === 1 ? "" : "s"} (${vadRes.ms} ms, ${silencePct}% silence skipped) → Moonshine Base transcribed in ${totalAsrMs} ms.`,
    );
  } catch (err) {
    setStatus(`Pipeline error: ${err.message}`, true);
  } finally {
    state.busy = false;
    state.ledMode = state.playing ? "PLAY" : "STANDBY";
    updateControls();
  }
}

async function synthesizePresetTape(presetKey, autoTranscribe = true) {
  const preset = TAPE_PRESETS[presetKey];
  if (!preset || !state.ttsReady || state.busy) return;
  state.activePreset = presetKey;
  state.busy = true;
  state.ledMode = "SYNTH";
  updateControls();
  setStatus(`Synthesizing “${preset.title}” on-device via Kokoro 82M (${preset.voice})…`);

  try {
    const t0 = performance.now();
    const chunks = [];
    let rate = 24000;
    for (let i = 0; i < preset.utterances.length; i++) {
      setStatus(`Kokoro 82M synthesizing utterance ${i + 1}/${preset.utterances.length}…`);
      const out = await ttsEngine.speak(preset.utterances[i], preset.voice, 1.0);
      rate = out.rate || 24000;
      chunks.push(out.pcm instanceof Float32Array ? out.pcm : new Float32Array(out.pcm));
    }
    const ttsMs = Math.round(performance.now() - t0);
    state.timings.ttsMs = ttsMs;
    const full24k = concatPcmWithPause(chunks, rate, preset.pauseSec, 0.35);
    const pcm16k = resampleLinear(full24k, rate, TARGET_ASR_RATE);
    loadTapeAudio({
      playPcm: full24k,
      playRate: rate,
      pcm16k,
      title: preset.title,
      label: `${preset.label} · ${preset.voice}`,
    });
    state.busy = false;
    state.ledMode = "STANDBY";
    updateControls();

    if (autoTranscribe && state.vadReady && state.asrReady) {
      await runVadAndTranscribe();
    } else {
      setStatus(`Synthesized ${state.durationSec.toFixed(2)} s demo tape in ${ttsMs} ms — load Silero VAD + Moonshine Base to transcribe.`);
    }
  } catch (err) {
    state.busy = false;
    state.ledMode = "STANDBY";
    updateControls();
    setStatus(`Kokoro synthesis error: ${err.message}`, true);
  }
}

async function speakBackTranscript() {
  if (!state.ttsReady || state.busy || !state.transcripts.length) return;
  const fullText = state.transcripts.map((t) => t.text.trim()).filter(Boolean).join(" ");
  if (!fullText) return;
  state.busy = true;
  state.ledMode = "SYNTH";
  updateControls();
  setStatus("Kokoro 82M generating studio voice-over from your edited transcript…");
  try {
    const out = await ttsEngine.speak(fullText, "af_heart", 1.0);
    state.timings.ttsMs = out.ms;
    const pcm = out.pcm instanceof Float32Array ? out.pcm : new Float32Array(out.pcm);
    const rate = out.rate || 24000;
    const pcm16k = resampleLinear(pcm, rate, TARGET_ASR_RATE);
    loadTapeAudio({
      playPcm: pcm,
      playRate: rate,
      pcm16k,
      title: `${state.tapeTitle} (Voice-Over)`,
      label: "Side B · Kokoro 82M Playback",
    });
    renderMetrics();
    startPlayback(0);
    setStatus(`Generated ${out.durSec.toFixed(2)} s voice-over in ${out.ms} ms — playing back on deck.`);
  } catch (err) {
    setStatus(`Speak-back error: ${err.message}`, true);
  } finally {
    state.busy = false;
    updateControls();
  }
}

async function toggleMicRecording() {
  if (state.recording) {
    micRecorder?.stop();
    return;
  }
  stopPlayback(false);
  try {
    micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const ctx = ensureAudioContext();
    micSource = ctx.createMediaStreamSource(micStream);
    analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    analyserBuf = new Float32Array(analyser.fftSize);
    micSource.connect(analyser);

    micChunks = [];
    micRecorder = new MediaRecorder(micStream);
    micRecorder.ondataavailable = (e) => {
      if (e.data.size > 0) micChunks.push(e.data);
    };
    micRecorder.onstop = async () => {
      state.recording = false;
      state.ledMode = "STANDBY";
      micSource?.disconnect();
      micSource = null;
      micStream?.getTracks().forEach((t) => t.stop());
      micStream = null;
      updateControls();
      try {
        const blob = new Blob(micChunks, { type: micRecorder.mimeType || "audio/webm" });
        const ab = await blob.arrayBuffer();
        const pcm16k = await decodeToMono16k(ab);
        loadTapeAudio({
          playPcm: pcm16k,
          playRate: TARGET_ASR_RATE,
          pcm16k,
          title: `Mic Recording · ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`,
          label: "Side A · Live Microphone",
        });
        setStatus(`Captured ${state.durationSec.toFixed(2)} s from mic — running VAD + Moonshine…`);
        if (state.vadReady && state.asrReady) await runVadAndTranscribe();
      } catch (err) {
        setStatus(`Mic decode error: ${err.message}`, true);
      }
    };
    state.recording = true;
    state.ledMode = "REC";
    micRecorder.start();
    updateControls();
    setStatus("Recording microphone locally… click Stop Rec when finished.");
  } catch (err) {
    setStatus(`Microphone unavailable: ${err.message}`, true);
  }
}

async function handleFileUpload(file) {
  if (!file) return;
  try {
    setStatus(`Decoding local audio “${file.name}” to 16 kHz mono…`);
    const ab = await file.arrayBuffer();
    const pcm16k = await decodeToMono16k(ab);
    loadTapeAudio({
      playPcm: pcm16k,
      playRate: TARGET_ASR_RATE,
      pcm16k,
      title: file.name.replace(/\.[^.]+$/, ""),
      label: "Side A · Local Upload",
    });
    if (state.vadReady && state.asrReady) await runVadAndTranscribe();
    else setStatus(`Loaded ${state.durationSec.toFixed(2)} s from ${file.name} — ready to transcribe.`);
  } catch (err) {
    setStatus(`Audio file error: ${err.message}`, true);
  }
}

// ---------- High-DPI Cassette Deck Canvas Renderer ----------
const deckCanvas = $("deckCanvas");
const dctx = deckCanvas.getContext("2d");
const ribbonCanvas = $("ribbonCanvas");
const rctx = ribbonCanvas.getContext("2d");

function syncCanvasDpr(canvas, logicalW, logicalH) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const targetW = Math.round(logicalW * dpr);
  const targetH = Math.round(logicalH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const c = canvas.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { w: logicalW, h: logicalH };
}

function drawAnalogMeter(ctx, x, y, w, h, title, level, accentColor) {
  ctx.save();
  // Meter recess
  ctx.fillStyle = "#f4efe2";
  ctx.strokeStyle = "#3f3b35";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, 8);
  ctx.fill();
  ctx.stroke();

  // Scale arc
  const cx = x + w / 2;
  const cy = y + h + 6;
  const arcR = h * 0.88;
  ctx.beginPath();
  ctx.arc(cx, cy, arcR, Math.PI * 1.24, Math.PI * 1.76);
  ctx.strokeStyle = "#8a8275";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Red peak zone
  ctx.beginPath();
  ctx.arc(cx, cy, arcR, Math.PI * 1.62, Math.PI * 1.76);
  ctx.strokeStyle = "#c83e2b";
  ctx.lineWidth = 2.5;
  ctx.stroke();

  // Tick marks
  for (let i = 0; i <= 6; i++) {
    const a = Math.PI * (1.24 + (i / 6) * 0.52);
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(a) * (arcR - 5), cy + Math.sin(a) * (arcR - 5));
    ctx.lineTo(cx + Math.cos(a) * (arcR + 2), cy + Math.sin(a) * (arcR + 2));
    ctx.strokeStyle = i >= 5 ? "#c83e2b" : "#5a544c";
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }

  // Needle
  const clamped = Math.max(0, Math.min(1, level));
  const needleAngle = Math.PI * (1.24 + clamped * 0.52);
  ctx.beginPath();
  ctx.moveTo(cx, cy - 4);
  ctx.lineTo(cx + Math.cos(needleAngle) * (arcR - 3), cy + Math.sin(needleAngle) * (arcR - 3));
  ctx.strokeStyle = accentColor;
  ctx.lineWidth = 2;
  ctx.lineCap = "round";
  ctx.stroke();

  // Pivot cap & title
  ctx.fillStyle = "#26231f";
  ctx.beginPath();
  ctx.arc(cx, y + h - 3, 5, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#4d473e";
  ctx.font = "600 9px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText(title, cx, y + 14);
  ctx.restore();
}

function drawSpool(ctx, cx, cy, packR, angle) {
  ctx.save();
  // Magnetic tape pack (warm dark oxide brown with subtle concentric grooves)
  ctx.fillStyle = "#2b1f18";
  ctx.beginPath();
  ctx.arc(cx, cy, packR, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#4a372c";
  ctx.lineWidth = 1;
  for (let r = 21; r < packR - 2; r += 5) {
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
  }

  // White mechanical hub ring
  ctx.fillStyle = "#f2eee6";
  ctx.beginPath();
  ctx.arc(cx, cy, 17, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#9b9387";
  ctx.lineWidth = 1.2;
  ctx.stroke();

  // Inner cutout + 6 spinning teeth
  ctx.fillStyle = "#171513";
  ctx.beginPath();
  ctx.arc(cx, cy, 10.5, 0, Math.PI * 2);
  ctx.fill();

  ctx.translate(cx, cy);
  ctx.rotate(angle);
  ctx.fillStyle = "#f2eee6";
  for (let i = 0; i < 6; i++) {
    ctx.save();
    ctx.rotate((i * Math.PI) / 3);
    ctx.fillRect(-2, -11.5, 4, 4.5);
    ctx.restore();
  }
  ctx.restore();
}

function drawDeckCanvas(now) {
  const dt = Math.min(0.08, (now - lastFrameTime) / 1000);
  lastFrameTime = now;

  const { w, h } = syncCanvasDpr(deckCanvas, 720, 320);
  const posSec = currentPlayheadSec();
  const progress = state.durationSec > 0 ? posSec / state.durationSec : 0;

  // Spin reels when playing, recording, or synthesizing
  if ((state.playing || state.recording || state.busy) && !reduceMotion()) {
    const speed = state.playing ? 2.6 * state.playbackRate : state.recording ? 2.2 : 1.4;
    state.reelAngle = (state.reelAngle + dt * speed) % (Math.PI * 2);
  }

  // Compute live VU level from Web Audio AnalyserNode or fallback waveform sample
  let targetVu = 0;
  if ((state.playing || state.recording) && analyser && analyserBuf) {
    analyser.getFloatTimeDomainData(analyserBuf);
    let sumSq = 0;
    for (let i = 0; i < analyserBuf.length; i++) sumSq += analyserBuf[i] * analyserBuf[i];
    const rms = Math.sqrt(sumSq / analyserBuf.length);
    targetVu = Math.min(1, rms * 4.2);
  } else if (state.peaks.length && state.durationSec > 0) {
    const idx = Math.min(state.peaks.length - 1, Math.floor(progress * state.peaks.length));
    targetVu = state.peaks[idx] * 0.65;
  }

  // Compute live Silero VAD probability needle at current playhead
  let targetVad = 0;
  if (state.vadProbs && state.vadProbs.length) {
    const frameIdx = Math.min(state.vadProbs.length - 1, Math.floor(posSec / state.vadFrameSec));
    targetVad = state.vadProbs[frameIdx] || 0;
  }
  const smooth = reduceMotion() ? 1 : Math.min(1, dt * 14);
  state.vuNeedle += (targetVu - state.vuNeedle) * smooth;
  state.vadNeedle += (targetVad - state.vadNeedle) * smooth;

  // Outer brushed matte dark chassis
  dctx.clearRect(0, 0, w, h);
  dctx.fillStyle = "#201e1c";
  dctx.beginPath();
  dctx.roundRect(6, 6, w - 12, h - 12, 20);
  dctx.fill();
  dctx.strokeStyle = "#3c3732";
  dctx.lineWidth = 2;
  dctx.stroke();

  // Inner subtle bezel
  dctx.strokeStyle = "#2e2a26";
  dctx.lineWidth = 1;
  dctx.beginPath();
  dctx.roundRect(16, 16, w - 32, h - 32, 14);
  dctx.stroke();

  // 4 corner screws
  for (const [sx, sy] of [[24, 24], [w - 24, 24], [24, h - 24], [w - 24, h - 24]]) {
    dctx.fillStyle = "#524c44";
    dctx.beginPath();
    dctx.arc(sx, sy, 5.5, 0, Math.PI * 2);
    dctx.fill();
    dctx.strokeStyle = "#191715";
    dctx.lineWidth = 1.4;
    dctx.beginPath();
    dctx.moveTo(sx - 3, sy - 2);
    dctx.lineTo(sx + 3, sy + 2);
    dctx.stroke();
  }

  // Archival paper cassette label strip
  dctx.fillStyle = "#f7f3e8";
  dctx.beginPath();
  dctx.roundRect(42, 28, w - 84, 72, 10);
  dctx.fill();
  // Accent stripe along bottom of label
  dctx.fillStyle = "#3f35e8";
  dctx.fillRect(42, 88, w - 84, 7);

  // Label typography
  dctx.fillStyle = "#57534e";
  dctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
  dctx.textAlign = "left";
  dctx.fillText(state.tapeLabel.toUpperCase(), 58, 49);

  dctx.fillStyle = "#191816";
  dctx.font = '700 20px Georgia, "Times New Roman", serif';
  dctx.fillText(state.tapeTitle.slice(0, 40), 58, 76);

  // Counter readout on label right
  dctx.fillStyle = "#191816";
  dctx.font = "700 18px ui-monospace, SFMono-Regular, Menlo, monospace";
  dctx.textAlign = "right";
  dctx.fillText(`${formatTimecode(posSec)} / ${formatTimecode(state.durationSec)}`, w - 58, 74);

  // LED Mode badge
  const ledColors = {
    STANDBY: "#857e74",
    PLAY: "#22c55e",
    REC: "#ef4444",
    SYNTH: "#8cb4ff",
    VAD: "#f59e0b",
    ASR: "#6366f1",
  };
  const ledColor = ledColors[state.ledMode] || "#857e74";
  dctx.fillStyle = ledColor;
  dctx.beginPath();
  dctx.arc(w - 134, 44, 4.5, 0, Math.PI * 2);
  dctx.fill();
  dctx.fillStyle = "#57534e";
  dctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  dctx.textAlign = "left";
  dctx.fillText(state.ledMode, w - 124, 48);

  // Left Analog VU Meter + Right Silero VAD Speech Meter
  drawAnalogMeter(dctx, 42, 122, 126, 86, "AUDIO VU", state.vuNeedle, "#c83e2b");
  drawAnalogMeter(dctx, w - 168, 122, 126, 86, "SILERO VAD", state.vadNeedle, "#3f35e8");

  // Smoked glass cassette window (center)
  const winX = 186;
  const winY = 114;
  const winW = w - 372;
  const winH = 122;
  dctx.fillStyle = "#141311";
  dctx.beginPath();
  dctx.roundRect(winX, winY, winW, winH, 14);
  dctx.fill();
  dctx.strokeStyle = "#48423a";
  dctx.lineWidth = 2;
  dctx.stroke();

  // Clip inside tape window
  dctx.save();
  dctx.beginPath();
  dctx.roundRect(winX + 2, winY + 2, winW - 4, winH - 4, 12);
  dctx.clip();

  // Tape spools with conservation-of-area radii
  const { left: rL, right: rR } = computeSpoolRadii(progress, 20, 48);
  const leftCx = winX + 86;
  const rightCx = winX + winW - 86;
  const reelCy = winY + 61;

  // Magnetic tape path stretching across lower window
  dctx.strokeStyle = "#5c4334";
  dctx.lineWidth = 2.5;
  dctx.beginPath();
  dctx.moveTo(leftCx - rL * 0.35, reelCy + rL * 0.92);
  dctx.lineTo(rightCx + rR * 0.35, reelCy + rR * 0.92);
  dctx.stroke();

  drawSpool(dctx, leftCx, reelCy, rL, state.reelAngle);
  drawSpool(dctx, rightCx, reelCy, rR, state.reelAngle * 1.05);

  // Center viewing bridge + scale ticks
  dctx.fillStyle = "rgba(255,255,255,0.08)";
  dctx.fillRect(winX + winW / 2 - 28, winY + 46, 56, 30);
  dctx.fillStyle = "#a8a096";
  dctx.font = "600 9px ui-monospace, SFMono-Regular, Menlo, monospace";
  dctx.textAlign = "center";
  dctx.fillText(state.vadSegments.length ? `${state.vadSegments.length} SEG` : "16 KHZ", winX + winW / 2, winY + 64);

  // Subtle smoked glass sheen
  const sheen = dctx.createLinearGradient(winX, winY, winX, winY + 40);
  sheen.addColorStop(0, "rgba(255,255,255,0.08)");
  sheen.addColorStop(1, "rgba(255,255,255,0)");
  dctx.fillStyle = sheen;
  dctx.fillRect(winX, winY, winW, 40);
  dctx.restore();

  // Bottom magnetic head trapezoid housing
  dctx.fillStyle = "#2b2824";
  dctx.strokeStyle = "#48423a";
  dctx.lineWidth = 1.5;
  dctx.beginPath();
  dctx.moveTo(190, h - 18);
  dctx.lineTo(222, h - 64);
  dctx.lineTo(w - 222, h - 64);
  dctx.lineTo(w - 190, h - 18);
  dctx.closePath();
  dctx.fill();
  dctx.stroke();

  // Capstan holes & bottom label
  for (const hx of [268, w / 2, w - 268]) {
    dctx.fillStyle = "#141311";
    dctx.beginPath();
    dctx.arc(hx, h - 38, 7, 0, Math.PI * 2);
    dctx.fill();
  }
  dctx.fillStyle = "#a8a096";
  dctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  dctx.textAlign = "center";
  dctx.fillText("LOCAL VOICE DECK · SILERO VAD + MOONSHINE + KOKORO", w / 2, h - 49);

  if (state.playing || state.recording) {
    drawRibbon();
  }
  rafId = requestAnimationFrame(drawDeckCanvas);
}

function drawRibbon() {
  const { w, h } = syncCanvasDpr(ribbonCanvas, 720, 92);
  rctx.clearRect(0, 0, w, h);

  // Background
  rctx.fillStyle = "#191816";
  rctx.beginPath();
  rctx.roundRect(0, 0, w, h, 10);
  rctx.fill();

  // Silero VAD speech segment bands
  if (state.durationSec > 0 && state.vadSegments.length) {
    for (const seg of state.vadSegments) {
      const x0 = (seg.start / state.durationSec) * w;
      const x1 = (seg.end / state.durationSec) * w;
      rctx.fillStyle = "rgba(99, 102, 241, 0.34)";
      rctx.fillRect(x0, 0, Math.max(2, x1 - x0), h);
      rctx.fillStyle = "#8cb4ff";
      rctx.fillRect(x0, 0, Math.max(2, x1 - x0), 3);
    }
  }

  // Waveform bars
  const n = state.peaks.length;
  const barW = w / n;
  for (let i = 0; i < n; i++) {
    const amp = state.peaks[i];
    const bh = Math.max(3, amp * (h - 24));
    const x = i * barW;
    const tSec = ((i + 0.5) / n) * state.durationSec;
    const inSpeech = state.vadSegments.some((s) => tSec >= s.start && tSec <= s.end);
    rctx.fillStyle = inSpeech ? "#a6c6ff" : "#6e685f";
    rctx.fillRect(x + 1, (h - bh) / 2, Math.max(1.5, barW - 2), bh);
  }

  // Playhead needle
  if (state.durationSec > 0) {
    const px = (currentPlayheadSec() / state.durationSec) * w;
    rctx.strokeStyle = "#f2c464";
    rctx.lineWidth = 2;
    rctx.beginPath();
    rctx.moveTo(px, 0);
    rctx.lineTo(px, h);
    rctx.stroke();
  }
}

// Scrub ribbon on pointer click
ribbonCanvas.addEventListener("pointerdown", (e) => {
  if (!state.durationSec) return;
  const r = ribbonCanvas.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
  const targetSec = frac * state.durationSec;
  if (state.playing) startPlayback(targetSec);
  else {
    state.playOffsetSec = targetSec;
    drawRibbon();
  }
});

// Transport & button bindings
$("playBtn").addEventListener("click", () => {
  if (state.playing) stopPlayback(false);
  else startPlayback(state.playOffsetSec);
});
$("stopBtn").addEventListener("click", () => {
  if (state.recording) toggleMicRecording();
  else stopPlayback(true);
});
$("rewBtn").addEventListener("click", () => {
  const wasPlaying = state.playing;
  stopPlayback(true);
  drawRibbon();
  if (wasPlaying) startPlayback(0);
});
$("recBtn").addEventListener("click", toggleMicRecording);
$("synthTapeBtn").addEventListener("click", () => synthesizePresetTape(state.activePreset, true));
$("runPipelineBtn").addEventListener("click", runVadAndTranscribe);
$("speakBackBtn").addEventListener("click", speakBackTranscript);

$("speedSelect").addEventListener("change", () => {
  state.playbackRate = Number($("speedSelect").value) || 1.0;
  if (state.playing) startPlayback(currentPlayheadSec());
});

$("presetRow").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-preset]");
  if (btn) synthesizePresetTape(btn.dataset.preset, true);
});

$("uploadBtn").addEventListener("click", () => $("audioFile").click());
$("audioFile").addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) handleFileUpload(file);
  e.target.value = "";
});

$("downloadWavBtn").addEventListener("click", () => {
  if (!state.wavUrl) return;
  const a = document.createElement("a");
  a.href = state.wavUrl;
  a.download = `${state.tapeTitle.toLowerCase().replace(/[^a-z0-9]+/g, "-")}.wav`;
  a.click();
});

$("transcriptList").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-jump]");
  if (!btn) return;
  const t = Number(btn.dataset.jump) || 0;
  startPlayback(t);
});
$("transcriptList").addEventListener("input", (e) => {
  const el = e.target.closest(".memo-text");
  if (!el) return;
  const idx = Number(el.dataset.idx);
  if (state.transcripts[idx]) state.transcripts[idx].text = el.textContent || "";
});

$("copyMdBtn").addEventListener("click", async () => {
  const md = formatTranscriptMarkdown(state.tapeTitle, state.transcripts, {
    durationSec: state.durationSec,
    speechRatio: state.speechRatio,
  });
  try {
    await navigator.clipboard.writeText(md);
    setStatus("Copied Markdown transcript to clipboard.");
  } catch (err) {
    setStatus(`Clipboard copy failed: ${err.message}`, true);
  }
});

$("downloadMdBtn").addEventListener("click", () => {
  const md = formatTranscriptMarkdown(state.tapeTitle, state.transcripts, {
    durationSec: state.durationSec,
    speechRatio: state.speechRatio,
  });
  const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${state.tapeTitle.toLowerCase().replace(/[^a-z0-9]+/g, "-")}.md`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

function announceReadiness() {
  updateControls();
  if (state.vadReady && state.asrReady && state.ttsReady) {
    setStatus("All 3 audio workers ready — click “Synth Demo Tape” or record your mic!");
  } else {
    const readyList = [
      state.vadReady && "Silero VAD",
      state.asrReady && "Moonshine Base",
      state.ttsReady && "Kokoro 82M",
    ].filter(Boolean);
    if (readyList.length) {
      setStatus(`Ready: ${readyList.join(" · ")}. Load the remaining stage(s) above to run the full tape loop.`);
    }
  }
}

// Mount all 3 shared auto-init loaders (zero duplicate weights!)
createModelLoader({
  mount: $("vad-loader"),
  model: {
    modelId: "onnx-community/silero-vad",
    runtime: "onnxruntime-web",
    dtype: "fp32",
    sizeMB: 2.2,
    requiresWebGPU: false,
  },
  load: (onProgress) => vadEngine.load(onProgress).then(() => vadEngine),
  onReady: () => {
    state.vadReady = true;
    announceReadiness();
  },
});

createModelLoader({
  mount: $("asr-loader"),
  model: {
    modelId: "onnx-community/moonshine-base-ONNX",
    runtime: "transformers.js",
    dtype: "q8",
    sizeMB: 68,
    requiresWebGPU: false,
  },
  load: (onProgress) => asrEngine.load(onProgress).then(() => asrEngine),
  onReady: () => {
    state.asrReady = true;
    announceReadiness();
  },
});

createModelLoader({
  mount: $("tts-loader"),
  model: {
    modelId: "onnx-community/Kokoro-82M-v1.0-ONNX",
    runtime: "transformers.js",
    dtype: "q8",
    sizeMB: 92,
    requiresWebGPU: false,
  },
  load: (onProgress) => ttsEngine.load(onProgress).then(() => ttsEngine),
  onReady: () => {
    state.ttsReady = true;
    announceReadiness();
  },
});

renderMetrics();
renderTranscriptCard();
drawRibbon();
rafId = requestAnimationFrame(drawDeckCanvas);

window.addEventListener("pagehide", () => {
  if (rafId) cancelAnimationFrame(rafId);
  stopPlayback(false);
  micStream?.getTracks().forEach((t) => t.stop());
  if (state.wavUrl) URL.revokeObjectURL(state.wavUrl);
  try { vadEngine.worker?.terminate?.(); } catch {}
  try { asrEngine.worker?.terminate?.(); } catch {}
  try { ttsEngine.worker?.terminate?.(); } catch {}
});
