// Interactive controller for /showcases/voice-deck/ (Studio Voiceover Script Booth & Cassette Deck).
// Chains three real on-device models in isolated Web Workers (sharing existing local workers
// and Cache Storage — zero duplicate downloads, zero bundled audio files):
//   1. Silero VAD v5 (~2.2 MB, onnxruntime-web WASM) — neural speech segmentation
//   2. Moonshine Base (~68 MB, transformers.js q8 WASM/WebGPU) — fast speech-to-text
//   3. Kokoro 82M (~92 MB, kokoro-js q8 WASM/WebGPU) — voiceover casting & script synthesis

import { createModelLoader, createModelPack } from "../../lib/model-loader.js";
import { hydrateShowCode } from "../../lib/show-code.js";
import { VadEngine } from "../../models/silero-vad/vad.js";
import { decodeToMono16k, MoonshineEngine } from "../../models/moonshine-asr/moonshine.js";
import { KokoroEngine } from "../../models/kokoro-text-to-speech/kokoro.js";
import {
  ASR_MODEL_ID,
  ASR_SIZE_MB,
  CASTING_VOICES,
  computeSpoolRadii,
  computeWaveformPeaks,
  concatPcmWithPause,
  encodeMonoWav,
  formatTimecode,
  formatTranscriptMarkdown,
  parseScreenplayLines,
  resampleLinear,
  sliceVadSegments,
  TAPE_PRESETS,
  TARGET_ASR_RATE,
  TONE_PRESETS,
  TOTAL_DECK_SIZE_MB,
  TTS_MODEL_ID,
  TTS_SIZE_MB,
  VAD_MODEL_ID,
  VAD_SIZE_MB,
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
  packing: false,
  packPercent: null,
  pendingAction: null,
  busy: false,
  activePreset: "design",
  selectedVoice: CASTING_VOICES[0].id,
  selectedTone: TONE_PRESETS[0].id,
  playbackRate: 1.0,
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
let packBar = null;
let vadLoader = null;
let asrLoader = null;
let ttsLoader = null;

const reduceMotion = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "textContent") node.textContent = String(v);
    else if (k === "value") node.value = String(v);
    else if (k === "disabled") node.disabled = Boolean(v);
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const child of children) {
    if (child == null) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

function readThemePalette() {
  const cs = getComputedStyle(document.documentElement);
  return {
    bg: cs.getPropertyValue("--bg-raised").trim() || "rgb(255 255 255)",
    bgSecondary: cs.getPropertyValue("--bg-secondary").trim() || "rgb(242 239 232)",
    text: cs.getPropertyValue("--color").trim() || "rgb(25 24 22)",
    muted: cs.getPropertyValue("--muted").trim() || "rgb(87 83 78)",
    border: cs.getPropertyValue("--border").trim() || "rgb(226 221 211)",
    borderStrong: cs.getPropertyValue("--border-strong").trim() || "rgb(133 126 116)",
    accent: cs.getPropertyValue("--accent").trim() || "rgb(63 53 232)",
    accentHover: cs.getPropertyValue("--accent-hover").trim() || "rgb(140 180 255)",
    good: cs.getPropertyValue("--good").trim() || "rgb(21 108 50)",
    warn: cs.getPropertyValue("--warn").trim() || "rgb(138 90 0)",
    bad: cs.getPropertyValue("--bad").trim() || "rgb(180 35 24)",
  };
}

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

function setStatus(msg, isErr = false) {
  const statusEl = $("deckStatus");
  if (!statusEl) return;
  statusEl.textContent = msg;
  statusEl.className = isErr ? "status err" : "status";
}

function getToneConfig() {
  return TONE_PRESETS.find((t) => t.id === state.selectedTone) || TONE_PRESETS[0];
}

function populateCastingControls() {
  const voiceSel = $("voiceSelect");
  if (voiceSel) {
    voiceSel.replaceChildren(
      ...CASTING_VOICES.map((v) => el("option", { value: v.id, textContent: v.label })),
    );
    voiceSel.value = state.selectedVoice;
  }

  const toneSel = $("toneSelect");
  if (toneSel) {
    toneSel.replaceChildren(
      ...TONE_PRESETS.map((t) => el("option", { value: t.id, textContent: t.label })),
    );
    toneSel.value = state.selectedTone;
  }
}

function mergeLoadedVoices(voices) {
  const voiceSel = $("voiceSelect");
  if (!voiceSel || !Array.isArray(voices) || voices.length === 0) return;
  const knownIds = new Set(CASTING_VOICES.map((v) => v.id));
  const extra = voices.filter((v) => v?.id && !knownIds.has(v.id));
  const opts = [
    ...CASTING_VOICES.map((v) => el("option", { value: v.id, textContent: v.label })),
    ...extra.map((v) =>
      el("option", {
        value: v.id,
        textContent: v.name ? `${v.name} (${v.id})` : v.id,
      })
    ),
  ];
  voiceSel.replaceChildren(...opts);
  if ([...voiceSel.options].some((o) => o.value === state.selectedVoice)) {
    voiceSel.value = state.selectedVoice;
  }
}

function syncScreenplayFromPreset(presetKey) {
  const preset = TAPE_PRESETS[presetKey] || TAPE_PRESETS.design;
  state.activePreset = preset.id;
  state.tapeTitle = preset.title;
  state.tapeLabel = preset.label;
  state.selectedVoice = preset.voice;
  const voiceSel = $("voiceSelect");
  if (voiceSel && [...voiceSel.options].some((o) => o.value === preset.voice)) {
    voiceSel.value = preset.voice;
  }
  const scriptArea = $("scriptDraftArea");
  if (scriptArea) {
    scriptArea.value = preset.utterances.join("\n");
  }
  const titleEl = $("screenplayTitle");
  if (titleEl) {
    titleEl.textContent = preset.title;
  }
}

function updateControls() {
  const hasTape = Boolean(state.pcm16k && state.pcm16k.length > 0);
  const allReady = state.vadReady && state.asrReady && state.ttsReady;
  const vadAsrReady = state.vadReady && state.asrReady;
  const readyCount = [state.vadReady, state.asrReady, state.ttsReady].filter(Boolean).length;
  const scriptLines = parseScreenplayLines($("scriptDraftArea")?.value);
  const hasScriptOrTranscript = scriptLines.length > 0 || state.transcripts.length > 0;

  $("playBtn").disabled = !hasTape || state.recording;
  $("stopBtn").disabled = !state.playing && !state.recording;
  $("rewBtn").disabled = !hasTape || state.recording;
  $("downloadWavBtn").disabled = !hasTape;

  // Never leave primary voiceover CTAs disabled on fresh visit when a script is ready.
  $("synthTapeBtn").disabled = state.busy || state.recording || state.packing;
  if (state.packing) {
    $("synthTapeBtn").textContent = state.packPercent != null
      ? `Loading AI… (${state.packPercent}%)`
      : "Loading Audio Models…";
  } else if (allReady) {
    $("synthTapeBtn").textContent = "Generate Voiceover Tape";
  } else {
    $("synthTapeBtn").textContent = `Enable AI & Generate (~${TOTAL_DECK_SIZE_MB} MB)`;
  }

  $("speakBackBtn").disabled = !hasScriptOrTranscript || state.busy || state.recording ||
    state.packing;
  $("speakBackBtn").textContent = state.ttsReady
    ? "Read Script Aloud"
    : `Enable AI & Speak (~${TTS_SIZE_MB} MB)`;

  $("runPipelineBtn").disabled = !hasTape || state.busy || state.recording || state.packing;
  $("runPipelineBtn").textContent = vadAsrReady
    ? "Re-transcribe"
    : `Enable AI & Transcribe (~${Math.round(VAD_SIZE_MB + ASR_SIZE_MB)} MB)`;

  $("copyMdBtn").disabled = state.transcripts.length === 0;
  $("downloadMdBtn").disabled = state.transcripts.length === 0;
  $("playBtn").textContent = state.playing ? "Pause" : "Play";
  $("playBtn").setAttribute("aria-pressed", String(state.playing));
  $("recBtn").textContent = state.recording ? "Stop Rec" : "Record Mic";
  $("recBtn").setAttribute("aria-pressed", String(state.recording));
  $("recBtn").classList.toggle("is-recording", state.recording);

  const speedOut = $("speedOut");
  if (speedOut) speedOut.textContent = `${state.playbackRate.toFixed(2)}×`;

  for (const btn of $("presetRow").querySelectorAll("button[data-preset]")) {
    btn.disabled = state.busy || state.recording || state.packing;
    btn.setAttribute("aria-pressed", String(btn.dataset.preset === state.activePreset));
  }

  const beacon = $("boothBeacon");
  const beaconText = $("boothBeaconText");
  if (beacon && beaconText) {
    if (state.recording) {
      beacon.dataset.state = "recording";
      beaconText.textContent = "Recording Mic";
    } else if (state.busy || state.packing) {
      beacon.dataset.state = "busy";
      beaconText.textContent = state.packing ? "Loading AI" : state.ledMode;
    } else if (readyCount > 0) {
      beacon.dataset.state = "ready";
      beaconText.textContent = allReady ? "3/3 Ready" : `${readyCount}/3 Ready`;
    } else {
      beacon.dataset.state = "idle";
      beaconText.textContent = "Booth Ready";
    }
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
  if (!list) return;
  if (!state.transcripts.length) {
    list.replaceChildren(
      el("p", {
        class: "muted",
        textContent:
          "Click Enable AI & Generate above, record your mic, or upload audio to produce timestamped booth takes and editable transcript cues.",
      }),
    );
    return;
  }

  const cards = state.transcripts.map((entry) => {
    const jumpBtn = el("button", {
      type: "button",
      class: "time-jump",
      "data-jump": entry.start.toFixed(3),
      "aria-label": `Jump tape to ${formatTimecode(entry.start)}`,
      textContent: `▶ ${formatTimecode(entry.start)} – ${formatTimecode(entry.end)}`,
    });
    const meta = el("span", {
      class: "memo-meta",
      textContent: `Cue #${entry.index} · ${entry.ms} ms · ${entry.tokens ?? "—"} tok`,
    });
    const textNode = el("p", {
      class: "memo-text",
      contenteditable: "true",
      "data-idx": String(entry.index - 1),
      "aria-label": `Editable transcript for segment ${entry.index}`,
      textContent: entry.text,
    });
    return el(
      "article",
      { class: "memo-entry" },
      el("div", { class: "memo-entry-head" }, jumpBtn, meta),
      textNode,
    );
  });
  list.replaceChildren(...cards);
}

export async function runVadAndTranscribe() {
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

    let slices = sliceVadSegments(state.pcm16k, state.vadSegments, {
      padSec: 0.14,
      mergeGapSec: 0.25,
    });
    if (!slices.length && state.pcm16k.length > 0) {
      slices = [{
        index: 1,
        start: 0,
        end: state.durationSec,
        durationSec: state.durationSec,
        pcm: state.pcm16k,
      }];
    }

    state.ledMode = "ASR";
    setStatus(
      `Stage 2 · Moonshine Base transcribing ${slices.length} VAD speech segment${
        slices.length === 1 ? "" : "s"
      }…`,
    );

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
    state.timings.asrRtf = totalSpeechSec > 0
      ? (totalAsrMs / 1000 / totalSpeechSec).toFixed(2)
      : "—";
    renderTranscriptCard();
    renderMetrics();
    const silencePct = Math.max(0, Math.round((1 - (state.speechRatio || 0)) * 100));
    setStatus(
      `Done · Silero VAD found ${slices.length} cue${
        slices.length === 1 ? "" : "s"
      } (${vadRes.ms} ms, ${silencePct}% silence skipped) → Moonshine Base transcribed in ${totalAsrMs} ms.`,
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
  const preset = TAPE_PRESETS[presetKey] || TAPE_PRESETS.design;
  if (!state.ttsReady || state.busy) return;
  state.activePreset = preset.id;
  const lines = parseScreenplayLines($("scriptDraftArea")?.value);
  const utterances = lines.length > 0 ? lines : preset.utterances;
  const tone = getToneConfig();
  const voice = state.selectedVoice || preset.voice;
  const speed = state.playbackRate || tone.speed || 1.0;

  state.busy = true;
  state.ledMode = "SYNTH";
  updateControls();
  setStatus(
    `Synthesizing “${preset.title}” on-device via Kokoro 82M (${voice}, ${speed.toFixed(2)}×)…`,
  );

  try {
    const t0 = performance.now();
    const chunks = [];
    let rate = 24000;
    for (let i = 0; i < utterances.length; i++) {
      setStatus(`Kokoro 82M voicing cue ${i + 1}/${utterances.length}…`);
      const out = await ttsEngine.speak(utterances[i], voice, speed);
      rate = out.rate || 24000;
      chunks.push(out.pcm instanceof Float32Array ? out.pcm : new Float32Array(out.pcm));
    }
    const ttsMs = Math.round(performance.now() - t0);
    state.timings.ttsMs = ttsMs;
    const full24k = concatPcmWithPause(chunks, rate, tone.pauseSec ?? preset.pauseSec, 0.35);
    const pcm16k = resampleLinear(full24k, rate, TARGET_ASR_RATE);
    loadTapeAudio({
      playPcm: full24k,
      playRate: rate,
      pcm16k,
      title: preset.title,
      label: `${preset.label} · ${voice}`,
    });
    state.busy = false;
    state.ledMode = "STANDBY";
    updateControls();

    if (autoTranscribe && state.vadReady && state.asrReady) {
      await runVadAndTranscribe();
    } else {
      setStatus(`Synthesized ${state.durationSec.toFixed(2)} s voiceover take in ${ttsMs} ms.`);
    }
  } catch (err) {
    state.busy = false;
    state.ledMode = "STANDBY";
    updateControls();
    setStatus(`Kokoro synthesis error: ${err.message}`, true);
  }
}

async function speakBackTranscript() {
  if (!state.ttsReady || state.busy) return;
  const scriptLines = parseScreenplayLines($("scriptDraftArea")?.value);
  const transcriptText = state.transcripts.map((t) => t.text.trim()).filter(Boolean).join(" ");
  const fullText = transcriptText || scriptLines.join(" ");
  if (!fullText) return;

  const voice = state.selectedVoice || "af_heart";
  const speed = state.playbackRate || 1.0;

  state.busy = true;
  state.ledMode = "SYNTH";
  updateControls();
  setStatus(`Kokoro 82M generating studio voiceover (${voice} · ${speed.toFixed(2)}×)…`);
  try {
    const out = await ttsEngine.speak(fullText, voice, speed);
    state.timings.ttsMs = out.ms;
    const pcm = out.pcm instanceof Float32Array ? out.pcm : new Float32Array(out.pcm);
    const rate = out.rate || 24000;
    const pcm16k = resampleLinear(pcm, rate, TARGET_ASR_RATE);
    loadTapeAudio({
      playPcm: pcm,
      playRate: rate,
      pcm16k,
      title: `${state.tapeTitle} (Voiceover)`,
      label: `Side B · ${voice}`,
    });
    renderMetrics();
    startPlayback(0);
    setStatus(
      `Generated ${out.durSec.toFixed(2)} s voiceover in ${out.ms} ms — playing back in booth.`,
    );
  } catch (err) {
    setStatus(`Voiceover synthesis error: ${err.message}`, true);
  } finally {
    state.busy = false;
    updateControls();
  }
}

async function ensureModelsAndRun(action) {
  if (action === "generate") {
    if (state.vadReady && state.asrReady && state.ttsReady) {
      await synthesizePresetTape(state.activePreset, true);
      return;
    }
    if (!packBar?.triggerPrimaryAction) return;
    state.pendingAction = "generate";
    setStatus(`Downloading & initialising voiceover models (~${TOTAL_DECK_SIZE_MB} MB) locally…`);
    updateControls();
    await packBar.triggerPrimaryAction();
    return;
  }

  if (action === "speak") {
    if (state.ttsReady) {
      await speakBackTranscript();
      return;
    }
    state.pendingAction = "speak";
    setStatus(`Downloading & initialising Kokoro 82M TTS (~${TTS_SIZE_MB} MB) locally…`);
    updateControls();
    await ttsLoader?.triggerPrimaryAction?.();
    return;
  }

  if (action === "transcribe") {
    if (state.vadReady && state.asrReady) {
      await runVadAndTranscribe();
      return;
    }
    state.pendingAction = "transcribe";
    setStatus(
      `Downloading & initialising Silero VAD + Moonshine Base (~${
        Math.round(VAD_SIZE_MB + ASR_SIZE_MB)
      } MB)…`,
    );
    updateControls();
    if (!state.vadReady) await vadLoader?.triggerPrimaryAction?.();
    if (!state.asrReady) await asrLoader?.triggerPrimaryAction?.();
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
          title: `Mic Take · ${
            new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
          }`,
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
    else {setStatus(
        `Loaded ${
          state.durationSec.toFixed(2)
        } s from ${file.name} — click Enable AI & Transcribe.`,
      );}
  } catch (err) {
    setStatus(`Audio file error: ${err.message}`, true);
  }
}

// ---------- High-DPI Cassette Deck Canvas Renderer (Design System Tokens Only) ----------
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

function drawAnalogMeter(ctx, x, y, w, h, title, level, accentColor, pal) {
  ctx.save();
  ctx.fillStyle = pal.bgSecondary;
  ctx.strokeStyle = pal.borderStrong;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, 8);
  ctx.fill();
  ctx.stroke();

  const cx = x + w / 2;
  const cy = y + h + 6;
  const arcR = h * 0.88;
  ctx.beginPath();
  ctx.arc(cx, cy, arcR, Math.PI * 1.24, Math.PI * 1.76);
  ctx.strokeStyle = pal.muted;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(cx, cy, arcR, Math.PI * 1.62, Math.PI * 1.76);
  ctx.strokeStyle = pal.bad;
  ctx.lineWidth = 2.5;
  ctx.stroke();

  for (let i = 0; i <= 6; i++) {
    const a = Math.PI * (1.24 + (i / 6) * 0.52);
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(a) * (arcR - 5), cy + Math.sin(a) * (arcR - 5));
    ctx.lineTo(cx + Math.cos(a) * (arcR + 2), cy + Math.sin(a) * (arcR + 2));
    ctx.strokeStyle = i >= 5 ? pal.bad : pal.muted;
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }

  const clamped = Math.max(0, Math.min(1, level));
  const needleAngle = Math.PI * (1.24 + clamped * 0.52);
  ctx.beginPath();
  ctx.moveTo(cx, cy - 4);
  ctx.lineTo(cx + Math.cos(needleAngle) * (arcR - 3), cy + Math.sin(needleAngle) * (arcR - 3));
  ctx.strokeStyle = accentColor;
  ctx.lineWidth = 2;
  ctx.lineCap = "round";
  ctx.stroke();

  ctx.fillStyle = pal.text;
  ctx.beginPath();
  ctx.arc(cx, y + h - 3, 5, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = pal.muted;
  ctx.font = "600 9px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText(title, cx, y + 14);
  ctx.restore();
}

function drawSpool(ctx, cx, cy, packR, angle) {
  ctx.save();
  ctx.fillStyle = "rgb(43 31 24)";
  ctx.beginPath();
  ctx.arc(cx, cy, packR, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "rgb(74 55 44)";
  ctx.lineWidth = 1;
  for (let r = 21; r < packR - 2; r += 5) {
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
  }

  ctx.fillStyle = "rgb(242 238 230)";
  ctx.beginPath();
  ctx.arc(cx, cy, 17, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "rgb(155 147 135)";
  ctx.lineWidth = 1.2;
  ctx.stroke();

  ctx.fillStyle = "rgb(23 21 19)";
  ctx.beginPath();
  ctx.arc(cx, cy, 10.5, 0, Math.PI * 2);
  ctx.fill();

  ctx.translate(cx, cy);
  ctx.rotate(angle);
  ctx.fillStyle = "rgb(242 238 230)";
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
  const pal = readThemePalette();
  const posSec = currentPlayheadSec();
  const progress = state.durationSec > 0 ? posSec / state.durationSec : 0;

  if ((state.playing || state.recording || state.busy) && !reduceMotion()) {
    const speed = state.playing ? 2.6 * state.playbackRate : state.recording ? 2.2 : 1.4;
    state.reelAngle = (state.reelAngle + dt * speed) % (Math.PI * 2);
  }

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

  let targetVad = 0;
  if (state.vadProbs && state.vadProbs.length) {
    const frameIdx = Math.min(state.vadProbs.length - 1, Math.floor(posSec / state.vadFrameSec));
    targetVad = state.vadProbs[frameIdx] || 0;
  }
  const smooth = reduceMotion() ? 1 : Math.min(1, dt * 14);
  state.vuNeedle += (targetVu - state.vuNeedle) * smooth;
  state.vadNeedle += (targetVad - state.vadNeedle) * smooth;

  dctx.clearRect(0, 0, w, h);
  dctx.fillStyle = "rgb(32 30 28)";
  dctx.beginPath();
  dctx.roundRect(6, 6, w - 12, h - 12, 20);
  dctx.fill();
  dctx.strokeStyle = "rgb(60 55 50)";
  dctx.lineWidth = 2;
  dctx.stroke();

  dctx.strokeStyle = "rgb(46 42 38)";
  dctx.lineWidth = 1;
  dctx.beginPath();
  dctx.roundRect(16, 16, w - 32, h - 32, 14);
  dctx.stroke();

  for (const [sx, sy] of [[24, 24], [w - 24, 24], [24, h - 24], [w - 24, h - 24]]) {
    dctx.fillStyle = "rgb(82 76 68)";
    dctx.beginPath();
    dctx.arc(sx, sy, 5.5, 0, Math.PI * 2);
    dctx.fill();
    dctx.strokeStyle = "rgb(25 23 21)";
    dctx.lineWidth = 1.4;
    dctx.beginPath();
    dctx.moveTo(sx - 3, sy - 2);
    dctx.lineTo(sx + 3, sy + 2);
    dctx.stroke();
  }

  // Archival editorial screenplay label strip on cassette
  dctx.fillStyle = pal.bg;
  dctx.beginPath();
  dctx.roundRect(42, 28, w - 84, 72, 10);
  dctx.fill();
  dctx.fillStyle = pal.accent;
  dctx.fillRect(42, 88, w - 84, 7);

  dctx.fillStyle = pal.muted;
  dctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
  dctx.textAlign = "left";
  dctx.fillText(state.tapeLabel.toUpperCase(), 58, 49);

  dctx.fillStyle = pal.text;
  dctx.font = '700 20px Georgia, "Times New Roman", serif';
  dctx.fillText(state.tapeTitle.slice(0, 40), 58, 76);

  dctx.fillStyle = pal.text;
  dctx.font = "700 18px ui-monospace, SFMono-Regular, Menlo, monospace";
  dctx.textAlign = "right";
  dctx.fillText(`${formatTimecode(posSec)} / ${formatTimecode(state.durationSec)}`, w - 58, 74);

  const ledColors = {
    STANDBY: pal.muted,
    PLAY: pal.good,
    REC: pal.bad,
    SYNTH: pal.accent,
    VAD: pal.warn,
    ASR: pal.accent,
  };
  const ledColor = ledColors[state.ledMode] || pal.muted;
  dctx.fillStyle = ledColor;
  dctx.beginPath();
  dctx.arc(w - 134, 44, 4.5, 0, Math.PI * 2);
  dctx.fill();
  dctx.fillStyle = pal.muted;
  dctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  dctx.textAlign = "left";
  dctx.fillText(state.ledMode, w - 124, 48);

  drawAnalogMeter(dctx, 42, 122, 126, 86, "AUDIO VU", state.vuNeedle, pal.bad, pal);
  drawAnalogMeter(dctx, w - 168, 122, 126, 86, "SILERO VAD", state.vadNeedle, pal.accent, pal);

  const winX = 186;
  const winY = 114;
  const winW = w - 372;
  const winH = 122;
  dctx.fillStyle = "rgb(20 19 17)";
  dctx.beginPath();
  dctx.roundRect(winX, winY, winW, winH, 14);
  dctx.fill();
  dctx.strokeStyle = "rgb(72 66 58)";
  dctx.lineWidth = 2;
  dctx.stroke();

  dctx.save();
  dctx.beginPath();
  dctx.roundRect(winX + 2, winY + 2, winW - 4, winH - 4, 12);
  dctx.clip();

  const { left: rL, right: rR } = computeSpoolRadii(progress, 20, 48);
  const leftCx = winX + 86;
  const rightCx = winX + winW - 86;
  const reelCy = winY + 61;

  dctx.strokeStyle = "rgb(92 67 52)";
  dctx.lineWidth = 2.5;
  dctx.beginPath();
  dctx.moveTo(leftCx - rL * 0.35, reelCy + rL * 0.92);
  dctx.lineTo(rightCx + rR * 0.35, reelCy + rR * 0.92);
  dctx.stroke();

  drawSpool(dctx, leftCx, reelCy, rL, state.reelAngle);
  drawSpool(dctx, rightCx, reelCy, rR, state.reelAngle * 1.05);

  dctx.fillStyle = "rgba(255,255,255,0.08)";
  dctx.fillRect(winX + winW / 2 - 28, winY + 46, 56, 30);
  dctx.fillStyle = "rgb(168 160 150)";
  dctx.font = "600 9px ui-monospace, SFMono-Regular, Menlo, monospace";
  dctx.textAlign = "center";
  dctx.fillText(
    state.vadSegments.length ? `${state.vadSegments.length} SEG` : "16 KHZ",
    winX + winW / 2,
    winY + 64,
  );

  const sheen = dctx.createLinearGradient(winX, winY, winX, winY + 40);
  sheen.addColorStop(0, "rgba(255,255,255,0.08)");
  sheen.addColorStop(1, "rgba(255,255,255,0)");
  dctx.fillStyle = sheen;
  dctx.fillRect(winX, winY, winW, 40);
  dctx.restore();

  dctx.fillStyle = "rgb(43 40 36)";
  dctx.strokeStyle = "rgb(72 66 58)";
  dctx.lineWidth = 1.5;
  dctx.beginPath();
  dctx.moveTo(190, h - 18);
  dctx.lineTo(222, h - 64);
  dctx.lineTo(w - 222, h - 64);
  dctx.lineTo(w - 190, h - 18);
  dctx.closePath();
  dctx.fill();
  dctx.stroke();

  for (const hx of [268, w / 2, w - 268]) {
    dctx.fillStyle = "rgb(20 19 17)";
    dctx.beginPath();
    dctx.arc(hx, h - 38, 7, 0, Math.PI * 2);
    dctx.fill();
  }
  dctx.fillStyle = "rgb(168 160 150)";
  dctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  dctx.textAlign = "center";
  dctx.fillText("VOICEOVER SCRIPT BOOTH · SILERO VAD + MOONSHINE + KOKORO", w / 2, h - 49);

  if (state.playing || state.recording) {
    drawRibbon();
  }
  rafId = requestAnimationFrame(drawDeckCanvas);
}

function drawRibbon() {
  const { w, h } = syncCanvasDpr(ribbonCanvas, 720, 92);
  const pal = readThemePalette();
  rctx.clearRect(0, 0, w, h);

  rctx.fillStyle = "rgb(25 24 22)";
  rctx.beginPath();
  rctx.roundRect(0, 0, w, h, 10);
  rctx.fill();

  if (state.durationSec > 0 && state.vadSegments.length) {
    for (const seg of state.vadSegments) {
      const x0 = (seg.start / state.durationSec) * w;
      const x1 = (seg.end / state.durationSec) * w;
      rctx.fillStyle = "rgba(99, 102, 241, 0.34)";
      rctx.fillRect(x0, 0, Math.max(2, x1 - x0), h);
      rctx.fillStyle = pal.accent;
      rctx.fillRect(x0, 0, Math.max(2, x1 - x0), 3);
    }
  }

  const n = state.peaks.length;
  const barW = w / n;
  for (let i = 0; i < n; i++) {
    const amp = state.peaks[i];
    const bh = Math.max(3, amp * (h - 24));
    const x = i * barW;
    const tSec = ((i + 0.5) / n) * state.durationSec;
    const inSpeech = state.vadSegments.some((s) => tSec >= s.start && tSec <= s.end);
    rctx.fillStyle = inSpeech ? "rgb(166 198 255)" : "rgb(110 104 95)";
    rctx.fillRect(x + 1, (h - bh) / 2, Math.max(1.5, barW - 2), bh);
  }

  if (state.durationSec > 0) {
    const px = (currentPlayheadSec() / state.durationSec) * w;
    rctx.strokeStyle = pal.warn;
    rctx.lineWidth = 2;
    rctx.beginPath();
    rctx.moveTo(px, 0);
    rctx.lineTo(px, h);
    rctx.stroke();
  }
}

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
$("synthTapeBtn").addEventListener("click", () => void ensureModelsAndRun("generate"));
$("runPipelineBtn").addEventListener("click", () => void ensureModelsAndRun("transcribe"));
$("speakBackBtn").addEventListener("click", () => void ensureModelsAndRun("speak"));

$("speedSelect")?.addEventListener("change", () => {
  state.playbackRate = Number($("speedSelect").value) || 1.0;
  updateControls();
  if (state.playing) startPlayback(currentPlayheadSec());
});

$("voiceSelect")?.addEventListener("change", () => {
  state.selectedVoice = $("voiceSelect").value || CASTING_VOICES[0].id;
});

$("toneSelect")?.addEventListener("change", () => {
  state.selectedTone = $("toneSelect").value || TONE_PRESETS[0].id;
  const tone = getToneConfig();
  state.playbackRate = tone.speed;
  const speedSel = $("speedSelect");
  if (speedSel && [...speedSel.options].some((o) => Number(o.value) === tone.speed)) {
    speedSel.value = String(tone.speed);
  }
  updateControls();
});

$("scriptDraftArea")?.addEventListener("input", () => {
  updateControls();
});

$("presetRow").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-preset]");
  if (!btn) return;
  syncScreenplayFromPreset(btn.dataset.preset);
  updateControls();
  if (state.ttsReady) {
    void synthesizePresetTape(btn.dataset.preset, true);
  } else {
    setStatus(
      `Loaded script “${state.tapeTitle}”. Click Enable AI & Generate (~${TOTAL_DECK_SIZE_MB} MB) to voice & transcribe it locally.`,
    );
  }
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
  const node = e.target.closest(".memo-text");
  if (!node) return;
  const idx = Number(node.dataset.idx);
  if (state.transcripts[idx]) state.transcripts[idx].text = node.textContent || "";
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
    if (state.pendingAction === "generate") {
      state.pendingAction = null;
      void synthesizePresetTape(state.activePreset, true);
      return;
    }
    setStatus(
      "All 3 booth models ready — generate voiceover, record mic, or edit the screenplay script.",
    );
  } else {
    const readyList = [
      state.vadReady && "Silero VAD",
      state.asrReady && "Moonshine Base",
      state.ttsReady && "Kokoro 82M",
    ].filter(Boolean);
    if (readyList.length) {
      setStatus(`Ready: ${readyList.join(" · ")}.`);
    }
  }
}

vadLoader = createModelLoader({
  mount: $("vad-loader"),
  group: false,
  label: "Silero VAD v5",
  model: {
    modelId: VAD_MODEL_ID,
    runtime: "onnxruntime-web",
    dtype: "fp32",
    sizeMB: VAD_SIZE_MB,
    requiresWebGPU: false,
  },
  load: (onProgress) => vadEngine.load(onProgress).then(() => vadEngine),
  onReady: () => {
    state.vadReady = true;
    if (state.pendingAction === "transcribe" && state.asrReady && state.pcm16k) {
      state.pendingAction = null;
      void runVadAndTranscribe();
    }
    announceReadiness();
  },
});

asrLoader = createModelLoader({
  mount: $("asr-loader"),
  group: false,
  label: "Moonshine Base ASR",
  model: {
    modelId: ASR_MODEL_ID,
    runtime: "transformers.js",
    dtype: "q8",
    sizeMB: ASR_SIZE_MB,
    requiresWebGPU: false,
  },
  load: (onProgress) => asrEngine.load(onProgress).then(() => asrEngine),
  onReady: () => {
    state.asrReady = true;
    if (state.pendingAction === "transcribe" && state.vadReady && state.pcm16k) {
      state.pendingAction = null;
      void runVadAndTranscribe();
    }
    announceReadiness();
  },
});

ttsLoader = createModelLoader({
  mount: $("tts-loader"),
  group: false,
  label: "Kokoro 82M TTS",
  model: {
    modelId: TTS_MODEL_ID,
    runtime: "transformers.js",
    dtype: "q8",
    sizeMB: TTS_SIZE_MB,
    requiresWebGPU: false,
  },
  load: (onProgress) => ttsEngine.load(onProgress).then(() => ttsEngine),
  onReady: () => {
    state.ttsReady = true;
    mergeLoadedVoices(ttsEngine.voices);
    if (state.pendingAction === "speak") {
      state.pendingAction = null;
      void speakBackTranscript();
    }
    announceReadiness();
  },
});

const packMount = document.querySelector("[data-model-pack]");
if (packMount && typeof createModelPack === "function") {
  packBar = createModelPack({
    mount: packMount,
    loaders: [vadLoader, asrLoader, ttsLoader],
    title: `Voiceover Booth Models (~${TOTAL_DECK_SIZE_MB} MB · CPU WASM)`,
    description:
      "Downloads Silero VAD v5 (2.2 MB), Moonshine Base ASR (68 MB), and Kokoro 82M TTS (92 MB) locally with shared cache storage.",
    tuckIndividual: true,
  });
  let packTeardownSeen = false;
  packBar.subscribe((packSnap) => {
    const wasPacking = state.packing;
    const isBusy = packSnap.state === "busy";
    const progressEl = $("boothProgress");
    state.packPercent = isBusy && Number.isFinite(packSnap.progress?.percent)
      ? Math.round(packSnap.progress.percent)
      : null;
    if (isBusy) {
      const anyTeardown = Boolean(
        packSnap.loaders?.some((l) => l.operation === "releasing" || l.operation === "clearing"),
      );
      if (anyTeardown) packTeardownSeen = true;
      if (!anyTeardown && !state.busy) {
        if (progressEl) {
          progressEl.hidden = false;
          if (state.packPercent != null) {
            progressEl.max = 100;
            progressEl.value = state.packPercent;
          } else {
            progressEl.removeAttribute("value");
          }
        }
        setStatus(
          packSnap.activeStageText ||
            `Loading voiceover booth models (${packSnap.readyCount}/${packSnap.total} ready)…`,
        );
      }
    }
    state.packing = isBusy;
    updateControls();
    if (wasPacking && !state.packing) {
      if (progressEl) {
        progressEl.hidden = true;
        progressEl.value = 0;
      }
      const wasTeardown = packTeardownSeen;
      packTeardownSeen = false;
      if (wasTeardown) {
        state.pendingAction = null;
        return;
      }
      const pending = state.pendingAction;
      state.pendingAction = null;
      queueMicrotask(() => {
        if (state.packing || state.busy) return;
        if (pending === "generate" && state.ttsReady) {
          void synthesizePresetTape(state.activePreset, true);
        } else if (pending === "speak" && state.ttsReady) {
          void speakBackTranscript();
        } else if (pending === "transcribe" && state.vadReady && state.asrReady && state.pcm16k) {
          void runVadAndTranscribe();
        }
      });
    }
  });
}

populateCastingControls();
syncScreenplayFromPreset("design");
updateControls();
renderMetrics();
renderTranscriptCard();
drawRibbon();
rafId = requestAnimationFrame(drawDeckCanvas);

window.addEventListener("pagehide", () => {
  if (rafId) cancelAnimationFrame(rafId);
  stopPlayback(false);
  micStream?.getTracks().forEach((t) => t.stop());
  if (state.wavUrl) URL.revokeObjectURL(state.wavUrl);
  try {
    vadEngine.worker?.terminate?.();
  } catch {}
  try {
    asrEngine.worker?.terminate?.();
  } catch {}
  try {
    ttsEngine.worker?.terminate?.();
  } catch {}
});
