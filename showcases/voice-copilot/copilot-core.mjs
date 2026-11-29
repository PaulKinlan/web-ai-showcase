// Pure, zero-DOM constants, DSP helpers, deterministic slot parsing, stateful workspace
// tool reducer, Chrome Built-in AI schema/prompt helpers, and OWASP-safe exports for
// Voice Copilot (/showcases/voice-copilot/, standalone PWA: copilot.webai.show).
//
// Zero DOM access and zero CDN pins so Node unit tests import every helper directly.

export const SILERO_MODEL_ID = "onnx-community/silero-vad";
export const SILERO_UPSTREAM_MODEL = "snakers4/silero-vad";
export const SILERO_RUNTIME = "onnxruntime-web";
export const SILERO_DTYPE = "fp32";
export const SILERO_SIZE_MB = 2.24;
export const SILERO_LICENSE = "MIT";

export const SMART_TURN_MODEL_ID = "onnx-community/smart-turn-v3-ONNX";
export const SMART_TURN_UPSTREAM_MODEL = "pipecat-ai/smart-turn-v3";
export const SMART_TURN_RUNTIME = "onnxruntime-web";
export const SMART_TURN_DTYPE = "q8";
export const SMART_TURN_SIZE_MB = 8.6;
export const SMART_TURN_LICENSE = "BSD-2-Clause";

export const MOONSHINE_MODEL_ID = "onnx-community/moonshine-tiny-ONNX";
export const MOONSHINE_UPSTREAM_MODEL = "UsefulSensors/moonshine-tiny";
export const MOONSHINE_RUNTIME = "transformers.js";
export const MOONSHINE_DTYPE = "q8";
export const MOONSHINE_SIZE_MB = 28.2;
export const MOONSHINE_LICENSE = "MIT";

export const DEBERTA_MODEL_ID = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33";
export const DEBERTA_UPSTREAM_MODEL = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33";
export const DEBERTA_RUNTIME = "transformers.js";
export const DEBERTA_DTYPE = "q8";
export const DEBERTA_SIZE_MB = 95.9;
export const DEBERTA_LICENSE = "MIT";

export const KITTEN_MODEL_ID = "KittenML/kitten-tts-nano-0.8-int8";
export const KITTEN_UPSTREAM_MODEL = "KittenML/kitten-tts-nano-0.8-int8";
export const KITTEN_RUNTIME = "onnxruntime-web";
export const KITTEN_DTYPE = "int8";
export const KITTEN_SIZE_MB = 27.65;
export const KITTEN_LICENSE = "Apache-2.0";

export const TOTAL_PACK_SIZE_MB = Math.round(
  (SILERO_SIZE_MB + SMART_TURN_SIZE_MB + MOONSHINE_SIZE_MB + DEBERTA_SIZE_MB + KITTEN_SIZE_MB) *
    10,
) / 10;

export const SPEECH_SAMPLE_RATE = 16000;
export const TTS_SAMPLE_RATE = 24000;
export const VAD_FRAME_SAMPLES = 512;
export const DEFAULT_VAD_THRESHOLD = 0.5;
export const DEFAULT_TURN_THRESHOLD = 0.5;
export const DEFAULT_BARGE_IN_THRESHOLD = 0.62;
export const MAX_UPLOAD_BYTES = 80 * 1024 * 1024;

export const KITTEN_VOICES = Object.freeze([
  Object.freeze({
    alias: "Bella",
    key: "expr-voice-2-f",
    gender: "Female",
    tone: "Warm assistant",
  }),
  Object.freeze({
    alias: "Jasper",
    key: "expr-voice-2-m",
    gender: "Male",
    tone: "Clear studio host",
  }),
  Object.freeze({
    alias: "Luna",
    key: "expr-voice-3-f",
    gender: "Female",
    tone: "Bright nimble guide",
  }),
  Object.freeze({
    alias: "Bruno",
    key: "expr-voice-3-m",
    gender: "Male",
    tone: "Grounded baritone",
  }),
  Object.freeze({
    alias: "Rosie",
    key: "expr-voice-4-f",
    gender: "Female",
    tone: "Conversational copilot",
  }),
  Object.freeze({ alias: "Hugo", key: "expr-voice-4-m", gender: "Male", tone: "Brisk executive" }),
  Object.freeze({
    alias: "Kiki",
    key: "expr-voice-5-f",
    gender: "Female",
    tone: "Crisp announcer",
  }),
  Object.freeze({ alias: "Leo", key: "expr-voice-5-m", gender: "Male", tone: "Calm narrator" }),
]);

// Descriptive NLI candidate labels for Stage 4 DeBERTa-v3 Zero-Shot classification.
export const TOOL_HYPOTHESIS_TEMPLATE = "The speaker wants to {}.";

export const TOOL_INTENTS = Object.freeze([
  Object.freeze({
    name: "add_task",
    nliLabel: "create or add a new task or reminder",
    shortLabel: "Add Task",
    description: "Create a tracked task with optional due label and priority.",
  }),
  Object.freeze({
    name: "complete_task",
    nliLabel: "mark an existing task as complete or finished",
    shortLabel: "Complete Task",
    description: "Check off an open task by fuzzy title match.",
  }),
  Object.freeze({
    name: "start_timer",
    nliLabel: "start or set a countdown timer",
    shortLabel: "Start Timer",
    description: "Start a live countdown timer for seconds, minutes, or hours.",
  }),
  Object.freeze({
    name: "add_expense",
    nliLabel: "log or record a spending expense or purchase amount",
    shortLabel: "Add Expense",
    description: "Record an expense amount, currency, category, and memo.",
  }),
  Object.freeze({
    name: "append_note",
    nliLabel: "write or save a quick note or memo",
    shortLabel: "Append Note",
    description: "Append a timestamped note to the workspace Markdown scratchpad.",
  }),
  Object.freeze({
    name: "summarize_workspace",
    nliLabel: "hear a summary or status overview of tasks, timers, and expenses",
    shortLabel: "Summarize Workspace",
    description: "Synthesize a concise spoken briefing of the current workspace.",
  }),
]);

export const NLI_LABEL_TO_TOOL = Object.freeze(
  Object.fromEntries(TOOL_INTENTS.map((t) => [t.nliLabel, t.name])),
);

export const VOICE_PRESETS = Object.freeze([
  Object.freeze({
    id: "add-task",
    label: "Add Task (Complete)",
    badge: "Complete · add_task",
    kind: "tts-complete",
    utterance: "Add a task to ship the release build before Friday.",
    trimFrac: 1.0,
    trailingSilenceSec: 0.25,
    expectedTool: "add_task",
  }),
  Object.freeze({
    id: "start-timer",
    label: "Start 5m Timer (Complete)",
    badge: "Complete · start_timer",
    kind: "tts-complete",
    utterance: "Start a five minute focus timer for code review.",
    trimFrac: 1.0,
    trailingSilenceSec: 0.25,
    expectedTool: "start_timer",
  }),
  Object.freeze({
    id: "add-expense",
    label: "Log Expense (Complete)",
    badge: "Complete · add_expense",
    kind: "tts-complete",
    utterance: "Log an expense of eighteen dollars and fifty cents for team coffee.",
    trimFrac: 1.0,
    trailingSilenceSec: 0.25,
    expectedTool: "add_expense",
  }),
  Object.freeze({
    id: "complete-task",
    label: "Complete Task (Complete)",
    badge: "Complete · complete_task",
    kind: "tts-complete",
    utterance: "Mark the review WebGPU memory budget task as complete.",
    trimFrac: 1.0,
    trailingSilenceSec: 0.25,
    expectedTool: "complete_task",
  }),
  Object.freeze({
    id: "append-note",
    label: "Save Note (Complete)",
    badge: "Complete · append_note",
    kind: "tts-complete",
    utterance: "Take a note saying local voice pipeline passed all latency checks.",
    trimFrac: 1.0,
    trailingSilenceSec: 0.25,
    expectedTool: "append_note",
  }),
  Object.freeze({
    id: "summarize",
    label: "Summarize Workspace",
    badge: "Complete · summarize",
    kind: "tts-complete",
    utterance: "Summarize my current workspace tasks and expenses.",
    trimFrac: 1.0,
    trailingSilenceSec: 0.25,
    expectedTool: "summarize_workspace",
  }),
  Object.freeze({
    id: "incomplete-pause",
    label: "Incomplete Mid-Thought Pause",
    badge: "Smart-Turn Hold · INCOMPLETE",
    kind: "tts-incomplete",
    utterance: "Add a task to check the server logs and then maybe also",
    trimFrac: 0.44,
    trailingSilenceSec: 0.65,
    expectedTool: null,
  }),
  Object.freeze({
    id: "human-libri",
    label: "Real Human Speech (LibriSpeech)",
    badge: "Ledgered CC BY 4.0 · 4.9s",
    kind: "audio-url",
    url: "../../models/whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    utterance:
      "He began a confused complaint against the wizard, who had vanished behind the curtain on the left.",
    attribution:
      "LibriSpeech test-clean 61-70968-0000 (Paul-Gabriel Wiener; Panayotov et al., OpenSLR SLR12, CC BY 4.0)",
    trimFrac: 1.0,
    trailingSilenceSec: 0,
    expectedTool: "append_note",
  }),
]);

export function clampNumber(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

export function createInitialWorkspace() {
  return {
    tasks: [
      {
        id: "task-1",
        title: "Review WebGPU memory budget",
        due: "Today",
        priority: "high",
        done: false,
        createdAt: "2026-11-29T09:00:00Z",
      },
      {
        id: "task-2",
        title: "Verify offline Cache Storage manifest",
        due: "Tomorrow",
        priority: "normal",
        done: false,
        createdAt: "2026-11-29T09:15:00Z",
      },
    ],
    timers: [
      {
        id: "timer-1",
        label: "Standup Prep",
        durationSec: 180,
        remainingSec: 180,
        running: false,
        createdAt: "2026-11-29T09:20:00Z",
      },
    ],
    expenses: [
      {
        id: "exp-1",
        amount: 24.0,
        currency: "USD",
        category: "Software",
        memo: "Domain renewal",
        createdAt: "2026-11-29T08:45:00Z",
      },
    ],
    notes: [
      "- Zero-upload voice agent architecture verified across 5 CPU-WASM workers.",
    ],
    trace: [],
  };
}

// ── Audio DSP & Acoustic Visualization Helpers ───────────────────────────────

export function resampleLinear(pcm, fromRate, toRate) {
  const src = pcm instanceof Float32Array ? pcm : new Float32Array(pcm || []);
  const srIn = Number(fromRate) || SPEECH_SAMPLE_RATE;
  const srOut = Number(toRate) || SPEECH_SAMPLE_RATE;
  if (!src.length || srIn <= 0 || srOut <= 0 || srIn === srOut) {
    return src.slice();
  }
  const ratio = srIn / srOut;
  const outLen = Math.max(1, Math.round(src.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(src.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = src[i0] * (1 - frac) + src[i1] * frac;
  }
  return out;
}

export function sliceAndPadAudio(
  pcm,
  { trimFrac = 1.0, trailingSilenceSec = 0, sampleRate = SPEECH_SAMPLE_RATE } = {},
) {
  const src = pcm instanceof Float32Array ? pcm : new Float32Array(pcm || []);
  const frac = clampNumber(trimFrac, 0.05, 1.0, 1.0);
  const keepCount = Math.max(1, Math.min(src.length, Math.round(src.length * frac)));
  const fadeSamples = frac < 1.0 ? Math.min(240, Math.floor(keepCount * 0.08)) : 0;
  const padSamples = Math.max(
    0,
    Math.round(Math.max(0, Number(trailingSilenceSec) || 0) * sampleRate),
  );
  const out = new Float32Array(keepCount + padSamples);
  out.set(src.subarray(0, keepCount), 0);
  for (let i = 0; i < fadeSamples; i++) {
    const idx = keepCount - fadeSamples + i;
    out[idx] *= (fadeSamples - i) / fadeSamples;
  }
  return out;
}

export function computeAcousticRingBins(pcm, numBars = 36) {
  const bars = Math.max(8, Math.min(96, Math.floor(Number(numBars) || 36)));
  const out = new Float32Array(bars);
  if (!pcm || !pcm.length) return out;
  const step = Math.max(1, Math.floor(pcm.length / bars));
  for (let b = 0; b < bars; b++) {
    const start = b * step;
    const end = Math.min(pcm.length, start + step);
    let sumSq = 0;
    let count = 0;
    for (let i = start; i < end; i++) {
      const v = Number(pcm[i]) || 0;
      sumSq += v * v;
      count += 1;
    }
    const rms = count > 0 ? Math.sqrt(sumSq / count) : 0;
    out[b] = Math.min(1, Math.sqrt(rms * 3.4));
  }
  return out;
}

export function encodeWav16BitMono(pcm, sampleRate = TTS_SAMPLE_RATE) {
  const src = pcm instanceof Float32Array ? pcm : new Float32Array(pcm || []);
  const rate = Math.max(8000, Math.round(Number(sampleRate) || TTS_SAMPLE_RATE));
  const dataBytes = src.length * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buf);

  const writeAscii = (offset, str) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(36, "data");
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < src.length; i++) {
    const s = Math.max(-1, Math.min(1, Number(src[i]) || 0));
    view.setInt16(offset, s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff), true);
    offset += 2;
  }
  return new Uint8Array(buf);
}

// ── Spoken Number & Deterministic Slot Parser ────────────────────────────────

const WORD_NUMBERS = Object.freeze({
  zero: 0,
  one: 1,
  a: 1,
  an: 1,
  two: 2,
  three: 3,
  four: 4,
  five: 5,
  six: 6,
  seven: 7,
  eight: 8,
  nine: 9,
  ten: 10,
  eleven: 11,
  twelve: 12,
  thirteen: 13,
  fourteen: 14,
  fifteen: 15,
  sixteen: 16,
  seventeen: 17,
  eighteen: 18,
  nineteen: 19,
  twenty: 20,
  thirty: 30,
  forty: 40,
  fifty: 50,
  sixty: 60,
  seventy: 70,
  eighty: 80,
  ninety: 90,
});

export function parseSpokenNumber(raw) {
  const s = String(raw ?? "").trim().toLowerCase();
  if (!s) return null;
  if (/^\d+(?:\.\d+)?$/.test(s)) return Number(s);
  const tokens = s.replace(/-/g, " ").split(/\s+/).filter(Boolean);
  let total = 0;
  let current = 0;
  let seen = false;
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (tok === "and") continue;
    if ((tok === "a" || tok === "an") && i + 1 < tokens.length) continue;
    if (tok === "half") {
      current += 0.5;
      seen = true;
    } else if (tok === "quarter") {
      current += 0.25;
      seen = true;
    } else if (tok === "hundred") {
      current = (current || 1) * 100;
      seen = true;
    } else if (tok === "thousand") {
      total += (current || 1) * 1000;
      current = 0;
      seen = true;
    } else if (Object.hasOwn(WORD_NUMBERS, tok)) {
      current += WORD_NUMBERS[tok];
      seen = true;
    } else if (/^\d+(?:\.\d+)?$/.test(tok)) {
      current += Number(tok);
      seen = true;
    }
  }
  return seen ? total + current : null;
}

function cleanSpaces(text) {
  return String(text ?? "").replace(/\s+/g, " ").trim().replace(/[.?!]+$/, "").trim();
}

export function extractTaskSlots(transcript) {
  let body = cleanSpaces(transcript);
  let priority = /\b(urgent|high priority|asap|critical)\b/i.test(body) ? "high" : "normal";
  let due = "Anytime";

  const dueMatch = body.match(
    /\b(?:by|before|on|for|due)\s+(today|tomorrow|tonight|monday|tuesday|wednesday|thursday|friday|saturday|sunday|next week)\b/i,
  );
  if (dueMatch) {
    due = dueMatch[1].charAt(0).toUpperCase() + dueMatch[1].slice(1).toLowerCase();
    body = cleanSpaces(body.replace(dueMatch[0], " "));
  }

  body = body
    .replace(
      /^(?:please\s+)?(?:i need to\s+|can you\s+)?(?:add|create|make|new|schedule|remind me)\s+(?:a\s+)?(?:new\s+)?(?:task|todo|to-do|reminder|item)?\s*(?:to|for|called|named|saying)?\s*:?\s*/i,
      "",
    )
    .replace(/\b(?:high priority|urgent|asap)\b/gi, "")
    .trim();

  const title = body ? body.charAt(0).toUpperCase() + body.slice(1) : "Follow up on voice note";
  return { title, due, priority };
}

export function matchOpenTask(transcript, tasks = []) {
  const openTasks = (Array.isArray(tasks) ? tasks : []).filter((t) => !t.done);
  if (!openTasks.length) return null;
  const cleaned = cleanSpaces(transcript)
    .replace(
      /^(?:please\s+)?(?:mark|set|check off|complete|finish|close|done with)\s+(?:the\s+)?/i,
      "",
    )
    .replace(/\b(?:task|todo|to-do|as\s+complete(?:d)?|as\s+done|complete(?:d)?|done)\b/gi, "")
    .toLowerCase();

  const queryWords = cleaned.split(/\s+/).filter((w) => w.length >= 2);
  let best = openTasks[0];
  let bestScore = -1;

  for (const t of openTasks) {
    const titleLower = String(t.title || "").toLowerCase();
    let score = 0;
    for (const w of queryWords) {
      if (titleLower.includes(w)) score += 1;
    }
    if (cleaned && titleLower.includes(cleaned)) score += 3;
    if (score > bestScore) {
      bestScore = score;
      best = t;
    }
  }
  return best;
}

export function extractTimerSlots(transcript) {
  const s = cleanSpaces(transcript);
  let durationSec = 300;

  const numUnitRe =
    /(\d+(?:\.\d+)?|(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|ninety|half|a|an)(?:[\s-]+(?:and\s+)?(?:one|two|three|four|five|six|seven|eight|nine|half|quarter))?)\s*(hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)\b/i;
  const m = s.match(numUnitRe);
  if (m) {
    const qty = parseSpokenNumber(m[1]);
    const unit = m[2].toLowerCase();
    if (qty != null && qty > 0) {
      if (unit.startsWith("h")) durationSec = Math.round(qty * 3600);
      else if (unit.startsWith("m")) durationSec = Math.round(qty * 60);
      else durationSec = Math.round(qty);
    }
  }

  durationSec = Math.max(5, Math.min(7200, durationSec));
  let label = "Focus Timer";
  const labelMatch = s.match(/\b(?:for|called|named)\s+(.+)$/i);
  if (labelMatch) {
    const candidate = cleanSpaces(labelMatch[1]).replace(/^(?:a|the)\s+/i, "");
    if (candidate && !/^\d/.test(candidate)) {
      label = candidate.charAt(0).toUpperCase() + candidate.slice(1);
    }
  }
  return { durationSec, label };
}

export function extractExpenseSlots(transcript) {
  const s = cleanSpaces(transcript);
  let currency = "USD";
  if (/\beuros?\b|€/i.test(s)) currency = "EUR";
  else if (/\bpounds?\b|£/i.test(s)) currency = "GBP";

  let amount = 0;
  const symMatch = s.match(/([$€£])\s*(\d+(?:\.\d{1,2})?)/);
  const spokenDollarsCents = s.match(
    /(\d+|(?:[a-z]+(?:[\s-]+[a-z]+){0,3}))\s+(?:dollars?|bucks?|euros?|pounds?)\s+(?:and\s+)?(\d+|(?:[a-z]+(?:[\s-]+[a-z]+)?))\s+cents?\b/i,
  );
  const spokenDollarsOnly = s.match(
    /(\d+(?:\.\d{1,2})?|(?:[a-z]+(?:[\s-]+[a-z]+){0,3}))\s+(?:dollars?|bucks?|euros?|pounds?)\b/i,
  );
  const plainNum = s.match(/\b(\d+(?:\.\d{1,2})?)\b/);

  if (symMatch) {
    amount = Number(symMatch[2]);
    if (symMatch[1] === "€") currency = "EUR";
    if (symMatch[1] === "£") currency = "GBP";
  } else if (spokenDollarsCents) {
    const d = parseSpokenNumber(spokenDollarsCents[1]) ?? 0;
    const c = parseSpokenNumber(spokenDollarsCents[2]) ?? 0;
    amount = Math.round((d + c / 100) * 100) / 100;
  } else if (spokenDollarsOnly) {
    amount = Math.round((parseSpokenNumber(spokenDollarsOnly[1]) ?? 0) * 100) / 100;
  } else if (plainNum) {
    amount = Math.round(Number(plainNum[1]) * 100) / 100;
  }
  if (!Number.isFinite(amount) || amount <= 0) amount = 10.0;

  let memo = "Workspace expense";
  const memoMatch = s.match(/\b(?:for|on|at)\s+([^,.!?]+)$/i);
  if (memoMatch) {
    memo = cleanSpaces(memoMatch[1]);
  }
  const lower = `${s} ${memo}`.toLowerCase();
  let category = "General";
  if (/\b(coffee|lunch|dinner|breakfast|meal|tea|snack|food)\b/.test(lower)) {
    category = "Meals & Coffee";
  } else if (/\b(uber|lyft|taxi|train|flight|hotel|travel|parking)\b/.test(lower)) {
    category = "Travel";
  } else if (/\b(cloud|domain|api|license|software|hosting|subscription)\b/.test(lower)) {
    category = "Software";
  } else if (/\b(paper|desk|cable|mic|hardware|supplies)\b/.test(lower)) category = "Supplies";

  return { amount, currency, category, memo };
}

export function extractNoteSlots(transcript) {
  let text = cleanSpaces(transcript).replace(
    /^(?:please\s+)?(?:take|add|save|append|write|jot down|create)\s+(?:a\s+)?(?:quick\s+)?(?:note|memo)\s*(?:saying|that|:)?\s*/i,
    "",
  );
  if (!text) text = cleanSpaces(transcript) || "Voice memo captured";
  return { text: text.charAt(0).toUpperCase() + text.slice(1) };
}

export function parseToolSlots(toolName, transcript, workspace = null) {
  switch (toolName) {
    case "add_task":
      return { tool: "add_task", args: extractTaskSlots(transcript) };
    case "complete_task": {
      const target = matchOpenTask(transcript, workspace?.tasks || []);
      return {
        tool: "complete_task",
        args: {
          taskId: target?.id ?? null,
          title: target?.title ?? null,
        },
      };
    }
    case "start_timer":
      return { tool: "start_timer", args: extractTimerSlots(transcript) };
    case "add_expense":
      return { tool: "add_expense", args: extractExpenseSlots(transcript) };
    case "append_note":
      return { tool: "append_note", args: extractNoteSlots(transcript) };
    case "summarize_workspace":
    default:
      return {
        tool: "summarize_workspace",
        args: { includeCompleted: /\b(all|completed|done)\b/i.test(String(transcript ?? "")) },
      };
  }
}

export function formatCurrencyAmount(amount, currency = "USD") {
  const n = Number(amount) || 0;
  const sym = currency === "EUR" ? "€" : currency === "GBP" ? "£" : "$";
  return `${sym}${n.toFixed(2)}`;
}

export function formatDurationShort(totalSec) {
  const sec = Math.max(0, Math.round(Number(totalSec) || 0));
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  if (m >= 60) {
    const h = Math.floor(m / 60);
    const remM = m % 60;
    return remM > 0 ? `${h}h ${remM}m` : `${h}h`;
  }
  if (m > 0 && s === 0) return `${m}m`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}

export function formatClockTimer(totalSec) {
  const sec = Math.max(0, Math.round(Number(totalSec) || 0));
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

// ── Stateful Workspace Reducer (Tasks, Timers, Expenses, Notes, Trace) ───────

function nextPrefixedId(items, prefix) {
  let maxId = 0;
  const re = new RegExp(`^${prefix}-(\\d+)$`);
  for (const item of items || []) {
    const m = re.exec(String(item?.id || ""));
    if (m) maxId = Math.max(maxId, Number(m[1]));
  }
  return `${prefix}-${maxId + 1}`;
}

export function executeToolCall(workspace, toolCall, nowIso = new Date().toISOString()) {
  const base = workspace || createInitialWorkspace();
  const next = {
    tasks: base.tasks.map((t) => ({ ...t })),
    timers: base.timers.map((t) => ({ ...t })),
    expenses: base.expenses.map((e) => ({ ...e })),
    notes: [...base.notes],
    trace: [...base.trace],
  };

  const tool = toolCall?.tool || "summarize_workspace";
  const args = toolCall?.args || {};
  let replyText = "";
  let effectSummary = "";

  if (tool === "add_task") {
    const id = nextPrefixedId(next.tasks, "task");
    const item = {
      id,
      title: String(args.title || "New voice task").trim(),
      due: String(args.due || "Anytime"),
      priority: args.priority === "high" ? "high" : "normal",
      done: false,
      createdAt: nowIso,
    };
    next.tasks.unshift(item);
    replyText = item.due !== "Anytime"
      ? `Added task: ${item.title}, due ${item.due}.`
      : `Added task: ${item.title}.`;
    effectSummary = `Created ${id}: ${item.title}`;
  } else if (tool === "complete_task") {
    const target = next.tasks.find((t) => !t.done && t.id === args.taskId) ||
      next.tasks.find((t) => !t.done);
    if (target) {
      target.done = true;
      target.completedAt = nowIso;
      replyText = `Marked ${target.title} as complete.`;
      effectSummary = `Completed ${target.id}: ${target.title}`;
    } else {
      replyText = "All tasks in your workspace are already complete.";
      effectSummary = "No open tasks remaining";
    }
  } else if (tool === "start_timer") {
    const durationSec = Math.max(5, Math.min(7200, Math.round(Number(args.durationSec) || 300)));
    const id = nextPrefixedId(next.timers, "timer");
    const label = String(args.label || "Focus Timer").trim();
    const timer = {
      id,
      label,
      durationSec,
      remainingSec: durationSec,
      running: true,
      createdAt: nowIso,
    };
    next.timers.unshift(timer);
    const spokenDur = durationSec >= 60 && durationSec % 60 === 0
      ? `${durationSec / 60} minute`
      : `${durationSec} second`;
    replyText = `Started a ${spokenDur} timer for ${label}.`;
    effectSummary = `Started ${id}: ${label} (${formatDurationShort(durationSec)})`;
  } else if (tool === "add_expense") {
    const amount = Math.round(Math.max(0.01, Number(args.amount) || 10) * 100) / 100;
    const currency = args.currency || "USD";
    const category = String(args.category || "General");
    const memo = String(args.memo || "Workspace expense").trim();
    const id = nextPrefixedId(next.expenses, "exp");
    next.expenses.unshift({
      id,
      amount,
      currency,
      category,
      memo,
      createdAt: nowIso,
    });
    replyText = `Logged ${formatCurrencyAmount(amount, currency)} expense for ${memo}.`;
    effectSummary = `Logged ${id}: ${formatCurrencyAmount(amount, currency)} (${category})`;
  } else if (tool === "append_note") {
    const noteText = String(args.text || "").trim() || "Voice memo";
    next.notes.push(`- ${noteText}`);
    replyText = `Saved note: ${noteText}.`;
    effectSummary = `Appended note #${next.notes.length}`;
  } else {
    const openCount = next.tasks.filter((t) => !t.done).length;
    const runningTimers = next.timers.filter((t) => t.running && t.remainingSec > 0).length;
    const totalSpend = next.expenses.reduce((acc, e) => acc + (Number(e.amount) || 0), 0);
    replyText = `You have ${openCount} open task${
      openCount === 1 ? "" : "s"
    }, ${runningTimers} running timer${runningTimers === 1 ? "" : "s"}, ${
      formatCurrencyAmount(totalSpend)
    } logged in expenses, and ${next.notes.length} note${next.notes.length === 1 ? "" : "s"}.`;
    effectSummary = `Briefing: ${openCount} open tasks, ${formatCurrencyAmount(totalSpend)} spend`;
  }

  return { nextWorkspace: next, replyText, effectSummary };
}

// ── Chrome Built-in AI (LanguageModel) Progressive Enhancement Helpers ────────

export const BUILTIN_AI_TOOL_SCHEMA = Object.freeze({
  type: "object",
  properties: {
    tool: {
      type: "string",
      enum: TOOL_INTENTS.map((t) => t.name),
    },
    title: { type: "string" },
    due: { type: "string" },
    durationSec: { type: "number" },
    amount: { type: "number" },
    currency: { type: "string" },
    category: { type: "string" },
    memo: { type: "string" },
    text: { type: "string" },
    reply: { type: "string" },
  },
  required: ["tool"],
  additionalProperties: false,
});

export function buildBuiltinAiPrompt(transcript, workspace) {
  const openTitles = (workspace?.tasks || [])
    .filter((t) => !t.done)
    .slice(0, 6)
    .map((t) => `${t.id}: ${t.title}`)
    .join("; ");
  return (
    `Transcript: "${String(transcript ?? "").trim()}"\n` +
    `Open tasks: ${openTitles || "none"}\n` +
    "Return compact JSON with tool, extracted slots, and a concise <=22 word spoken reply."
  );
}

export function mergeBuiltinAiToolCall(
  nliToolCall,
  llmJson,
  workspace,
  transcript = "",
) {
  if (!llmJson || typeof llmJson !== "object") return { toolCall: nliToolCall, customReply: null };
  const validTool = TOOL_INTENTS.some((t) => t.name === llmJson.tool)
    ? llmJson.tool
    : nliToolCall.tool;
  const toolChanged = validTool !== nliToolCall.tool;
  const fallback = parseToolSlots(validTool, transcript, workspace);
  const args = toolChanged ? { ...fallback.args } : { ...nliToolCall.args };

  if (validTool === "add_task") {
    if (typeof llmJson.title === "string" && llmJson.title.trim()) {
      args.title = llmJson.title.trim();
    }
    if (typeof llmJson.due === "string" && llmJson.due.trim()) args.due = llmJson.due.trim();
  } else if (validTool === "start_timer") {
    if (Number.isFinite(Number(llmJson.durationSec)) && Number(llmJson.durationSec) > 0) {
      args.durationSec = Math.max(5, Math.min(7200, Math.round(Number(llmJson.durationSec))));
    }
    if (typeof llmJson.title === "string" && llmJson.title.trim()) {
      args.label = llmJson.title.trim();
    }
  } else if (validTool === "add_expense") {
    if (Number.isFinite(Number(llmJson.amount)) && Number(llmJson.amount) > 0) {
      args.amount = Math.round(Number(llmJson.amount) * 100) / 100;
    }
    if (typeof llmJson.currency === "string" && llmJson.currency.trim()) {
      args.currency = llmJson.currency.trim().toUpperCase();
    }
    if (typeof llmJson.category === "string" && llmJson.category.trim()) {
      args.category = llmJson.category.trim();
    }
    if (typeof llmJson.memo === "string" && llmJson.memo.trim()) args.memo = llmJson.memo.trim();
  } else if (validTool === "append_note") {
    if (typeof llmJson.text === "string" && llmJson.text.trim()) args.text = llmJson.text.trim();
  } else if (validTool === "complete_task" && !args.taskId) {
    args.taskId = fallback.args.taskId;
    args.title = fallback.args.title;
  }

  const customReply =
    typeof llmJson.reply === "string" && llmJson.reply.trim() && llmJson.reply.trim().length <= 180
      ? llmJson.reply.trim()
      : null;

  return {
    toolCall: { tool: validTool, args },
    customReply,
  };
}

// ── OWASP-Safe CSV, Markdown & Provenance-Rich JSON Exports ──────────────────

export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\s]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export const TRACE_CSV_COLUMNS = Object.freeze([
  "record_type",
  "id",
  "timestamp",
  "tool_or_category",
  "transcript_or_memo",
  "turn_prob",
  "turn_complete",
  "nli_score",
  "vad_ms",
  "turn_ms",
  "asr_ms",
  "nli_ms",
  "tts_ms",
  "summary",
]);

export function formatTraceCsv(workspace) {
  const rows = [TRACE_CSV_COLUMNS.join(",")];
  for (const tr of workspace?.trace || []) {
    rows.push(
      [
        "turn",
        tr.id,
        tr.timestamp,
        tr.tool || "held_floor",
        tr.transcript || "",
        tr.turnProb != null ? Number(tr.turnProb).toFixed(3) : "",
        tr.turnComplete != null ? String(Boolean(tr.turnComplete)) : "",
        tr.nliScore != null ? Number(tr.nliScore).toFixed(3) : "",
        tr.timings?.vadMs ?? "",
        tr.timings?.turnMs ?? "",
        tr.timings?.asrMs ?? "",
        tr.timings?.nliMs ?? "",
        tr.timings?.ttsMs ?? "",
        tr.effectSummary || tr.replyText || "",
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  for (const exp of workspace?.expenses || []) {
    rows.push(
      [
        "expense",
        exp.id,
        exp.createdAt,
        exp.category,
        exp.memo,
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        formatCurrencyAmount(exp.amount, exp.currency),
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return `${rows.join("\r\n")}\r\n`;
}

export function formatWorkspaceMarkdown(workspace, latestRun = null) {
  const lines = [
    "# Voice Copilot — Local Session & Workspace Log",
    "",
    `Generated: ${new Date().toISOString()}`,
    "",
    "## Tasks",
    ...(workspace?.tasks?.length
      ? workspace.tasks.map(
        (t) => `- [${t.done ? "x" : " "}] ${t.title} _(Due: ${t.due} · Priority: ${t.priority})_`,
      )
      : ["- None"]),
    "",
    "## Active Timers",
    ...(workspace?.timers?.length
      ? workspace.timers.map(
        (tm) =>
          `- **${tm.label}**: ${formatClockTimer(tm.remainingSec)} / ${
            formatDurationShort(
              tm.durationSec,
            )
          } (${tm.running ? "running" : "paused"})`,
      )
      : ["- None"]),
    "",
    "## Expenses",
    ...(workspace?.expenses?.length
      ? workspace.expenses.map(
        (e) => `- ${formatCurrencyAmount(e.amount, e.currency)} — ${e.memo} (${e.category})`,
      )
      : ["- None"]),
    "",
    "## Scratchpad Notes",
    ...(workspace?.notes?.length ? workspace.notes : ["- None"]),
    "",
    "## Voice Agent Turn Trace",
    ...(workspace?.trace?.length
      ? workspace.trace.map(
        (tr) =>
          `- **${tr.timestamp}** · \`${tr.tool || "FLOOR_HELD"}\` · "${
            tr.transcript || "(incomplete utterance)"
          }" → ${tr.effectSummary || tr.replyText || ""}`,
      )
      : ["- No turns executed yet"]),
  ];
  if (latestRun?.timings) {
    lines.push(
      "",
      "## Latest 5-Stage Latency Waterfall",
      `- Silero VAD: ${latestRun.timings.vadMs ?? "–"} ms`,
      `- Smart-Turn v3: ${latestRun.timings.turnMs ?? "–"} ms`,
      `- Moonshine Tiny ASR: ${latestRun.timings.asrMs ?? "–"} ms`,
      `- DeBERTa-v3 Tool NLI: ${latestRun.timings.nliMs ?? "–"} ms`,
      `- KittenTTS Nano 0.8: ${latestRun.timings.ttsMs ?? "–"} ms`,
    );
  }
  return `${lines.join("\n")}\n`;
}

export function formatSessionJson(
  { workspace, latestRun = null, builtinAiStatus = "unavailable" },
) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      app: "Voice Copilot",
      route: "showcases/voice-copilot/",
      standaloneOrigin: "https://copilot.webai.show/",
      exportedAt: new Date().toISOString(),
      pipeline: {
        upstreamModels: [
          SILERO_UPSTREAM_MODEL,
          SMART_TURN_UPSTREAM_MODEL,
          MOONSHINE_UPSTREAM_MODEL,
          DEBERTA_UPSTREAM_MODEL,
          KITTEN_UPSTREAM_MODEL,
        ],
        stage1: {
          hfId: SILERO_MODEL_ID,
          upstreamModel: SILERO_UPSTREAM_MODEL,
          runtime: SILERO_RUNTIME,
          dtype: SILERO_DTYPE,
          sizeMB: SILERO_SIZE_MB,
          license: SILERO_LICENSE,
        },
        stage2: {
          hfId: SMART_TURN_MODEL_ID,
          upstreamModel: SMART_TURN_UPSTREAM_MODEL,
          runtime: SMART_TURN_RUNTIME,
          dtype: SMART_TURN_DTYPE,
          sizeMB: SMART_TURN_SIZE_MB,
          license: SMART_TURN_LICENSE,
        },
        stage3: {
          hfId: MOONSHINE_MODEL_ID,
          upstreamModel: MOONSHINE_UPSTREAM_MODEL,
          runtime: MOONSHINE_RUNTIME,
          dtype: MOONSHINE_DTYPE,
          sizeMB: MOONSHINE_SIZE_MB,
          license: MOONSHINE_LICENSE,
        },
        stage4: {
          hfId: DEBERTA_MODEL_ID,
          upstreamModel: DEBERTA_UPSTREAM_MODEL,
          runtime: DEBERTA_RUNTIME,
          dtype: DEBERTA_DTYPE,
          sizeMB: DEBERTA_SIZE_MB,
          license: DEBERTA_LICENSE,
          progressiveBuiltinAi: builtinAiStatus,
        },
        stage5: {
          hfId: KITTEN_MODEL_ID,
          upstreamModel: KITTEN_UPSTREAM_MODEL,
          runtime: KITTEN_RUNTIME,
          dtype: KITTEN_DTYPE,
          sizeMB: KITTEN_SIZE_MB,
          license: KITTEN_LICENSE,
        },
      },
      latestRun,
      workspace,
    },
    null,
    2,
  );
}
