// Pure testable helpers for Supertonic TTS 2 (Supertone/supertonic-2 / onnx-community/Supertonic-TTS-2-ONNX).
// Zero DOM or Web Worker dependencies.

export const MODEL_REPO = "onnx-community/Supertonic-TTS-2-ONNX";
export const SAMPLE_RATE = 44100;

export const VOICES = [
  { id: "F1", name: "F1 · Clear Studio", gender: "Female", tone: "Warm, balanced narration" },
  { id: "F2", name: "F2 · Bright Host", gender: "Female", tone: "Crisp conversational pace" },
  { id: "F3", name: "F3 · Calm Reader", gender: "Female", tone: "Steady long-form prose" },
  { id: "F4", name: "F4 · Expressive", gender: "Female", tone: "Lively cadence & emphasis" },
  { id: "F5", name: "F5 · Soft Announcer", gender: "Female", tone: "Gentle, low-fatigue tone" },
  { id: "M1", name: "M1 · Baritone Host", gender: "Male", tone: "Deep, clear studio voice" },
  { id: "M2", name: "M2 · News Anchor", gender: "Male", tone: "Crisp broadcast pacing" },
  { id: "M3", name: "M3 · Warm Narrator", gender: "Male", tone: "Relaxed storytelling" },
  { id: "M4", name: "M4 · Direct Tech", gender: "Male", tone: "Clear instructional tone" },
  { id: "M5", name: "M5 · Upbeat Guide", gender: "Male", tone: "Energetic conversational" },
];

export const LANGUAGES = [
  {
    code: "en",
    label: "English",
    flag: "🇬🇧",
    sample: "Supertonic synthesizes forty-four kilohertz speech directly in your browser without a server.",
  },
  {
    code: "ko",
    label: "한국어 (Korean)",
    flag: "🇰🇷",
    sample: "안녕하세요, 브라우저 안에서 바로 실행되는 초고속 로컬 음성 합성입니다.",
  },
  {
    code: "es",
    label: "Español (Spanish)",
    flag: "🇪🇸",
    sample: "Hola, esta voz se sintetiza por completo en tu navegador a cuarenta y cuatro kilohercios.",
  },
  {
    code: "pt",
    label: "Português (Portuguese)",
    flag: "🇧🇷",
    sample: "Olá, esta voz é gerada localmente no seu navegador sem enviar nenhum dado para a nuvem.",
  },
  {
    code: "fr",
    label: "Français (French)",
    flag: "🇫🇷",
    sample: "Bonjour, cette voix haute fidélité est générée localement dans votre navigateur.",
  },
];

export const VALID_VOICE_IDS = new Set(VOICES.map((v) => v.id));
export const VALID_LANG_CODES = new Set(LANGUAGES.map((l) => l.code));

/** Resolve an authorized Supertonic voice embedding URL. */
export function voiceEmbeddingUrl(voiceId = "F1") {
  const id = VALID_VOICE_IDS.has(voiceId) ? voiceId : "F1";
  return `https://huggingface.co/${MODEL_REPO}/resolve/main/voices/${id}.bin`;
}

/**
 * Wrap plain text in Supertonic's required `<lang>...</lang>` wrapper, stripping any stray
 * angle brackets so malformed tags never confuse the tokenizer.
 */
export function wrapLanguageTag(text, lang = "en") {
  const code = VALID_LANG_CODES.has(lang) ? lang : "en";
  const cleaned = String(text || "")
    .replace(/<\/?(en|ko|es|pt|fr)>/gi, "")
    .replace(/[<>]/g, "")
    .replace(/\s+/g, " ")
    .trim();
  return `<${code}>${cleaned || "Hello from Supertonic."}</${code}>`;
}

/** Clamp generation controls to documented Supertonic TTS 2 bounds. */
export function clampSynthOpts({ voice = "F1", lang = "en", steps = 5, speed = 1.05 } = {}) {
  return {
    voice: VALID_VOICE_IDS.has(voice) ? voice : "F1",
    lang: VALID_LANG_CODES.has(lang) ? lang : "en",
    steps: Math.max(1, Math.min(30, Math.round(Number(steps) || 5))),
    speed: Math.max(0.75, Math.min(1.3, Math.round((Number(speed) || 1.05) * 100) / 100)),
  };
}

/** Compute RMS energy, peak amplitude, and finiteness diagnostics on Float32Array PCM. */
export function computeAudioStats(samples) {
  if (!samples || !samples.length) return { rms: 0, peak: 0, finite: true };
  let sumSq = 0;
  let peak = 0;
  let finite = true;
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i];
    if (!Number.isFinite(v)) {
      finite = false;
      continue;
    }
    sumSq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  return {
    rms: Math.sqrt(sumSq / samples.length),
    peak,
    finite,
  };
}

/** Encode mono Float32Array PCM [-1..1] to a 16-bit RIFF WAVE ArrayBuffer. */
export function encodeMonoWav(samples, sampleRate = SAMPLE_RATE) {
  const n = samples.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const dv = new DataView(buf);
  const wr = (o, s) => {
    for (let i = 0; i < s.length; i++) dv.setUint8(o + i, s.charCodeAt(i));
  };
  wr(0, "RIFF");
  dv.setUint32(4, 36 + n * 2, true);
  wr(8, "WAVE");
  wr(12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  wr(36, "data");
  dv.setUint32(40, n * 2, true);
  let off = 44;
  for (let i = 0; i < n; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    dv.setInt16(off, clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff), true);
    off += 2;
  }
  return buf;
}

/** Concatenate multiple mono PCM clips with a clean pause between turns (for podcast/dialogue studio). */
export function concatAudioClips(clips, sampleRate = SAMPLE_RATE, gapSec = 0.35) {
  const valid = (clips || []).filter((c) => c && c.length > 0);
  if (!valid.length) return new Float32Array(0);
  const gap = Math.max(0, Math.round(gapSec * sampleRate));
  let total = 0;
  for (let i = 0; i < valid.length; i++) {
    total += valid[i].length + (i < valid.length - 1 ? gap : 0);
  }
  const out = new Float32Array(total);
  let off = 0;
  for (let i = 0; i < valid.length; i++) {
    out.set(valid[i], off);
    off += valid[i].length + (i < valid.length - 1 ? gap : 0);
  }
  return out;
}

/** Linear resample (e.g. 44.1 kHz Supertonic output -> 16 kHz Moonshine ASR input). */
export function resamplePcm(samples, srcRate = SAMPLE_RATE, dstRate = 16000) {
  if (!samples || !samples.length) return new Float32Array(0);
  if (srcRate === dstRate) return Float32Array.from(samples);
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLen);
  const last = samples.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(last, i0 + 1);
    const frac = pos - i0;
    out[i] = samples[i0] * (1 - frac) + samples[i1] * frac;
  }
  return out;
}

/**
 * Parse a multi-speaker dialogue script formatted as:
 *   `F1 [en]: Welcome to Local Voice Weekly!`
 *   `M2 [fr]: Bonjour tout le monde, merci pour l'invitation.`
 * Falls back cleanly to `F1 [en]` for unlabeled lines.
 */
export function parseDialogueScript(raw) {
  const lines = String(raw || "").split(/\r?\n/);
  const turns = [];
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const m = trimmed.match(/^([FM][1-5])(?:\s*\[([a-z]{2})\])?\s*:\s*(.+)$/i);
    if (m) {
      const voice = m[1].toUpperCase();
      const lang = (m[2] || "en").toLowerCase();
      turns.push({
        voice: VALID_VOICE_IDS.has(voice) ? voice : "F1",
        lang: VALID_LANG_CODES.has(lang) ? lang : "en",
        text: m[3].trim(),
      });
    } else {
      turns.push({ voice: "F1", lang: "en", text: trimmed });
    }
  }
  return turns;
}

/**
 * Compute normalized Word Error Rate (WER) & word match % between reference prompt and ASR hypothesis
 * (Levenshtein edit distance on lowercase alphanumeric tokens).
 */
export function computeWordErrorRate(reference, hypothesis) {
  const norm = (s) =>
    String(s || "")
      .toLowerCase()
      .replace(/[^a-z0-9\s']/g, " ")
      .replace(/\s+/g, " ")
      .trim()
      .split(" ")
      .filter(Boolean);
  const ref = norm(reference);
  const hyp = norm(hypothesis);
  if (!ref.length) return { wer: hyp.length ? 1 : 0, matchPct: hyp.length ? 0 : 100, edits: hyp.length, refWords: 0 };

  const m = ref.length;
  const n = hyp.length;
  const dp = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));
  for (let i = 0; i <= m; i++) dp[i][0] = i;
  for (let j = 0; j <= n; j++) dp[0][j] = j;
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = ref[i - 1] === hyp[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }
  const edits = dp[m][n];
  const wer = edits / m;
  const matchPct = Math.max(0, Math.round((1 - wer) * 100));
  return { wer: Math.round(wer * 1000) / 1000, matchPct, edits, refWords: m, hypWords: n };
}
