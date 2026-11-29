// Pure, browser-free domain helpers, Maithili VitsTokenizer, WSOLA time-scaling DSP,
// WAV encoding, Silero VAD boundary analysis, RFC 4180 CSV parsing, and OWASP-safe exports
// for Meta MMS-TTS Maithili (facebook/mms-tts-mai -> naklitechie/mms-tts-mai-ONNX).

export const UPSTREAM_MODEL = "facebook/mms-tts-mai";
export const ONNX_REPO = "naklitechie/mms-tts-mai-ONNX";
export const ONNX_FILE = "model.onnx";
export const SILERO_VAD_MODEL = "onnx-community/silero-vad";
export const TASK = "text-to-speech";
export const ARCHITECTURE = "VitsModel";
export const LICENSE = "cc-by-nc-4.0";
export const SAMPLE_RATE = 16000;
export const WASM_DTYPE = "fp32";
export const WASM_BYTES = 114_308_115;
export const WASM_SIZE_MB = 114.31;
export const SILERO_DTYPE = "fp32";
export const SILERO_SIZE_MB = 2.2;
export const COMBINED_PIPELINE_MB = 116.5;
export const VOCAB_SIZE = 66;

export const VITS_EXPORT_CONFIG = Object.freeze({
  speakingRate: 1.0,
  noiseScale: 0.667,
  noiseScaleDuration: 0.8,
  stochasticDuration: true,
  hiddenSize: 192,
  flowSize: 192,
  hopLength: 256,
  onxInputs: ["input_ids", "attention_mask"],
  onxOutputs: ["waveform", "spectrogram"],
});

// Verbatim 66-symbol Maithili Devanagari vocabulary from naklitechie/mms-tts-mai-ONNX/vocab.json
// (byte-identical to facebook/mms-tts-mai; is_uroman: false, add_blank: true, pad_token: "|").
export const MAITHILI_VOCAB = Object.freeze({
  " ": 65,
  "'": 62,
  "-": 41,
  "|": 0,
  "ँ": 14,
  "ं": 46,
  "ः": 61,
  "अ": 19,
  "आ": 29,
  "इ": 45,
  "ई": 49,
  "उ": 47,
  "ऊ": 59,
  "ऋ": 64,
  "ए": 36,
  "ऐ": 60,
  "ओ": 30,
  "औ": 48,
  "क": 2,
  "ख": 34,
  "ग": 28,
  "घ": 54,
  "ङ": 63,
  "च": 37,
  "छ": 25,
  "ज": 17,
  "झ": 56,
  "ञ": 57,
  "ट": 39,
  "ठ": 51,
  "ड": 42,
  "ढ": 55,
  "ण": 44,
  "त": 10,
  "थ": 35,
  "द": 23,
  "ध": 38,
  "न": 8,
  "प": 13,
  "फ": 52,
  "ब": 21,
  "भ": 16,
  "म": 12,
  "य": 20,
  "र": 3,
  "ल": 11,
  "व": 24,
  "श": 27,
  "ष": 40,
  "स": 7,
  "ह": 5,
  "़": 43,
  "ऽ": 32,
  "ा": 1,
  "ि": 4,
  "ी": 22,
  "ु": 18,
  "ू": 33,
  "ृ": 53,
  "े": 6,
  "ै": 31,
  "ो": 26,
  "ौ": 50,
  "्": 9,
  "‍": 15,
  "—": 58,
});

export const MAITHILI_KEYPAD = Object.freeze([
  { char: "ँ", name: "Chandrabindu" },
  { char: "ं", name: "Anusvara" },
  { char: "ः", name: "Visarga" },
  { char: "्", name: "Halant" },
  { char: "ै", name: "Ai matra" },
  { char: "ौ", name: "Au matra" },
  { char: "ऽ", name: "Avagraha" },
  { char: "—", name: "Em-dash pause" },
]);

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "pranam",
    label: "प्रणाम (Greeting)",
    desc: "Polite Mithila greeting with chandrabindu nasalization",
    text: "प्रणाम, अहाँ केहन छी? मिथिलाक ई मैथिली स्वर अहाँक ब्राउज़र मे चलि रहल अछि।",
  },
  {
    id: "hospitality",
    label: "स्वागत (Welcome)",
    desc: "Traditional Mithila hospitality and home welcome",
    text: "हमर गाम मे अहाँक स्वागत अछि—बइसू, पानि पीबू आ मधुर गप करू।",
  },
  {
    id: "vidyapati",
    label: "विद्यापति (Proverb)",
    desc: "Maithili literary line echoing Vidyapati tradition",
    text: "देसिल बयना सब जन मिट्ठा, मैथिली भाषा मे अपनपनक मिठास बसैत अछि।",
  },
  {
    id: "weather",
    label: "मौसम ओ रेल (Bulletin)",
    desc: "Darbhanga weather and railway platform announcement",
    text: "कृपया ध्यान दिअ—दरभंगा सँ पटना जाय वाली गाड़ी आब पाँच मिनट मे चारिम प्लेटफार्म पर आओत।",
  },
  {
    id: "agri",
    label: "कृषि सलाह (Agri Clinic)",
    desc: "Mithila rural farm advisory on paddy and moisture",
    text: "धानक रोपनी सँ पहिने खेत मे पाइनक निकासी ठीक सँ देखू आ नीक बीया चुनू।",
  },
]);

export const BASICS_PRESETS = Object.freeze([
  {
    id: "basics-core",
    label: "मैथिली वाणी (Core line)",
    text: "ई आवाज बिना कोनो सर्वर केँ अहाँक डिवाइस पर सीधा बनि रहल अछि।",
  },
  {
    id: "basics-conjunct",
    label: "संयुक्ताक्षर (Conjuncts)",
    text: "मिथिलांचलक संस्कृति, विद्या आ सद्भाव हमरा सभक पहचान अछि।",
  },
  {
    id: "basics-pause",
    label: "विराम ओ लय (Rhythm)",
    text: "प्रणाम—भोरुक हवा शीतल अछि, आ पवन धीरे-धीरे बहि रहल अछि।",
  },
]);

export const PRACTICAL_PRESETS = Object.freeze([
  {
    id: "civic-ivr",
    label: "Civic & Railway IVR (5)",
    items: [
      {
        id: "IVR-01",
        category: "Railway",
        title: "Darbhanga platform arrival",
        text: "कृपया ध्यान दिअ—दरभंगा जंक्शन पर पटना एक्सप्रेस पाँच मिनट मे पहुँचि रहल अछि।",
      },
      {
        id: "IVR-02",
        category: "Civic",
        title: "Panchayat water supply notice",
        text: "आइ भोर सात बजे सँ नौ बजे तक वार्ड पाँच मे नल-जल आपूर्ति चालू रहत।",
      },
      {
        id: "IVR-03",
        category: "Health",
        title: "Primary health camp reminder",
        text: "सब गोटे केँ सूचना देल जाइत अछि जे आइ पंचायत भवन मे निःशुल्क स्वास्थ्य जाँच शिविर अछि।",
      },
      {
        id: "IVR-04",
        category: "Weather",
        title: "Mithila monsoon alert",
        text: "मधुबनी आ सीतामढ़ी मे आइ सांझ हल्का सँ मध्यम वर्षाक संभावना अछि।",
      },
      {
        id: "IVR-05",
        category: "Agriculture",
        title: "Wheat sowing advisory",
        text: "गैहूँ बुनबाक समय खेत मे उचित नमी आ प्रमाणित बीयाक उपयोग अवश्य करू।",
      },
    ],
  },
  {
    id: "edu-kiosk",
    label: "School & Library Kiosk (4)",
    items: [
      {
        id: "EDU-01",
        category: "Library",
        title: "Reading room hours",
        text: "मिथिला पुस्तकालय भोर आठ बजे सँ सांझ छह बजे तक खुलल रहैत अछि।",
      },
      {
        id: "EDU-02",
        category: "Notice",
        title: "Parent-teacher meeting",
        text: "शुक्रदिन दस बजे विद्यालय प्रांगण मे अभिभावक बैठक आयोजित कएल जाएत।",
      },
      {
        id: "EDU-03",
        category: "Safety",
        title: "Road safety reminder",
        text: "गाड़ी धीरे चलाऊ आ स्कूलक लग सदा सावधानी राखू।",
      },
      {
        id: "EDU-04",
        category: "Closing",
        title: "Polite sign-off",
        text: "सूचना सुनबाक लेल धन्यवाद—अहाँक दिन मंगलमय हो।",
      },
    ],
  },
]);

export const WILD_PROBES = Object.freeze([
  {
    id: "halant-conjuncts",
    label: "Devanagari Halant Conjuncts",
    hypothesis: "Halant (्) and ZWJ bind consonant clusters cleanly inside vocab.json.",
    expectation: "runnable",
    text: "प्रणाम—मिथिला संस्कृति, विद्यापति आ मैथिली साहित्यक गौरव अद्भुत अछि।",
  },
  {
    id: "english-codemix",
    label: "English Code-Mix Drops",
    hypothesis: "Latin characters (a–z) are absent from Maithili vocab.json and silently dropped.",
    expectation: "partial-drop",
    text: "पटना Junction पर Train समय पर आब पहुंचि रहल अछि।",
  },
  {
    id: "digits-vs-spelled",
    label: "Arabic vs Devanagari Digits",
    hypothesis:
      "Both ASCII 0-9 and Devanagari ०-९ digits are OOV; only spelled numerals synthesize.",
    expectation: "partial-drop",
    text: "सन् 2026 आ २०२६ मे दु हजार छब्बीस गाम जुड़ल अछि।",
  },
  {
    id: "danda-vs-emdash",
    label: "Danda । vs Em-Dash — Pauses",
    hypothesis: "Danda (।) and period (.) are dropped, while em-dash (—) is id 58 in vocab.json.",
    expectation: "partial-drop",
    text: "प्रणाम—अहाँ केहन छी—आइ मौसम बहुत नीक अछि।",
  },
  {
    id: "chandrabindu-nasal",
    label: "Chandrabindu & Avagraha",
    hypothesis: "Nasal diacritics (ँ id 14, ं id 46) and avagraha (ऽ id 32) stay intact.",
    expectation: "runnable",
    text: "अहाँक गाँव मे साँझ भेलऽ आ चान उगि गेल अछि।",
  },
  {
    id: "all-oov",
    label: "All-OOV Symbol Handling",
    hypothesis: "Pure digits/Latin/punctuation produce zero in-vocab tokens and fail safely on UI.",
    expectation: "error-expected",
    text: "12345_ABC_XYZ_!@#।.",
  },
]);

export const MULTIMODEL_PRESETS = Object.freeze([
  {
    id: "mm-pause-clauses",
    label: "Em-Dash Clause Pauses",
    text: "प्रणाम—अहाँ केहन छी—दरभंगा सँ पटना जाय वाली गाड़ी आब पाँच मिनट मे आओत।",
    threshold: 0.5,
    minSilenceMs: 120,
  },
  {
    id: "mm-short-greeting",
    label: "Compact Greeting",
    text: "मिथिलाक पावन धरती पर अहाँक हार्दिक स्वागत अछि।",
    threshold: 0.5,
    minSilenceMs: 100,
  },
  {
    id: "mm-agri-notice",
    label: "Agri Advisory Two-Sentence",
    text: "धानक रोपनी सँ पहिने खेत मे पाइनक निकासी ठीक सँ देखू—आ नीक बीया चुनू।",
    threshold: 0.45,
    minSilenceMs: 120,
  },
]);

/**
 * Reproduce VitsTokenizer (is_uroman: false, add_blank: true, normalize: true)
 * identically to Transformers.js for naklitechie/mms-tts-mai-ONNX.
 */
export function tokenizeMaithili(text, vocab = MAITHILI_VOCAB) {
  const normalized = String(text ?? "").toLowerCase();
  const keptChars = [];
  const droppedChars = [];
  const tokensWithoutBlank = [];
  const blankId = Object.prototype.hasOwnProperty.call(vocab, "|") ? vocab["|"] : 0;

  let index = 0;
  for (const ch of normalized) {
    if (Object.prototype.hasOwnProperty.call(vocab, ch)) {
      const id = vocab[ch];
      tokensWithoutBlank.push(id);
      keptChars.push({ char: ch, id, index });
    } else {
      const cp = ch.codePointAt(0);
      droppedChars.push({
        char: ch,
        codePoint: cp != null ? `U+${cp.toString(16).toUpperCase().padStart(4, "0")}` : "",
        index,
      });
    }
    index += 1;
  }

  const inputIds = [blankId];
  for (const id of tokensWithoutBlank) {
    inputIds.push(id, blankId);
  }

  return {
    normalized,
    blankId,
    inputIds,
    tokensWithoutBlank,
    keptChars,
    droppedChars,
    blankCount: inputIds.length - tokensWithoutBlank.length,
    retentionRate: keptChars.length + droppedChars.length > 0
      ? keptChars.length / (keptChars.length + droppedChars.length)
      : 0,
  };
}

/**
 * Inspect finite sample telemetry for a mono Float32Array waveform.
 */
export function analyzeWaveform(pcm, rate = SAMPLE_RATE) {
  const arr = pcm instanceof Float32Array ? pcm : Float32Array.from(pcm || []);
  const n = arr.length;
  if (n === 0) {
    return {
      samples: 0,
      rate,
      durationS: 0,
      peak: 0,
      rms: 0,
      zcr: 0,
      nanCount: 0,
      nonZeroRatio: 0,
      silenceRatio: 1,
    };
  }

  let peak = 0;
  let sumSq = 0;
  let nanCount = 0;
  let zeroCrossings = 0;
  let nonZero = 0;
  let nearSilent = 0;
  let prev = 0;

  for (let i = 0; i < n; i++) {
    const raw = arr[i];
    if (!Number.isFinite(raw)) {
      nanCount += 1;
      continue;
    }
    const av = Math.abs(raw);
    if (av > peak) peak = av;
    sumSq += raw * raw;
    if (av > 1e-6) nonZero += 1;
    if (av < 0.01) nearSilent += 1;
    if (i > 0 && ((prev >= 0 && raw < 0) || (prev < 0 && raw >= 0))) {
      zeroCrossings += 1;
    }
    prev = raw;
  }

  const valid = Math.max(1, n - nanCount);
  return {
    samples: n,
    rate,
    durationS: n / rate,
    peak,
    rms: Math.sqrt(sumSq / valid),
    zcr: zeroCrossings / valid,
    nanCount,
    nonZeroRatio: nonZero / n,
    silenceRatio: nearSilent / n,
  };
}

/**
 * Real pitch-preserving WSOLA time-scale modification on 16 kHz mono audio.
 * Tempo > 1.0 speeds speech up (shorter duration); tempo < 1.0 slows it down.
 */
export function timeScaleWsola(pcm, rate = SAMPLE_RATE, tempo = 1.0) {
  const src = pcm instanceof Float32Array ? pcm : Float32Array.from(pcm || []);
  const clampedTempo = Math.max(0.65, Math.min(1.5, Number(tempo) || 1.0));
  const clean = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) {
    const v = src[i];
    clean[i] = Number.isFinite(v) ? Math.max(-1, Math.min(1, v)) : 0;
  }
  if (Math.abs(clampedTempo - 1.0) < 0.005 || clean.length < 1024) {
    return clean;
  }

  const winLen = Math.max(256, Math.round(rate * 0.025)); // 25 ms = 400 samples
  const hs = Math.max(64, Math.round(rate * 0.01)); // 10 ms = 160 samples
  const ha = Math.max(32, Math.round(hs * clampedTempo));
  const overlap = winLen - hs;
  const searchRadius = Math.max(32, Math.round(rate * 0.005)); // 5 ms = 80 samples

  const win = new Float32Array(winLen);
  for (let i = 0; i < winLen; i++) {
    win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (winLen - 1)));
  }

  const estOutLen = Math.max(winLen, Math.ceil(clean.length / clampedTempo) + winLen);
  const out = new Float32Array(estOutLen);
  const winSum = new Float32Array(estOutLen);

  // Copy initial window cleanly.
  for (let i = 0; i < winLen && i < clean.length; i++) {
    out[i] += clean[i] * win[i];
    winSum[i] += win[i];
  }

  let inPos = ha;
  let outPos = hs;

  while (inPos + winLen + searchRadius < clean.length && outPos + winLen < estOutLen) {
    let bestOffset = 0;
    let bestCorr = -Infinity;

    const minOff = Math.max(-searchRadius, -inPos);
    const maxOff = Math.min(searchRadius, clean.length - winLen - inPos - 1);

    for (let d = minOff; d <= maxOff; d += 2) {
      let num = 0;
      let denA = 0;
      let denB = 0;
      for (let j = 0; j < overlap; j += 2) {
        const a = out[outPos + j];
        const b = clean[inPos + d + j];
        num += a * b;
        denA += a * a;
        denB += b * b;
      }
      const denom = Math.sqrt(denA * denB) + 1e-9;
      const corr = num / denom;
      if (corr > bestCorr) {
        bestCorr = corr;
        bestOffset = d;
      }
    }

    const start = inPos + bestOffset;
    for (let i = 0; i < winLen; i++) {
      out[outPos + i] += clean[start + i] * win[i];
      winSum[outPos + i] += win[i];
    }

    inPos += ha;
    outPos += hs;
  }

  const finalLen = Math.min(estOutLen, outPos + overlap);
  const result = new Float32Array(finalLen);
  for (let i = 0; i < finalLen; i++) {
    const v = winSum[i] > 1e-6 ? out[i] / winSum[i] : out[i];
    result[i] = Number.isFinite(v) ? Math.max(-1, Math.min(1, v)) : 0;
  }
  return result;
}

/**
 * Downsample VITS [1, 192, frames] latent spectrogram into a compact [framesOut, bandsOut]
 * Float32Array for lightweight worker transfer and HiDPI Canvas rendering.
 */
export function summarizeSpectrogram(specData, dims, bandsOut = 32, maxFrames = 120) {
  if (!specData || !Array.isArray(dims) || dims.length < 3) {
    return null;
  }
  const channels = Number(dims[1]) || 0;
  const frames = Number(dims[2]) || 0;
  if (channels <= 0 || frames <= 0 || specData.length < channels * frames) {
    return null;
  }

  const outFrames = Math.min(frames, maxFrames);
  const outBands = Math.min(channels, bandsOut);
  const grid = new Float32Array(outFrames * outBands);
  let min = Infinity;
  let max = -Infinity;

  for (let f = 0; f < outFrames; f++) {
    const fStart = Math.floor((f * frames) / outFrames);
    const fEnd = Math.max(fStart + 1, Math.floor(((f + 1) * frames) / outFrames));
    for (let b = 0; b < outBands; b++) {
      const cStart = Math.floor((b * channels) / outBands);
      const cEnd = Math.max(cStart + 1, Math.floor(((b + 1) * channels) / outBands));
      let sum = 0;
      let count = 0;
      for (let c = cStart; c < cEnd; c++) {
        for (let t = fStart; t < fEnd; t++) {
          const val = specData[c * frames + t];
          if (Number.isFinite(val)) {
            sum += val;
            count += 1;
          }
        }
      }
      const avg = count > 0 ? sum / count : 0;
      grid[f * outBands + b] = avg;
      if (avg < min) min = avg;
      if (avg > max) max = avg;
    }
  }

  return {
    bands: outBands,
    frames: outFrames,
    rawChannels: channels,
    rawFrames: frames,
    min: Number.isFinite(min) ? min : 0,
    max: Number.isFinite(max) ? max : 1,
    data: grid,
  };
}

/**
 * Encode mono Float32 PCM samples into a 16-bit PCM RIFF/WAVE Uint8Array.
 */
export function encodeWavBytes(samples, rate = SAMPLE_RATE) {
  const arr = samples instanceof Float32Array ? samples : Float32Array.from(samples || []);
  const n = arr.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const dv = new DataView(buf);
  const writeAscii = (offset, str) => {
    for (let i = 0; i < str.length; i++) dv.setUint8(offset + i, str.charCodeAt(i));
  };
  writeAscii(0, "RIFF");
  dv.setUint32(4, 36 + n * 2, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, rate, true);
  dv.setUint32(28, rate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  writeAscii(36, "data");
  dv.setUint32(40, n * 2, true);
  let offset = 44;
  for (let i = 0; i < n; i++) {
    const raw = arr[i];
    const s = Number.isFinite(raw) ? Math.max(-1, Math.min(1, raw)) : 0;
    dv.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Uint8Array(buf);
}

export function encodeWavBlob(samples, rate = SAMPLE_RATE) {
  return new Blob([encodeWavBytes(samples, rate)], { type: "audio/wav" });
}

/**
 * Concatenate multiple 16 kHz mono clips with an inter-clip silence gap (ms).
 */
export function stitchPcmClips(clips, rate = SAMPLE_RATE, gapMs = 350) {
  const list = (clips || []).filter((c) => c && c.length > 0);
  if (list.length === 0) return new Float32Array(0);
  const gapSamples = Math.max(0, Math.round((rate * gapMs) / 1000));
  let total = 0;
  list.forEach((c, idx) => {
    total += c.length + (idx + 1 < list.length ? gapSamples : 0);
  });
  const merged = new Float32Array(total);
  let cursor = 0;
  list.forEach((c, idx) => {
    merged.set(c, cursor);
    cursor += c.length + (idx + 1 < list.length ? gapSamples : 0);
  });
  return merged;
}

/**
 * Summarize Silero VAD v5 frame probabilities & speech segments over a synthesized clip.
 */
export function computeVadAudit(probs, segments, frameSec, durationS, threshold = 0.5) {
  const pArr = Array.from(probs || []);
  const segs = Array.isArray(segments) ? segments : [];
  let speechFrames = 0;
  let probSum = 0;
  let maxProb = 0;
  let nanCount = 0;

  for (const p of pArr) {
    if (!Number.isFinite(p)) {
      nanCount += 1;
      continue;
    }
    probSum += p;
    if (p > maxProb) maxProb = p;
    if (p >= threshold) speechFrames += 1;
  }

  const speechDurationS = segs.reduce((acc, s) => acc + Math.max(0, s.end - s.start), 0);
  const totalDur = Math.max(0, Number(durationS) || pArr.length * (frameSec || 0.032));
  const silenceDurationS = Math.max(0, totalDur - speechDurationS);
  const speechRatio = totalDur > 0 ? speechDurationS / totalDur : 0;
  const frameActivityRatio = pArr.length > 0 ? speechFrames / pArr.length : 0;

  const leadingSilenceMs = segs.length > 0
    ? Math.round(segs[0].start * 1000)
    : Math.round(totalDur * 1000);
  const trailingSilenceMs = segs.length > 0
    ? Math.max(0, Math.round((totalDur - segs[segs.length - 1].end) * 1000))
    : 0;

  const pauses = [];
  for (let i = 1; i < segs.length; i++) {
    const gap = Math.max(0, segs[i].start - segs[i - 1].end);
    pauses.push({
      index: i,
      startS: segs[i - 1].end,
      endS: segs[i].start,
      durationMs: Math.round(gap * 1000),
    });
  }
  const maxPauseGapMs = pauses.reduce((m, p) => Math.max(m, p.durationMs), 0);

  return {
    frameCount: pArr.length,
    frameSec: frameSec || 0.032,
    durationS: totalDur,
    segmentCount: segs.length,
    segments: segs,
    pauses,
    speechDurationS,
    silenceDurationS,
    speechRatio,
    frameActivityRatio,
    meanSpeechProb: pArr.length > 0 ? probSum / Math.max(1, pArr.length - nanCount) : 0,
    maxSpeechProb: maxProb,
    leadingSilenceMs,
    trailingSilenceMs,
    maxPauseGapMs,
    nanCount,
  };
}

/**
 * RFC 4180 CSV parser supporting ragged rows, escaped quotes, and multiline quoted cells.
 */
export function parseRfc4180Csv(text) {
  const input = String(text ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    if (inQuotes) {
      if (ch === '"') {
        if (input[i + 1] === '"') {
          cell += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        cell += ch;
      }
      continue;
    }
    if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && input[i + 1] === "\n") i += 1;
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }

  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    rows.push(row);
  }
  return rows.filter((r) => r.some((c) => c.trim() !== ""));
}

const DEVANAGARI_RE = /[\u0900-\u097F]/g;

/**
 * Auto-detect the Maithili text column in a ragged CSV table.
 */
export function detectMaithiliColumn(headers, dataRows) {
  const lower = (headers || []).map((h) => String(h || "").trim().toLowerCase());
  const priorityNames = [
    "maithili",
    "mai",
    "text",
    "announcement",
    "utterance",
    "sentence",
    "script",
    "body",
  ];
  for (const name of priorityNames) {
    const idx = lower.findIndex((h) => h === name || h.includes(name));
    if (idx >= 0) return idx;
  }

  const maxCols = Math.max(
    headers?.length || 0,
    ...(dataRows || []).map((r) => r.length),
    1,
  );
  let bestCol = 0;
  let bestScore = -1;
  for (let c = 0; c < maxCols; c++) {
    let devChars = 0;
    let totalChars = 0;
    for (const r of dataRows || []) {
      const val = String(r[c] ?? "").trim();
      if (!val) continue;
      totalChars += val.length;
      const matches = val.match(DEVANAGARI_RE);
      if (matches) devChars += matches.length;
    }
    const score = devChars * 10 + totalChars;
    if (score > bestScore) {
      bestScore = score;
      bestCol = c;
    }
  }
  return bestCol;
}

/**
 * Parse uploaded .csv, .json, .md, or .txt content into Maithili announcement items.
 */
export function parseBatchInputs(rawText, filename = "batch.txt") {
  const text = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!text) throw new Error(`File "${filename}" is empty.`);
  const ext = filename.includes(".")
    ? filename.slice(filename.lastIndexOf(".")).toLowerCase()
    : ".txt";

  if (ext === ".json") {
    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch (err) {
      throw new Error(`Invalid JSON in "${filename}": ${err?.message || err}`);
    }
    const arr = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.items)
      ? parsed.items
      : Array.isArray(parsed?.lines)
      ? parsed.lines
      : null;
    if (!arr) throw new Error(`JSON in "${filename}" must be an array or { items: [...] }.`);
    const out = arr
      .map((entry, idx) => {
        if (typeof entry === "string") {
          const line = entry.trim();
          return line
            ? { id: `JSON-${idx + 1}`, category: "JSON", title: `Clip ${idx + 1}`, text: line }
            : null;
        }
        if (entry && typeof entry === "object") {
          const body = String(entry.text ?? entry.maithili ?? entry.mai ?? entry.sentence ?? "")
            .trim();
          if (!body) return null;
          return {
            id: String(entry.id || `JSON-${idx + 1}`),
            category: String(entry.category || "JSON"),
            title: String(entry.title || `Clip ${idx + 1}`),
            text: body,
          };
        }
        return null;
      })
      .filter(Boolean);
    if (!out.length) throw new Error(`No non-empty text entries found in "${filename}".`);
    return out;
  }

  if (ext === ".csv") {
    const rows = parseRfc4180Csv(text);
    if (!rows.length) throw new Error(`CSV "${filename}" has no rows.`);
    const headerRow = rows[0];
    const hasHeader = headerRow.some((h) =>
      /^(id|title|category|text|maithili|mai|announcement|utterance)$/i.test(h.trim())
    );
    const headers = hasHeader ? headerRow : [];
    const dataRows = hasHeader ? rows.slice(1) : rows;
    if (!dataRows.length) throw new Error(`CSV "${filename}" contains only a header row.`);

    const textCol = detectMaithiliColumn(headers, dataRows);
    const idCol = headers.findIndex((h) => /^id$/i.test(h.trim()));
    const titleCol = headers.findIndex((h) => /^(title|label|name)$/i.test(h.trim()));
    const catCol = headers.findIndex((h) => /^(category|type|channel)$/i.test(h.trim()));

    const out = dataRows
      .map((r, idx) => {
        const body = String(r[textCol] ?? "").trim();
        if (!body) return null;
        return {
          id: idCol >= 0 && r[idCol]?.trim() ? r[idCol].trim() : `CSV-${idx + 1}`,
          category: catCol >= 0 && r[catCol]?.trim() ? r[catCol].trim() : "CSV",
          title: titleCol >= 0 && r[titleCol]?.trim() ? r[titleCol].trim() : `Row ${idx + 1}`,
          text: body,
        };
      })
      .filter(Boolean);
    if (!out.length) throw new Error(`No non-empty Maithili rows found in "${filename}".`);
    return out;
  }

  // .txt or .md: split by non-empty lines (stripping markdown bullet/heading prefixes)
  const lines = text
    .split(/\r?\n/)
    .map((line) => line.replace(/^\s*(?:#+\s*|[-*•]\s+|\d+\.\s+)/, "").trim())
    .filter(Boolean);
  if (!lines.length) throw new Error(`No non-empty lines found in "${filename}".`);
  return lines.map((line, idx) => ({
    id: `LINE-${idx + 1}`,
    category: ext === ".md" ? "Markdown" : "Text",
    title: `Line ${idx + 1}`,
    text: line,
  }));
}

/**
 * OWASP formula-injection neutralizer for CSV export cells.
 */
export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (/^[\t\r ]*[=+\-@]/.test(str) || /^[\t\r]/.test(str)) {
    str = "'" + str;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const header = cols.map((c) => escapeCsvCell(c)).join(",");
  if (!rows || rows.length === 0) return `${header}\n`;
  const lines = rows.map((r) => cols.map((c) => escapeCsvCell(r?.[c] ?? "")).join(","));
  return `${header}\n${lines.join("\n")}\n`;
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      onnxFile: ONNX_FILE,
      task: TASK,
      architecture: ARCHITECTURE,
      license: LICENSE,
      sampleRate: SAMPLE_RATE,
      dtype: WASM_DTYPE,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}
