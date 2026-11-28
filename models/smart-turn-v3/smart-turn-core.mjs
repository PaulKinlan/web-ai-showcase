// Pure, deterministic DSP, window-alignment, timeline-endpointing, simulation, WAV I/O, and
// formula-safe export helpers for Smart-Turn v3 (pipecat-ai/smart-turn-v3 via
// onnx-community/smart-turn-v3-ONNX). Zero DOM or browser-global dependencies.

export const MODEL_REPO = "onnx-community/smart-turn-v3-ONNX";
export const UPSTREAM_REPO = "pipecat-ai/smart-turn-v3";
export const MODEL_FILE = "onnx/model_quantized.onnx";
export const MODEL_SIZE_MB = 8.6;
export const SAMPLE_RATE = 16000;
export const WINDOW_SECONDS = 8;
export const WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECONDS; // 128,000 samples @ 16 kHz
export const MEL_BINS = 80;
export const MEL_FRAMES = 800;
export const DEFAULT_THRESHOLD = 0.5;

/**
 * Rights-cleared repository audio sources reused client-side with zero bundled media duplication.
 * Relative paths are resolved against models/smart-turn-v3/smart-turn.js via import.meta.url.
 */
export const SOURCE_CLIPS = {
  libri: {
    id: "libri",
    relativePath: "../whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    title: "LibriSpeech — Robin Hood (4.91 s)",
    shortTitle: "LibriSpeech (4.9 s)",
    transcript:
      "He began a confused complaint against the wizard, who had vanished behind the curtain on the left.",
    durationSec: 4.905,
    credit:
      "LibriSpeech test-clean 61-70968-0000 (Paul-Gabriel Wiener; Panayotov et al., OpenSLR SLR12)",
    license: "CC BY 4.0",
    licenseUrl: "https://creativecommons.org/licenses/by/4.0/",
    sourceUrl: "https://www.openslr.org/12",
  },
  jfk: {
    id: "jfk",
    relativePath: "../whisper-speech-to-text/jfk.wav",
    title: "JFK Inaugural Address (11.00 s)",
    shortTitle: "JFK Inaugural (11.0 s)",
    transcript:
      "And so, my fellow Americans: ask not what your country can do for you — ask what you can do for your country.",
    durationSec: 11.0,
    credit: "John F. Kennedy Inaugural Address (January 20, 1961)",
    license: "Public Domain",
    licenseUrl: "https://creativecommons.org/publicdomain/mark/1.0/",
    sourceUrl: "https://huggingface.co/datasets/Xenova/transformers.js-docs",
  },
};

/**
 * Curated client-side scenario presets sliced from the two rights-cleared clips.
 * Demonstrates complete syntactic/prosodic finishes vs mid-clause cuts and hesitation pauses.
 */
export const CLIP_PRESETS = [
  {
    id: "libri-complete",
    sourceId: "libri",
    label: "Complete sentence (100%)",
    badge: "Complete",
    frac: 1.0,
    trailingSilenceSec: 0,
    pause: null,
    summary: "Full LibriSpeech sentence ending naturally with falling terminal prosody.",
    excerpt:
      "“He began a confused complaint against the wizard, who had vanished behind the curtain on the left.”",
  },
  {
    id: "libri-mid-cut",
    sourceId: "libri",
    label: "Mid-sentence cut (40%)",
    badge: "Incomplete",
    frac: 0.4,
    trailingSilenceSec: 0,
    pause: null,
    summary: "Stopped mid-clause right after “against” while syntax and pitch remain open.",
    excerpt: "“He began a confused complaint against…”",
  },
  {
    id: "libri-hesitation",
    sourceId: "libri",
    label: "Mid-thought + 0.65 s pause",
    badge: "Hesitation",
    frac: 0.4,
    trailingSilenceSec: 0.65,
    pause: null,
    summary: "Same unfinished clause followed by 650 ms of silence — fools naive silence VAD.",
    excerpt: "“He began a confused complaint against… [0.65 s silence]”",
  },
  {
    id: "libri-early-word",
    sourceId: "libri",
    label: "Early fragment (24%)",
    badge: "Fragment",
    frac: 0.24,
    trailingSilenceSec: 0,
    pause: null,
    summary: "Cut off after three words — clearly unfinished utterance.",
    excerpt: "“He began a confused…”",
  },
  {
    id: "jfk-complete",
    sourceId: "jfk",
    label: "JFK full excerpt (11 s → last 8 s)",
    badge: "Complete · >8 s",
    frac: 1.0,
    trailingSilenceSec: 0,
    pause: null,
    summary: "11-second speech truncated to the last 8 s right-aligned window ending at completion.",
    excerpt: "“…ask not what your country can do for you — ask what you can do for your country.”",
  },
  {
    id: "jfk-mid-clause",
    sourceId: "jfk",
    label: "JFK mid-clause cut (58%)",
    badge: "Incomplete",
    frac: 0.58,
    trailingSilenceSec: 0,
    pause: null,
    summary: "Cut before the answering parallel clause — rhetorical tension still unresolved.",
    excerpt: "“And so, my fellow Americans: ask not what your country can do for…”",
  },
];

/** Clamp a numeric value cleanly into [min, max], returning fallback when non-finite. */
export function clamp(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

/** Linear-interpolation resampler for mono Float32Array PCM. */
export function resamplePcm(pcm, fromRate, toRate = SAMPLE_RATE) {
  const srcRate = Number(fromRate);
  const dstRate = Number(toRate);
  if (!Number.isFinite(srcRate) || srcRate <= 0) {
    throw new Error(`fromRate must be a positive finite number (got ${fromRate})`);
  }
  if (!Number.isFinite(dstRate) || dstRate <= 0) {
    throw new Error(`toRate must be a positive finite number (got ${toRate})`);
  }
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  if (Math.abs(srcRate - dstRate) < 1e-6) {
    const out = new Float32Array(pcm.length);
    for (let i = 0; i < pcm.length; i++) {
      const v = pcm[i];
      out[i] = Number.isFinite(v) ? v : 0;
    }
    return out;
  }
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(pcm.length - 1, i0 + 1);
    const frac = pos - i0;
    const s0 = Number.isFinite(pcm[i0]) ? pcm[i0] : 0;
    const s1 = Number.isFinite(pcm[i1]) ? pcm[i1] : 0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

/**
 * Smart-Turn v3 canonical 8-second input framing:
 *   - Resamples mono PCM to 16,000 Hz if needed.
 *   - If longer than 8 s (128,000 samples), keeps ONLY the most recent 128,000 samples.
 *   - If shorter than 8 s, LEFT-PADS with zeros so the latest speech ends at sample 128,000
 *     (mel frame 800 on the right).
 */
export function leftPadTo8s(pcm, sr = SAMPLE_RATE) {
  const audio = sr === SAMPLE_RATE ? pcm : resamplePcm(pcm, sr, SAMPLE_RATE);
  const out = new Float32Array(WINDOW_SAMPLES);
  if (!audio || audio.length === 0) return out;

  if (audio.length >= WINDOW_SAMPLES) {
    const start = audio.length - WINDOW_SAMPLES;
    for (let i = 0; i < WINDOW_SAMPLES; i++) {
      const v = audio[start + i];
      out[i] = Number.isFinite(v) ? v : 0;
    }
    return out;
  }

  const offset = WINDOW_SAMPLES - audio.length;
  for (let i = 0; i < audio.length; i++) {
    const v = audio[i];
    out[offset + i] = Number.isFinite(v) ? v : 0;
  }
  return out;
}

/**
 * Naive right-padded 8-second framing (used ONLY on basics/ to visually contrast why
 * WhisperFeatureExtractor's default padding_side:"right" breaks Smart-Turn v3 alignment).
 */
export function rightPadTo8s(pcm, sr = SAMPLE_RATE) {
  const audio = sr === SAMPLE_RATE ? pcm : resamplePcm(pcm, sr, SAMPLE_RATE);
  const out = new Float32Array(WINDOW_SAMPLES);
  if (!audio || audio.length === 0) return out;

  const srcStart = audio.length > WINDOW_SAMPLES ? audio.length - WINDOW_SAMPLES : 0;
  const copyLen = Math.min(audio.length, WINDOW_SAMPLES);
  for (let i = 0; i < copyLen; i++) {
    const v = audio[srcStart + i];
    out[i] = Number.isFinite(v) ? v : 0;
  }
  return out;
}

/** Compute exact sample/second accounting for an 8-second Smart-Turn framing window. */
export function describeWindowAlignment(sampleCount, sr = SAMPLE_RATE) {
  const rate = Number(sr) > 0 ? Number(sr) : SAMPLE_RATE;
  const normalizedLen = Math.max(0, Math.round((Number(sampleCount) || 0) * (SAMPLE_RATE / rate)));
  const speechSamples = Math.min(WINDOW_SAMPLES, normalizedLen);
  const padSamples = Math.max(0, WINDOW_SAMPLES - speechSamples);
  const truncatedSamples = Math.max(0, normalizedLen - WINDOW_SAMPLES);
  return {
    windowSamples: WINDOW_SAMPLES,
    speechSamples,
    padSamples,
    truncatedSamples,
    durationSec: normalizedLen / SAMPLE_RATE,
    speechSec: speechSamples / SAMPLE_RATE,
    padSec: padSamples / SAMPLE_RATE,
    truncatedSec: truncatedSamples / SAMPLE_RATE,
  };
}

/** Numerically stable logistic sigmoid mapping raw END_OF_TURN logit -> probability in [0, 1]. */
export function sigmoid(logit) {
  const x = Number(logit);
  if (Number.isNaN(x)) return 0.5;
  if (x === Number.POSITIVE_INFINITY) return 1;
  if (x === Number.NEGATIVE_INFINITY) return 0;
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

/** Classify a raw Smart-Turn v3 END_OF_TURN probability against a patience threshold. */
export function classifyTurn(prob, threshold = DEFAULT_THRESHOLD) {
  const p = clamp(prob, 0, 1, 0.5);
  const t = clamp(threshold, 0.05, 0.99, DEFAULT_THRESHOLD);
  const complete = p >= t;
  const margin = p - t;
  return {
    complete,
    label: complete ? "END_OF_TURN" : "INCOMPLETE",
    shortLabel: complete ? "Turn complete" : "Hold — still speaking",
    prob: p,
    threshold: t,
    margin,
    confidence: complete ? p : 1 - p,
  };
}

/**
 * Slice a leading fraction of PCM audio (with optional soft 5 ms taper & trailing hesitation pause).
 */
export function slicePrefix(pcm, frac, { trailingSilenceSec = 0, sr = SAMPLE_RATE } = {}) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  const clampedFrac = clamp(frac, 0.05, 1.0, 1.0);
  const cutSamples = Math.max(1, Math.min(pcm.length, Math.round(pcm.length * clampedFrac)));
  const pauseSamples = Math.max(0, Math.round(clamp(trailingSilenceSec, 0, 4.0, 0) * sr));
  const out = new Float32Array(cutSamples + pauseSamples);
  for (let i = 0; i < cutSamples; i++) {
    const v = pcm[i];
    out[i] = Number.isFinite(v) ? v : 0;
  }
  // Apply tiny 5 ms fade-out when cutting mid-audio followed by silence so there is no click.
  if (cutSamples < pcm.length && pauseSamples > 0) {
    const fadeLen = Math.min(cutSamples, Math.round(sr * 0.005));
    for (let i = 0; i < fadeLen; i++) {
      const gain = (fadeLen - 1 - i) / Math.max(1, fadeLen);
      out[cutSamples - fadeLen + i] *= gain;
    }
  }
  return out;
}

/**
 * Insert a clean mid-utterance thinking pause (with gentle 8 ms cross-edge tapers) at splitFrac.
 * Returns { pcm, pauseStartSec, pauseEndSec, pauseSec, originalDurSec, totalDurSec }.
 */
export function injectPause(pcm, { splitFrac = 0.42, pauseSec = 0.7, sr = SAMPLE_RATE } = {}) {
  if (!pcm || pcm.length === 0) {
    return {
      pcm: new Float32Array(0),
      pauseStartSec: 0,
      pauseEndSec: 0,
      pauseSec: 0,
      originalDurSec: 0,
      totalDurSec: 0,
    };
  }
  const frac = clamp(splitFrac, 0.15, 0.85, 0.42);
  const pSec = clamp(pauseSec, 0, 3.0, 0.7);
  const splitIdx = Math.max(1, Math.min(pcm.length - 1, Math.round(pcm.length * frac)));
  const pauseSamples = Math.round(pSec * sr);
  const fadeLen = Math.min(Math.round(sr * 0.008), splitIdx, pcm.length - splitIdx);

  const out = new Float32Array(pcm.length + pauseSamples);
  for (let i = 0; i < splitIdx; i++) {
    out[i] = Number.isFinite(pcm[i]) ? pcm[i] : 0;
  }
  for (let i = 0; i < fadeLen; i++) {
    const g = (fadeLen - 1 - i) / Math.max(1, fadeLen);
    out[splitIdx - fadeLen + i] *= g;
  }
  const secondStart = splitIdx + pauseSamples;
  for (let i = splitIdx; i < pcm.length; i++) {
    out[secondStart + (i - splitIdx)] = Number.isFinite(pcm[i]) ? pcm[i] : 0;
  }
  for (let i = 0; i < fadeLen; i++) {
    const g = i / Math.max(1, fadeLen);
    out[secondStart + i] *= g;
  }

  return {
    pcm: out,
    pauseStartSec: splitIdx / sr,
    pauseEndSec: secondStart / sr,
    pauseSec: pauseSamples / sr,
    originalDurSec: pcm.length / sr,
    totalDurSec: out.length / sr,
  };
}

/**
 * Generate monotonic evaluation timestamps for sliding-window prefix endpointing.
 * Always includes the exact end of the recording as the final window.
 */
export function generateSlidingWindows(pcm, { stepSec = 0.5, minSec = 0.5, sr = SAMPLE_RATE } = {}) {
  if (!pcm || pcm.length === 0) return [];
  const rate = Number(sr) > 0 ? Number(sr) : SAMPLE_RATE;
  const step = clamp(stepSec, 0.1, 4.0, 0.5);
  const durSec = pcm.length / rate;
  const start = Math.min(durSec, clamp(minSec, 0.1, durSec, Math.min(0.5, durSec)));

  const windows = [];
  let idx = 0;
  for (let t = start; t < durSec - 0.05; t += step) {
    const tRound = Math.round(t * 1000) / 1000;
    const sampleEnd = Math.max(1, Math.min(pcm.length, Math.round(tRound * rate)));
    windows.push({
      index: idx++,
      tSec: tRound,
      sampleEnd,
      frac: sampleEnd / pcm.length,
    });
  }
  windows.push({
    index: idx,
    tSec: Math.round(durSec * 1000) / 1000,
    sampleEnd: pcm.length,
    frac: 1.0,
  });
  return windows;
}

/**
 * Scan a Smart-Turn v3 probability timeline and locate natural turn-taking handoff points.
 * A handoff triggers once prob >= threshold for minHoldSteps consecutive windows, or on the
 * final step when the recording ends above threshold.
 */
export function findTurnBoundaries(timeline, { threshold = DEFAULT_THRESHOLD, minHoldSteps = 2 } = {}) {
  const rows = Array.isArray(timeline) ? timeline : [];
  const t = clamp(threshold, 0.05, 0.99, DEFAULT_THRESHOLD);
  const hold = Math.max(1, Math.round(clamp(minHoldSteps, 1, 10, 2)));

  if (!rows.length) {
    return {
      boundaries: [],
      firstCompleteSec: null,
      peakProb: 0,
      peakTimeSec: 0,
      minProb: 0,
      minTimeSec: 0,
    };
  }

  let peakProb = -1;
  let peakTimeSec = rows[0].tSec;
  let minProb = 2;
  let minTimeSec = rows[0].tSec;

  const boundaries = [];
  let runStartIdx = -1;
  let runPeak = 0;
  let runSum = 0;
  let runCount = 0;
  let emittedInRun = false;

  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const p = clamp(r.prob, 0, 1, 0);
    if (p > peakProb) {
      peakProb = p;
      peakTimeSec = r.tSec;
    }
    if (p < minProb) {
      minProb = p;
      minTimeSec = r.tSec;
    }

    if (p >= t) {
      if (runStartIdx < 0) {
        runStartIdx = i;
        runPeak = p;
        runSum = p;
        runCount = 1;
        emittedInRun = false;
      } else {
        runCount++;
        runSum += p;
        if (p > runPeak) runPeak = p;
      }

      if (!emittedInRun && runCount >= hold) {
        boundaries.push({
          tSec: r.tSec,
          startSec: rows[runStartIdx].tSec,
          prob: p,
          peakProb: runPeak,
          avgProb: runSum / runCount,
          steps: runCount,
          reason: hold > 1 ? `Sustained >= ${(t * 100).toFixed(0)}% (${hold} steps)` : "Threshold crossed",
        });
        emittedInRun = true;
      }
    } else {
      runStartIdx = -1;
      runPeak = 0;
      runSum = 0;
      runCount = 0;
      emittedInRun = false;
    }
  }

  // If the utterance ends above threshold on its final frame without reaching minHoldSteps earlier,
  // record the natural end-of-utterance handoff cleanly.
  const last = rows[rows.length - 1];
  if (last && last.prob >= t && !emittedInRun) {
    boundaries.push({
      tSec: last.tSec,
      startSec: runStartIdx >= 0 ? rows[runStartIdx].tSec : last.tSec,
      prob: last.prob,
      peakProb: Math.max(runPeak, last.prob),
      avgProb: runCount > 0 ? runSum / runCount : last.prob,
      steps: Math.max(1, runCount),
      reason: "Utterance end above threshold",
    });
  }

  return {
    boundaries,
    firstCompleteSec: boundaries.length ? boundaries[0].tSec : null,
    peakProb,
    peakTimeSec,
    minProb,
    minTimeSec,
  };
}

/**
 * Compare a Naive Acoustic Silence VAD (triggers barge-in after naiveSilenceMs of low RMS)
 * against Smart-Turn v3 semantic endpointing across a real inferred timeline.
 */
export function simulateVoiceAgent(
  timeline,
  pcm,
  {
    threshold = 0.65,
    naiveSilenceMs = 400,
    rmsThreshold = 0.015,
    sr = SAMPLE_RATE,
  } = {},
) {
  const rows = Array.isArray(timeline) ? timeline : [];
  const t = clamp(threshold, 0.2, 0.98, 0.65);
  const silSecReq = clamp(naiveSilenceMs, 100, 2000, 400) / 1000;
  const rmsCut = clamp(rmsThreshold, 0.001, 0.2, 0.015);
  const frameLen = Math.max(1, Math.round(sr * 0.02)); // 20 ms acoustic frames
  const totalDur = pcm && pcm.length ? pcm.length / sr : 0;

  // 1) Scan 20 ms acoustic frames for Naive Silence VAD trigger timestamps.
  const naiveTriggers = [];
  if (pcm && pcm.length >= frameLen) {
    let heardSpeech = false;
    let silenceRunSec = 0;
    let triggeredInGap = false;
    const nFrames = Math.floor(pcm.length / frameLen);
    for (let f = 0; f < nFrames; f++) {
      let sumSq = 0;
      const base = f * frameLen;
      for (let i = 0; i < frameLen; i++) {
        const s = pcm[base + i];
        sumSq += s * s;
      }
      const rms = Math.sqrt(sumSq / frameLen);
      const tEnd = ((f + 1) * frameLen) / sr;
      if (rms >= rmsCut) {
        heardSpeech = true;
        silenceRunSec = 0;
        triggeredInGap = false;
      } else if (heardSpeech) {
        silenceRunSec += frameLen / sr;
        if (!triggeredInGap && silenceRunSec >= silSecReq) {
          naiveTriggers.push({
            tSec: Math.round(tEnd * 1000) / 1000,
            silenceMs: Math.round(silenceRunSec * 1000),
            premature: tEnd < Math.max(0, totalDur - 0.55),
          });
          triggeredInGap = true;
        }
      }
    }
    // At end of clip, naive VAD eventually triggers after trailing silence.
    if (heardSpeech && (!naiveTriggers.length || naiveTriggers[naiveTriggers.length - 1].tSec < totalDur - 0.1)) {
      naiveTriggers.push({
        tSec: Math.round(totalDur * 1000) / 1000,
        silenceMs: Math.round(silSecReq * 1000),
        premature: false,
      });
    }
  }

  // 2) Compute per-timeline-step RMS and side-by-side agent state machine transitions.
  //    Matches Pipecat's production pause-gated pipeline: Smart-Turn v3 only hands off during a
  //    detected speech pause (or utterance end) AFTER speech has begun — never while the user is
  //    actively speaking mid-syllable or on leading pre-speech silence.
  let semanticHandoffSec = null;
  let thinkingHolds = 0;
  let heardSpeechStep = false;
  const semanticBoundaries = [];
  const steps = rows.map((row, idx) => {
    const endIdx = Math.min(pcm?.length ?? 0, Math.round(row.tSec * sr));
    const startIdx = Math.max(0, endIdx - Math.round(0.22 * sr));
    let sumSq = 0;
    const count = Math.max(1, endIdx - startIdx);
    for (let i = startIdx; i < endIdx; i++) {
      const s = pcm[i];
      sumSq += s * s;
    }
    const recentRms = pcm && pcm.length ? Math.sqrt(sumSq / count) : 0;
    const isSilentNow = recentRms < rmsCut;
    if (!isSilentNow) heardSpeechStep = true;
    const isFinalStep = idx === rows.length - 1 || row.tSec >= totalDur - 0.05;
    const isPauseCandidate = (heardSpeechStep || !pcm?.length) && (isSilentNow || isFinalStep);
    const naiveFiredBefore = naiveTriggers.find((nt) => nt.premature && Math.abs(nt.tSec - row.tSec) <= 0.35);

    let semanticState = "listening";
    if (isPauseCandidate) {
      if (row.prob >= t) {
        semanticState = "agent-turn";
        if (semanticHandoffSec === null) {
          semanticHandoffSec = row.tSec;
          semanticBoundaries.push({
            tSec: row.tSec,
            startSec: row.tSec,
            prob: row.prob,
            peakProb: row.prob,
            avgProb: row.prob,
            steps: 1,
            reason: "Pause-gated semantic END_OF_TURN",
          });
        }
      } else {
        semanticState = "thinking-hold";
        thinkingHolds++;
      }
    }

    let naiveState = "listening";
    if (naiveFiredBefore) {
      naiveState = "barge-in";
    } else if (isFinalStep) {
      naiveState = "agent-turn";
    } else if (isSilentNow && heardSpeechStep) {
      naiveState = "silence-timer";
    }

    return {
      tSec: row.tSec,
      prob: row.prob,
      logit: row.logit,
      recentRms: Math.round(recentRms * 10000) / 10000,
      isSilentNow,
      semanticState,
      naiveState,
    };
  });

  const prematureNaive = naiveTriggers.filter((n) => n.premature);
  const prematureAvoided = prematureNaive.filter((n) => {
    // Check nearest timeline step to the naive barge-in point
    let best = null;
    let bestDist = Infinity;
    for (const r of rows) {
      const d = Math.abs(r.tSec - n.tSec);
      if (d < bestDist) {
        bestDist = d;
        best = r;
      }
    }
    return best ? best.prob < t : false;
  });

  return {
    steps,
    naiveTriggers,
    semanticBoundaries,
    prematureNaiveCount: prematureNaive.length,
    prematureBargesAvoided: prematureAvoided.length,
    thinkingHolds,
    semanticHandoffSec,
    firstNaiveCutoffSec: prematureNaive.length
      ? prematureNaive[0].tSec
      : (naiveTriggers[0]?.tSec ?? totalDur),
  };
}

/** Compute normalized peak & RMS waveform bins for crisp Canvas 2D rendering. */
export function computeWaveformBins(pcm, numBins = 160) {
  const bins = Math.max(8, Math.min(600, Math.round(numBins)));
  const peaks = new Float32Array(bins);
  const rms = new Float32Array(bins);
  if (!pcm || pcm.length === 0) return { peaks, rms, maxPeak: 0 };

  const step = pcm.length / bins;
  let maxPeak = 0;
  for (let b = 0; b < bins; b++) {
    const i0 = Math.floor(b * step);
    const i1 = Math.min(pcm.length, Math.max(i0 + 1, Math.floor((b + 1) * step)));
    let p = 0;
    let sumSq = 0;
    for (let i = i0; i < i1; i++) {
      const v = Number.isFinite(pcm[i]) ? pcm[i] : 0;
      const a = Math.abs(v);
      if (a > p) p = a;
      sumSq += v * v;
    }
    peaks[b] = p;
    rms[b] = Math.sqrt(sumSq / Math.max(1, i1 - i0));
    if (p > maxPeak) maxPeak = p;
  }
  return { peaks, rms, maxPeak };
}

/** Basic signal health telemetry for PCM clips. */
export function computeAudioStats(pcm, sr = SAMPLE_RATE) {
  if (!pcm || pcm.length === 0) {
    return { rms: 0, peak: 0, durationSec: 0, samples: 0, finite: true };
  }
  let sumSq = 0;
  let peak = 0;
  let finite = true;
  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i];
    if (!Number.isFinite(v)) {
      finite = false;
      continue;
    }
    const a = Math.abs(v);
    if (a > peak) peak = a;
    sumSq += v * v;
  }
  return {
    rms: Math.sqrt(sumSq / pcm.length),
    peak,
    durationSec: pcm.length / sr,
    samples: pcm.length,
    finite,
  };
}

/**
 * Pure-JS RIFF/WAVE decoder supporting 8/16/24/32-bit PCM and 32-bit IEEE float, mono or
 * multi-channel downmix, resampled cleanly to 16 kHz mono Float32Array.
 */
export function parseWavToMono16k(arrayBuffer) {
  const bytes = arrayBuffer instanceof Uint8Array
    ? arrayBuffer
    : new Uint8Array(arrayBuffer);
  if (bytes.byteLength < 44) {
    throw new Error("WAV buffer is too short (< 44 bytes).");
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const riff = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  const wave = String.fromCharCode(bytes[8], bytes[9], bytes[10], bytes[11]);
  if (riff !== "RIFF" || wave !== "WAVE") {
    throw new Error("Not a valid RIFF/WAVE header.");
  }

  let audioFormat = 0;
  let numChannels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataOffset = -1;
  let dataSize = 0;

  let pos = 12;
  while (pos + 8 <= bytes.byteLength) {
    const id = String.fromCharCode(bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]);
    const chunkSize = dv.getUint32(pos + 4, true);
    const bodyStart = pos + 8;
    if (id === "fmt " && bodyStart + 16 <= bytes.byteLength) {
      audioFormat = dv.getUint16(bodyStart, true);
      numChannels = dv.getUint16(bodyStart + 2, true);
      sampleRate = dv.getUint32(bodyStart + 4, true);
      bitsPerSample = dv.getUint16(bodyStart + 14, true);
    } else if (id === "data") {
      dataOffset = bodyStart;
      dataSize = Math.min(chunkSize, bytes.byteLength - bodyStart);
      break;
    }
    pos = bodyStart + chunkSize + (chunkSize & 1);
  }

  if (dataOffset < 0 || !numChannels || !sampleRate || !bitsPerSample) {
    throw new Error("WAV file missing valid fmt or data chunk.");
  }
  if (audioFormat !== 1 && audioFormat !== 3) {
    throw new Error(`Unsupported WAV format code ${audioFormat} (expected PCM 1 or float 3).`);
  }

  const bytesPerSample = bitsPerSample / 8;
  const frameBytes = bytesPerSample * numChannels;
  const validBitDepth = audioFormat === 3
    ? bitsPerSample === 32
    : bitsPerSample === 8 || bitsPerSample === 16 || bitsPerSample === 24 || bitsPerSample === 32;
  if (!Number.isInteger(bytesPerSample) || frameBytes <= 0 || !validBitDepth) {
    throw new Error(`Unsupported WAV bit depth: ${bitsPerSample} (format ${audioFormat}).`);
  }

  const numFrames = Math.floor(dataSize / frameBytes);
  const mono = new Float32Array(numFrames);

  for (let f = 0; f < numFrames; f++) {
    let sum = 0;
    for (let ch = 0; ch < numChannels; ch++) {
      const off = dataOffset + f * frameBytes + ch * bytesPerSample;
      let s = 0;
      if (audioFormat === 3 && bitsPerSample === 32) {
        s = dv.getFloat32(off, true);
      } else if (audioFormat === 1 && bitsPerSample === 16) {
        s = dv.getInt16(off, true) / 32768;
      } else if (audioFormat === 1 && bitsPerSample === 8) {
        s = (bytes[off] - 128) / 128;
      } else if (audioFormat === 1 && bitsPerSample === 24) {
        let v = bytes[off] | (bytes[off + 1] << 8) | (bytes[off + 2] << 16);
        if (v & 0x800000) v |= ~0xffffff;
        s = v / 8388608;
      } else if (audioFormat === 1 && bitsPerSample === 32) {
        s = dv.getInt32(off, true) / 2147483648;
      } else {
        throw new Error(`Unsupported WAV bit depth: ${bitsPerSample} (format ${audioFormat}).`);
      }
      sum += Number.isFinite(s) ? s : 0;
    }
    mono[f] = sum / numChannels;
  }

  return resamplePcm(mono, sampleRate, SAMPLE_RATE);
}

/** Encode mono Float32Array PCM to a 16-bit RIFF/WAVE ArrayBuffer, sanitizing non-finite values. */
export function encodeMonoWav(pcm, sr = SAMPLE_RATE) {
  const rate = Number(sr) > 0 ? Math.round(Number(sr)) : SAMPLE_RATE;
  const len = pcm ? pcm.length : 0;
  const dataBytes = len * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const dv = new DataView(buf);

  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i++) dv.setUint8(off + i, str.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  dv.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true); // PCM
  dv.setUint16(22, 1, true); // mono
  dv.setUint32(24, rate, true);
  dv.setUint32(28, rate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  writeStr(36, "data");
  dv.setUint32(40, dataBytes, true);

  let off = 44;
  for (let i = 0; i < len; i++) {
    const raw = pcm[i];
    const clamped = Number.isFinite(raw) ? Math.max(-1, Math.min(1, raw)) : 0;
    dv.setInt16(off, clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767), true);
    off += 2;
  }
  return buf;
}

/**
 * Escape an RFC 4180 CSV cell and neutralize spreadsheet formula injection
 * (leading =, +, -, @, tab, or CR, including after leading spaces).
 */
export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (/^[\t\r ]*[=+\-@]|^[\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** Format a Smart-Turn v3 sliding-window timeline as formula-safe RFC 4180 CSV. */
export function formatTimelineCsv(timeline, meta = {}) {
  const rows = Array.isArray(timeline) ? timeline : [];
  const threshold = clamp(meta.threshold ?? DEFAULT_THRESHOLD, 0.05, 0.99, DEFAULT_THRESHOLD);
  const clipLabel = String(meta.clipLabel ?? "audio");
  const header = [
    "step",
    "clip",
    "time_sec",
    "prob_end_of_turn",
    "logit",
    "threshold",
    "prediction",
    "inference_ms",
  ].join(",");

  const lines = [header];
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const cls = classifyTurn(r.prob, threshold);
    const cols = [
      i + 1,
      clipLabel,
      Number(r.tSec ?? 0).toFixed(3),
      cls.prob.toFixed(6),
      Number.isFinite(Number(r.logit)) ? Number(r.logit).toFixed(4) : "0.0000",
      threshold.toFixed(2),
      cls.label,
      Math.round(Number(r.ms ?? 0)),
    ];
    lines.push(cols.map(escapeCsvCell).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

/** Format a Smart-Turn v3 timeline + detected boundaries as structured JSON. */
export function formatTimelineJson(timeline, meta = {}) {
  const rows = Array.isArray(timeline) ? timeline : [];
  const threshold = clamp(meta.threshold ?? DEFAULT_THRESHOLD, 0.05, 0.99, DEFAULT_THRESHOLD);
  const minHoldSteps = meta.minHoldSteps ?? 2;
  const analysis = findTurnBoundaries(rows, { threshold, minHoldSteps });
  return JSON.stringify(
    {
      model: UPSTREAM_REPO,
      onnxRepo: MODEL_REPO,
      runtime: "onnxruntime-web@1.21.0",
      dtype: "q8",
      sampleRate: SAMPLE_RATE,
      windowSeconds: WINDOW_SECONDS,
      padding: "left",
      clip: String(meta.clipLabel ?? "audio"),
      threshold,
      minHoldSteps,
      summary: {
        windows: rows.length,
        firstCompleteSec: analysis.firstCompleteSec,
        peakProb: Number(analysis.peakProb.toFixed(6)),
        peakTimeSec: analysis.peakTimeSec,
        minProb: Number(analysis.minProb.toFixed(6)),
        minTimeSec: analysis.minTimeSec,
        boundaries: analysis.boundaries,
      },
      timeline: rows.map((r, idx) => ({
        step: idx + 1,
        tSec: Number(r.tSec ?? 0),
        prob: Number(clamp(r.prob, 0, 1, 0).toFixed(6)),
        logit: Number.isFinite(Number(r.logit)) ? Number(Number(r.logit).toFixed(4)) : 0,
        label: classifyTurn(r.prob, threshold).label,
        ms: Math.round(Number(r.ms ?? 0)),
      })),
    },
    null,
    2,
  );
}
