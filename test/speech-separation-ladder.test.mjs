import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  CLIP_SOURCES,
  computeCorrelation,
  computeEnergyRms,
  computeSiSdr,
  computeWaveformBins,
  encodeMonoWav,
  encodeStereoWav,
  formatTranscriptExport,
  matchPermutation,
  MIX_PRESETS,
  mixSignals,
  mixStereoPan,
  peakNormalize,
  rmsToDb,
  spatialCoordsToPanGain,
  SR,
  synthDualToneMix,
} from "../models/speech-separation/separation-core.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

function makeSine(freqHz, length, sr = SR, amp = 0.5) {
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    out[i] = amp * Math.sin((2 * Math.PI * freqHz * i) / sr);
  }
  return out;
}

test("computeEnergyRms, rmsToDb, and peakNormalize handle valid signals and edge cases", () => {
  assert.equal(computeEnergyRms(new Float32Array(0)), 0);
  assert.equal(computeEnergyRms(null), 0);
  assert.equal(rmsToDb(0), -120);
  assert.ok(Math.abs(rmsToDb(1) - 0) < 1e-6);
  assert.ok(Math.abs(rmsToDb(0.5) - -6.0206) < 0.01);

  const sine = makeSine(400, 1600, SR, 0.5);
  const rms = computeEnergyRms(sine);
  assert.ok(Math.abs(rms - 0.5 / Math.SQRT2) < 1e-3);

  const norm = peakNormalize(sine, 0.9);
  let maxAbs = 0;
  for (const v of norm) maxAbs = Math.max(maxAbs, Math.abs(v));
  assert.ok(Math.abs(maxAbs - 0.9) < 1e-5);

  // Silence stays zero (never amplified to NaN/Inf)
  const silent = peakNormalize(new Float32Array(100), 0.95);
  assert.equal(computeEnergyRms(silent), 0);
});

test("mixSignals achieves exact requested SNR, preserves linear superposition, and applies offset", () => {
  const a = makeSine(200, SR, SR, 0.8);
  const b = makeSine(350, SR, SR, 0.1);

  for (const snrDb of [-6, 0, 6]) {
    const res = mixSignals(a, b, { snrDb, offsetSec: 0, sr: SR, durationSec: 1.0, peak: 0.9 });
    assert.equal(res.length, SR);
    assert.ok(Math.abs(res.actualSnrDb - snrDb) < 0.05, `SNR ${snrDb} dB -> got ${res.actualSnrDb}`);

    // Exact pointwise superposition mix[i] === refA[i] + refB[i]
    let maxErr = 0;
    let peak = 0;
    for (let i = 0; i < res.length; i++) {
      maxErr = Math.max(maxErr, Math.abs(res.mix[i] - (res.refA[i] + res.refB[i])));
      peak = Math.max(peak, Math.abs(res.mix[i]));
    }
    assert.ok(maxErr < 1e-6, `superposition error ${maxErr}`);
    assert.ok(Math.abs(peak - 0.9) < 1e-4, `peak ${peak}`);
  }

  // Positive offset delays Track B cleanly (first 0.25 s of refB is zero)
  const shifted = mixSignals(a, b, { snrDb: 0, offsetSec: 0.25, sr: SR, durationSec: 1.0 });
  const leadingB = computeEnergyRms(shifted.refB.subarray(0, SR * 0.25));
  const trailingB = computeEnergyRms(shifted.refB.subarray(SR * 0.25));
  assert.equal(leadingB, 0);
  assert.ok(trailingB > 0.05);
});

test("computeCorrelation and computeSiSdr obey scale invariance and exact orthogonal SNR math", () => {
  const s = makeSine(220, SR, SR, 0.6);
  const n = makeSine(330, SR, SR, 0.6); // orthogonal over 1 second (integer cycles)

  assert.ok(Math.abs(computeCorrelation(s, s) - 1) < 1e-6);
  assert.ok(Math.abs(computeCorrelation(s, s.map((v) => -v)) - -1) < 1e-6);
  assert.ok(Math.abs(computeCorrelation(s, n)) < 1e-4);
  assert.equal(computeCorrelation(new Float32Array(10), new Float32Array(10)), 0);

  // Equal energy orthogonal noise -> 0 dB SI-SDR
  const mix0dB = new Float32Array(SR);
  const mix20dB = new Float32Array(SR);
  const scaledMix20dB = new Float32Array(SR);
  for (let i = 0; i < SR; i++) {
    mix0dB[i] = s[i] + n[i];
    mix20dB[i] = s[i] + 0.1 * n[i];
    scaledMix20dB[i] = 4.5 * mix20dB[i];
  }

  const sdr0 = computeSiSdr(s, mix0dB);
  const sdr20 = computeSiSdr(s, mix20dB);
  const sdr20Scaled = computeSiSdr(s, scaledMix20dB);
  const tinyMix20dB = mix20dB.map((v) => v * 1e-5);
  const sdr20Tiny = computeSiSdr(s, tinyMix20dB);

  assert.ok(Math.abs(sdr0 - 0) < 0.05, `expected ~0 dB, got ${sdr0}`);
  assert.ok(Math.abs(sdr20 - 20) < 0.05, `expected ~20 dB, got ${sdr20}`);
  assert.ok(Math.abs(sdr20 - sdr20Scaled) < 1e-4, "SI-SDR must be scale-invariant");
  assert.ok(
    Math.abs(sdr20 - sdr20Tiny) < 1e-3,
    `SI-SDR must remain scale-invariant for tiny estimates (got ${sdr20Tiny} vs ${sdr20})`,
  );
  assert.equal(computeSiSdr(s, s), 60);
  assert.equal(computeSiSdr(s, new Float32Array(SR)), -60);

  // NaN / Infinity inputs return finite -60 floor, never NaN
  const withNaN = s.slice();
  withNaN[10] = Number.NaN;
  const withInf = s.slice();
  withInf[5] = Number.POSITIVE_INFINITY;
  assert.equal(computeSiSdr(withNaN, s), -60);
  assert.equal(computeSiSdr(s, withNaN), -60);
  assert.equal(computeSiSdr(s, withInf), -60);
});

test("matchPermutation solves straight and swapped speaker order and computes SI-SDRi vs raw mix", () => {
  const refA = makeSine(200, SR, SR, 0.5);
  const refB = makeSine(340, SR, SR, 0.5);
  const mixed = mixSignals(refA, refB, { snrDb: 0, sr: SR, durationSec: 1.0 });

  // Simulated good estimates with small residual bleed
  const estA = new Float32Array(SR);
  const estB = new Float32Array(SR);
  for (let i = 0; i < SR; i++) {
    estA[i] = mixed.refA[i] + 0.1 * mixed.refB[i];
    estB[i] = mixed.refB[i] + 0.1 * mixed.refA[i];
  }

  const straight = matchPermutation(mixed.refA, mixed.refB, estA, estB, mixed.mix);
  assert.equal(straight.swapped, false);
  assert.deepEqual(straight.assignment, { A: "s1", B: "s2" });
  assert.ok(straight.siSdrA > 18 && straight.siSdrB > 18);
  assert.ok(straight.meanSiSdrImprovement > 18);
  assert.ok(straight.meanSiSdr > straight.altMeanSiSdr + 30);

  // Swap model outputs (s1=estB, s2=estA) — PIT must detect swapped=true!
  const swapped = matchPermutation(mixed.refA, mixed.refB, estB, estA, mixed.mix);
  assert.equal(swapped.swapped, true);
  assert.deepEqual(swapped.assignment, { A: "s2", B: "s1" });
  assert.ok(Math.abs(swapped.meanSiSdr - straight.meanSiSdr) < 1e-4);
  assert.ok(swapped.absCorrA > 0.99 && swapped.absCorrB > 0.99);
});

test("mixStereoPan handles hard L/R split, mute, solo, and constant-power pan", () => {
  const s1 = makeSine(250, 800, SR, 0.5);
  const s2 = makeSine(500, 800, SR, 0.5);

  const hardSplit = mixStereoPan(s1, s2, { pan1: -1, pan2: 1, gain1: 1, gain2: 1 });
  assert.ok(Math.abs(computeCorrelation(hardSplit.left, s1) - 1) < 1e-5);
  assert.ok(Math.abs(computeCorrelation(hardSplit.right, s2) - 1) < 1e-5);

  const solo1 = mixStereoPan(s1, s2, { pan1: -1, pan2: 1, solo: "s1" });
  assert.ok(computeEnergyRms(solo1.left) > 0.2);
  assert.equal(computeEnergyRms(solo1.right), 0);

  const mutedBoth = mixStereoPan(s1, s2, { mute1: true, mute2: true });
  assert.equal(computeEnergyRms(mutedBoth.left), 0);
  assert.equal(computeEnergyRms(mutedBoth.right), 0);
});

test("encodeMonoWav and encodeStereoWav emit valid RIFF/WAVE PCM headers and samples", () => {
  const s1 = makeSine(260, 400, SR, 0.4);
  const s2 = makeSine(520, 400, SR, 0.8);

  const monoBytes = encodeMonoWav(s1, SR);
  assert.equal(monoBytes.length, 44 + 400 * 2);
  const mdv = new DataView(monoBytes.buffer, monoBytes.byteOffset, monoBytes.byteLength);
  assert.equal(String.fromCharCode(...monoBytes.subarray(0, 4)), "RIFF");
  assert.equal(String.fromCharCode(...monoBytes.subarray(8, 12)), "WAVE");
  assert.equal(mdv.getUint16(20, true), 1); // PCM
  assert.equal(mdv.getUint16(22, true), 1); // mono
  assert.equal(mdv.getUint32(24, true), SR);
  assert.equal(mdv.getUint16(34, true), 16);
  assert.equal(mdv.getUint32(40, true), 800);

  const stereoBytes = encodeStereoWav(s1, s2, SR);
  assert.equal(stereoBytes.length, 44 + 400 * 4);
  const sdv = new DataView(stereoBytes.buffer, stereoBytes.byteOffset, stereoBytes.byteLength);
  assert.equal(sdv.getUint16(22, true), 2); // stereo
  assert.equal(sdv.getUint32(28, true), SR * 4); // byteRate
  assert.equal(sdv.getUint16(32, true), 4); // blockAlign
  assert.equal(sdv.getUint32(40, true), 1600);

  // Verify stereo normalization preserved the 1:2 L/R amplitude ratio
  let maxL = 0;
  let maxR = 0;
  for (let i = 0; i < 400; i++) {
    maxL = Math.max(maxL, Math.abs(sdv.getInt16(44 + i * 4, true)));
    maxR = Math.max(maxR, Math.abs(sdv.getInt16(44 + i * 4 + 2, true)));
  }
  assert.ok(maxR > 30000);
  assert.ok(Math.abs(maxL / maxR - 0.5) < 0.02, `expected ~0.5 L/R ratio, got ${maxL / maxR}`);
});

test("computeWaveformBins, synthDualToneMix, spatialCoordsToPanGain, and formatTranscriptExport", () => {
  const synth = synthDualToneMix(SR, 1.5);
  assert.equal(synth.length, Math.round(SR * 1.5));
  assert.ok(computeEnergyRms(synth.sigA) > 0.05);
  assert.ok(computeEnergyRms(synth.sigB) > 0.05);
  assert.ok(computeEnergyRms(synth.mix) > 0.05);
  assert.ok(Math.abs(computeCorrelation(synth.sigA, synth.sigB)) < 0.35);

  const bins = computeWaveformBins(synth.mix, 64);
  assert.equal(bins.length, 64);
  for (const b of bins) {
    assert.ok(b.min <= b.max);
    assert.ok(b.rms >= 0 && b.rms <= 1);
  }
  assert.equal(computeWaveformBins(new Float32Array(0), 16).length, 16);

  // Waveform bins accurately track signals outside [-1, 1] and strictly positive signals
  const unclippedBins = computeWaveformBins(new Float32Array([1.5, 2.0, 2.5, 3.0]), 2);
  assert.equal(unclippedBins[0].min, 1.5);
  assert.equal(unclippedBins[0].max, 2.0);
  assert.equal(unclippedBins[1].min, 2.5);
  assert.equal(unclippedBins[1].max, 3.0);

  // Spatial room math: origin (0, 0) returns exact 0 deg azimuth (not 180 deg from atan2(0, -0))
  const originSpatial = spatialCoordsToPanGain(0, 0, { headAngleDeg: 0 });
  assert.ok(Object.is(originSpatial.azimuthDeg, 0), `expected exact 0 deg, got ${originSpatial.azimuthDeg}`);
  assert.equal(originSpatial.pan, 0);

  // Spatial room math: front-left vs front-right, plus 90-degree clockwise head turn
  const leftFront = spatialCoordsToPanGain(-0.8, -0.4, { headAngleDeg: 0 });
  const rightFront = spatialCoordsToPanGain(0.8, -0.4, { headAngleDeg: 0 });
  assert.ok(leftFront.pan < -0.5);
  assert.ok(rightFront.pan > 0.5);
  assert.ok(leftFront.panner3D.z < 0, "front is negative Z in Web Audio 3D space");

  // Speaker directly in front (0, -0.8): turning head +90 deg right puts speaker at listener's LEFT ear!
  const turnedRight = spatialCoordsToPanGain(0, -0.8, { headAngleDeg: 90 });
  assert.ok(turnedRight.pan < -0.8, `expected left pan after +90° yaw, got ${turnedRight.pan}`);

  const md = formatTranscriptExport(
    {
      rawText: "tangled overlap",
      s1Text: "And so my fellow Americans",
      s2Text: "He began a confused complaint",
      meta: { sourceLabel: "JFK + LibriSpeech", durationSec: 4.5, stage1Ms: 920, stage2Ms: 1480, asrDevice: "wasm" },
    },
    "md",
  );
  assert.match(md, /# Cocktail-Party Transcript/);
  assert.match(md, /And so my fellow Americans/);
  assert.match(md, /He began a confused complaint/);
  assert.match(md, /tangled overlap/);
  assert.match(md, /920 ms/);

  const txt = formatTranscriptExport({ rawText: "raw", s1Text: "one", s2Text: "two" }, "txt");
  assert.match(txt, /\[Speaker 1 \(separated\)\]/);
  assert.match(txt, /\[Speaker 2 \(separated\)\]/);

  // Preset metadata sanity
  assert.equal(CLIP_SOURCES.jfk.urlFromRung, "../../whisper-speech-to-text/jfk.wav");
  assert.equal(
    CLIP_SOURCES.libri.urlFromRung,
    "../../whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
  );
  assert.ok(MIX_PRESETS.length >= 3);
});

test("SeparationEngine disposes cleanly on dispose(), worker error/messageerror, and coalesces concurrent load()", async () => {
  const instances = [];
  class MockWorker {
    constructor() {
      this.listeners = new Map();
      this.posted = [];
      this.terminated = 0;
      instances.push(this);
    }
    addEventListener(type, fn) {
      this.listeners.set(type, fn);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {
      this.terminated++;
    }
    emit(type, evt) {
      this.listeners.get(type)?.(evt);
    }
  }
  const prevWorker = globalThis.Worker;
  globalThis.Worker = MockWorker;
  try {
    const { SeparationEngine } = await import("../models/speech-separation/separation.js");

    // 1) Explicit dispose() terminates worker & rejects all in-flight Promises; concurrent load() coalesces
    const eng = new SeparationEngine();
    const w1 = instances.at(-1);
    const load1 = eng.load();
    const load2 = eng.load();
    assert.equal(w1.posted.filter((m) => m.type === "load").length, 1, "concurrent load() posts once");
    const sepPromise = eng.separate(new Float32Array(32));

    eng.dispose("Cleared mid-run");
    assert.equal(w1.terminated, 1);
    assert.equal(eng.disposed, true);
    assert.equal(eng.ready, false);

    await assert.rejects(load1, /Cleared mid-run/);
    await assert.rejects(load2, /Cleared mid-run/);
    await assert.rejects(sepPromise, /Cleared mid-run/);
    await assert.rejects(eng.separate(new Float32Array(16)), /disposed/i);
    await assert.rejects(eng.load(), /disposed/i);

    // 2) Fatal worker "error" event disposes engine so Retry spawns a fresh worker
    const engErr = new SeparationEngine();
    const w2 = instances.at(-1);
    const errLoad = engErr.load();
    w2.emit("error", { message: "Script load failed" });
    await assert.rejects(errLoad, /Script load failed/);
    assert.equal(engErr.disposed, true);
    assert.equal(w2.terminated, 1);
    await assert.rejects(engErr.load(), /disposed/i);

    // 3) Fatal worker "messageerror" event disposes engine too
    const engMsgErr = new SeparationEngine();
    const w3 = instances.at(-1);
    const msgErrLoad = engMsgErr.load();
    w3.emit("messageerror", {});
    await assert.rejects(msgErrLoad, /deserialization/i);
    assert.equal(engMsgErr.disposed, true);
    assert.equal(w3.terminated, 1);
  } finally {
    globalThis.Worker = prevWorker;
  }
});

test("all 5 speech-separation routes satisfy design tokens, ladder-nav, provenance, and ORT pin invariants", () => {
  const routes = [
    { rel: "models/speech-separation/index.html", rung: null },
    { rel: "models/speech-separation/basics/index.html", rung: "basics" },
    { rel: "models/speech-separation/practical/index.html", rung: "practical" },
    { rel: "models/speech-separation/wild/index.html", rung: "wild" },
    { rel: "models/speech-separation/multi-model/index.html", rung: "multi-model" },
  ];

  for (const { rel, rung } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /\/web-ai-showcase\/public\/styles\.css/, `${rel} uses shared styles.css`);
    assert.match(html, /createModelLoader/, `${rel} uses createModelLoader`);
    assert.match(html, /<main[\s>]/, `${rel} includes <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} includes ladder-nav`);
    assert.doesNotMatch(html, /ted\.wav/i, `${rel} must never reference legacy ted.wav`);
    assert.doesNotMatch(html, /silero-vad\/speech\.wav/i, `${rel} must never reference silero-vad/speech.wav`);
    assert.doesNotMatch(
      html,
      /onnxruntime-web@1\.21\.0[.,;:)]/,
      `${rel} must never place trailing punctuation after onnxruntime-web@1.21.0`,
    );

    // Zero raw hex colors in CSS <style> blocks
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens, never raw hex`,
      );
    }

    if (rung) {
      assert.match(
        html,
        new RegExp(`href="https://webai\\.show/models/speech-separation/${rung}/"`),
        `${rel} has canonical URL`,
      );
      assert.match(html, /pagehide/, `${rel} disposes worker on pagehide`);
      assert.match(html, /class="status err"/, `${rel} exposes visible .status.err`);
      assert.match(html, /min-block-size:\s*44px/, `${rel} enforces >=44px interactive targets`);
      assert.match(html, /Panayotov et al\./, `${rel} includes full LibriSpeech CC BY 4.0 attribution`);
      assert.match(
        html,
        /catch\s*\(err\)\s*\{\s*if\s*\(mySeq\s*!==\s*runSeq\)\s*return;/,
        `${rel} guards catch against superseded runs`,
      );
    }
  }

  // Practical & Wild enforce playSeq guards and Wild canvas uses interactive application role
  const practicalHtml = fs.readFileSync(path.join(ROOT, "models/speech-separation/practical/index.html"), "utf8");
  assert.match(practicalHtml, /let playSeq = 0;/);
  assert.match(practicalHtml, /drawWaveDualFromBins/);
  const wildHtml = fs.readFileSync(path.join(ROOT, "models/speech-separation/wild/index.html"), "utf8");
  assert.match(wildHtml, /let playSeq = 0;/);
  assert.match(wildHtml, /role="application"/);
  assert.match(wildHtml, /aria-roledescription="interactive 2D room"/);

  // Overview preserves consumer-only upload contract
  const overviewHtml = fs.readFileSync(path.join(ROOT, "models/speech-separation/index.html"), "utf8");
  assert.match(overviewHtml, /does not request camera or microphone permission/i);
  assert.match(overviewHtml, /id="separateBtn"/);
  assert.match(overviewHtml, /id="sepOut"/);
  assert.doesNotMatch(overviewHtml, /id="chips"|data-bundled-audio/);

  // Basics includes Show the code panels with exact valid line ranges
  const basicsHtml = fs.readFileSync(path.join(ROOT, "models/speech-separation/basics/index.html"), "utf8");
  assert.match(basicsHtml, /lib\/show-code\.js/);
  assert.match(basicsHtml, /class="show-code"/);
  const workerLines = fs.readFileSync(path.join(ROOT, "models/speech-separation/worker.js"), "utf8").split("\n").length;
  const coreLines = fs.readFileSync(path.join(ROOT, "models/speech-separation/separation-core.mjs"), "utf8").split("\n").length;
  for (const m of basicsHtml.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)) {
    const [, src, s, e] = m;
    const start = Number(s);
    const end = Number(e);
    const max = src.includes("worker.js") ? workerLines : coreLines;
    assert.ok(start >= 1 && end >= start && end <= max, `invalid data-lines ${start}-${end} for ${src} (max ${max})`);
  }

  // Multi-model chains ConvTasNet + Moonshine Base ASR via existing moonshine-asr/worker.js
  const multiHtml = fs.readFileSync(path.join(ROOT, "models/speech-separation/multi-model/index.html"), "utf8");
  assert.match(multiHtml, /welcomyou\/convtasnet-libri2mix-16k-onnx/);
  assert.match(multiHtml, /onnx-community\/moonshine-base-ONNX/);
  assert.match(multiHtml, /\.\.\/\.\.\/moonshine-asr\/worker\.js/);
  assert.equal((multiHtml.match(/runSeq\+\+;\s*running = false;\s*syncRunButton\(\);/g) || []).length, 2);

  // Worker keeps ORT 1.21.0 pin cleanly
  const workerJs = fs.readFileSync(path.join(ROOT, "models/speech-separation/worker.js"), "utf8");
  assert.match(workerJs, /onnxruntime-web@1\.21\.0\//);

  // Zero audio files or raster images anywhere under models/speech-separation/
  const walk = (dir) => {
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) walk(full);
      else {
        assert.doesNotMatch(
          ent.name,
          /\.(wav|mp3|ogg|webm|flac|m4a|aac|opus|mp4|mkv|mov)$/i,
          `no bundled audio under speech-separation: ${full}`,
        );
        assert.doesNotMatch(
          ent.name,
          /\.(png|jpe?g|webp|avif|gif)$/i,
          `no bundled raster images under speech-separation: ${full}`,
        );
      }
    }
  };
  walk(path.join(ROOT, "models/speech-separation"));
});
