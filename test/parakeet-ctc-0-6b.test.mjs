import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  CANONICAL_MODEL,
  computeWer,
  computeWordStats,
  encodeMonoWav,
  formatTranscriptExport,
  highlightKeywords,
  MODEL_REPO,
  padForFastConformerSubsampling,
  resampleRateStretch,
  SAMPLE_CLIPS,
  SAMPLE_RATE,
  WASM_SIZE_MB,
  WEBGPU_SIZE_MB,
} from "../models/parakeet-ctc-0-6b/parakeet-core.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("padForFastConformerSubsampling pads frames % 8 === 0 clips by 1 hop without altering safe lengths", () => {
  const evenSec8 = new Float32Array(128000); // 8.0 s = 800 frames, 800 % 8 === 0
  evenSec8[0] = 0.25;
  evenSec8[127999] = -0.15;
  const padded8 = padForFastConformerSubsampling(evenSec8);
  assert.equal(padded8.length, 128000 + 160);
  assert.equal(Math.floor(padded8.length / 160) % 8, 1);
  assert.equal(padded8[0], 0.25);
  assert.equal(padded8[127999], Math.fround(-0.15));
  assert.equal(padded8[padded8.length - 1], 0);

  const speed125 = new Float32Array(140800); // 8.8 s = 880 frames, 880 % 8 === 0
  const padded125 = padForFastConformerSubsampling(speed125);
  assert.equal(padded125.length, 140800 + 160);

  const jfkLen = new Float32Array(176017); // 11.0 s = 1100 frames, 1100 % 8 === 4 (safe)
  const keptJfk = padForFastConformerSubsampling(jfkLen);
  assert.equal(keptJfk.length, 176017);
});

test("resampleRateStretch resamples playback speeds accurately without Web Audio", () => {
  const n = 1600;
  const ramp = new Float32Array(n);
  for (let i = 0; i < n; i++) ramp[i] = i / (n - 1);

  const same = resampleRateStretch(ramp, 1.0);
  assert.equal(same.length, n);
  assert.notEqual(same, ramp); // returns a fresh copy
  assert.ok(Math.abs(same[800] - ramp[800]) < 1e-6);

  const faster = resampleRateStretch(ramp, 1.5);
  assert.equal(faster.length, Math.round(n / 1.5));
  assert.ok(faster[0] === 0);
  assert.ok(Math.abs(faster[faster.length - 1] - 1.0) < 0.01);

  const slower = resampleRateStretch(ramp, 0.75);
  assert.equal(slower.length, Math.round(n / 0.75));
  assert.ok(slower.length > n);
  assert.ok(Math.abs(slower[Math.floor(slower.length / 2)] - 0.5) < 0.01);

  // Clamping & empty edge cases
  assert.equal(resampleRateStretch(new Float32Array(0), 1.25).length, 0);
  assert.equal(resampleRateStretch(ramp, 99).length, Math.round(n / 4.0));
  assert.equal(resampleRateStretch(ramp, 0.01).length, Math.round(n / 0.25));
});

test("computeWordStats reports accurate word/char counts, RTF, speedup, and throughput", () => {
  const s = computeWordStats("  Ask not what your country can do for you  ", 2000, 10.0);
  assert.equal(s.words, 9);
  assert.equal(s.chars, 40);
  assert.equal(s.ms, 2000);
  assert.equal(s.durSec, 10);
  assert.equal(s.rtf, 0.2);
  assert.equal(s.speedup, 5);
  assert.equal(s.wordsPerSec, 4.5);
  assert.equal(s.charsPerSec, 20);

  const empty = computeWordStats("", 0, 0);
  assert.equal(empty.words, 0);
  assert.equal(empty.rtf, 0);
  assert.equal(empty.speedup, 0);
  assert.equal(empty.wordsPerSec, 0);
});

test("computeWer computes exact Word Error Rate and S/I/D counts", () => {
  const exact = computeWer("And so, my fellow Americans!", "and so my fellow americans");
  assert.equal(exact.wer, 0);
  assert.equal(exact.matchPct, 100);
  assert.equal(exact.edits, 0);

  const sub = computeWer("ask not what your country", "ask not what our country");
  assert.equal(sub.edits, 1);
  assert.equal(sub.substitutions, 1);
  assert.equal(sub.insertions, 0);
  assert.equal(sub.deletions, 0);
  assert.equal(sub.wer, 0.2);
  assert.equal(sub.matchPct, 80);

  const insDel = computeWer("one two three four", "one two extra three");
  assert.equal(insDel.edits, 2);
  assert.equal(insDel.wer, 0.5);

  const emptyBoth = computeWer("", "   ");
  assert.equal(emptyBoth.wer, 0);
  assert.equal(emptyBoth.matchPct, 100);
});

test("formatTranscriptExport emits valid txt, md, and json exports", () => {
  const items = [
    {
      label: "JFK inaugural (11.0 s)",
      durSec: 11.0,
      ms: 2150,
      rtf: 0.2,
      words: 20,
      device: "wasm",
      dtype: "int8",
      text: "And so my fellow Americans ask not what your country can do for you.",
    },
  ];

  const txt = formatTranscriptExport(items, "txt");
  assert.match(txt, /=== 1\. JFK inaugural/);
  assert.match(txt, /fellow Americans/);

  const md = formatTranscriptExport(items, "md");
  assert.match(md, /^# Parakeet CTC 0\.6B/);
  assert.match(md, /nvidia\/parakeet-ctc-0\.6b/);
  assert.match(md, /## 1\. JFK inaugural/);

  const json = JSON.parse(formatTranscriptExport(items, "json"));
  assert.equal(json.model, CANONICAL_MODEL);
  assert.equal(json.onnxRepo, MODEL_REPO);
  assert.equal(json.count, 1);
  assert.equal(json.transcripts[0].words, 20);
});

test("highlightKeywords escapes HTML safely and wraps case-insensitive matches", () => {
  const safe = highlightKeywords("<script>alert('country')</script> my country", "country");
  assert.doesNotMatch(safe.html, /<script>/);
  assert.match(safe.html, /&lt;script&gt;/);
  assert.equal(safe.count, 2);
  assert.match(safe.html, /<mark class="pk-hl">country<\/mark>/);

  const regexChars = highlightKeywords("Price is $10.00 (USD)", "$10.00");
  assert.equal(regexChars.count, 1);
  assert.match(regexChars.html, /<mark class="pk-hl">\$10\.00<\/mark>/);

  const none = highlightKeywords("Hello world", "");
  assert.equal(none.count, 0);
  assert.equal(none.html, "Hello world");
});

test("encodeMonoWav writes a valid 16 kHz mono 16-bit PCM RIFF WAV header", () => {
  const tone = new Float32Array(SAMPLE_RATE / 4);
  for (let i = 0; i < tone.length; i++) {
    tone[i] = 0.4 * Math.sin((2 * Math.PI * 440 * i) / SAMPLE_RATE);
  }
  const wav = encodeMonoWav(tone, SAMPLE_RATE);
  assert.equal(wav.byteLength, 44 + tone.length * 2);
  const dv = new DataView(wav);
  assert.equal(dv.getUint16(22, true), 1); // mono
  assert.equal(dv.getUint32(24, true), SAMPLE_RATE);
  assert.equal(dv.getUint16(34, true), 16); // 16-bit
});

test("all 5 Parakeet CTC 0.6B routes enforce design tokens, canonical URLs, 4.3.0 pin, and zero bundled audio", () => {
  assert.equal(WASM_SIZE_MB, 612.7);
  assert.equal(WEBGPU_SIZE_MB, 455.4);
  assert.equal(SAMPLE_CLIPS.length, 2);
  assert.ok(SAMPLE_CLIPS.every((c) => !c.url.includes("ted.wav") && !c.url.includes("silero-vad")));

  const coreSrc = fs.readFileSync(path.join(ROOT, "models/parakeet-ctc-0-6b/parakeet-core.mjs"), "utf8");
  assert.doesNotMatch(coreSrc, /@huggingface\/transformers@[0-9.]+:/);

  const worker = fs.readFileSync(path.join(ROOT, "models/parakeet-ctc-0-6b/worker.js"), "utf8");
  assert.match(worker, /@huggingface\/transformers@4\.3\.0/);
  assert.match(worker, /pipeline\("automatic-speech-recognition"/);
  assert.match(worker, /shader-f16/);
  assert.match(worker, /q4f16/);
  assert.match(worker, /int8/);
  assert.match(worker, /type === "dispose"/);

  const routes = [
    { rel: "models/parakeet-ctc-0-6b/index.html", canonical: "https://webai.show/models/parakeet-ctc-0-6b/" },
    { rel: "models/parakeet-ctc-0-6b/basics/index.html", canonical: "https://webai.show/models/parakeet-ctc-0-6b/basics/" },
    { rel: "models/parakeet-ctc-0-6b/practical/index.html", canonical: "https://webai.show/models/parakeet-ctc-0-6b/practical/" },
    { rel: "models/parakeet-ctc-0-6b/wild/index.html", canonical: "https://webai.show/models/parakeet-ctc-0-6b/wild/" },
    { rel: "models/parakeet-ctc-0-6b/multi-model/index.html", canonical: "https://webai.show/models/parakeet-ctc-0-6b/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing exact canonical URL`);
    assert.match(html, /\/web-ai-showcase\/public\/styles\.css/);
    assert.match(html, /createModelLoader/);
    assert.match(html, /onnx-community\/parakeet-ctc-0\.6b-ONNX/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /pagehide/);
    assert.match(html, /status err/);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens, not raw hex`,
      );
    }
  }

  // Overview declares exact model metadata
  const overview = fs.readFileSync(path.join(ROOT, "models/parakeet-ctc-0-6b/index.html"), "utf8");
  assert.match(overview, /nvidia\/parakeet-ctc-0\.6b/);
  assert.match(overview, /ParakeetForCTC/);
  assert.match(overview, /automatic-speech-recognition/);
  assert.match(overview, /cc-by-4\.0/i);
  assert.match(overview, /612\.7/);
  assert.match(overview, /455\.4/);
  assert.match(overview, /@huggingface\/transformers@4\.3\.0/);

  // Basics wires Show the code with clean function boundary lines
  const basics = fs.readFileSync(path.join(ROOT, "models/parakeet-ctc-0-6b/basics/index.html"), "utf8");
  assert.match(basics, /\/web-ai-showcase\/lib\/show-code\.js/);
  assert.match(basics, /class="show-code"/);
  const lineMatch = basics.match(/data-lines="(\d+)-(\d+)"/);
  assert.ok(lineMatch, "basics/index.html missing data-lines on show-code");
  const workerLines = worker.split("\n");
  assert.match(workerLines[Number(lineMatch[1]) - 1], /^async function /);
  assert.equal(workerLines[Number(lineMatch[2]) - 1].trim(), "}");

  // Multi-model wires both Parakeet CTC and DeBERTa-v3 PII loaders
  const multi = fs.readFileSync(path.join(ROOT, "models/parakeet-ctc-0-6b/multi-model/index.html"), "utf8");
  assert.match(multi, /models\/pii-detection-redaction\/pii\.js/);
  assert.match(multi, /phatvo\/deberta_finetuned_pii-ONNX/);
  assert.equal([...multi.matchAll(/createModelLoader\(/g)].length, 2);

  // Fail-closed: zero bundled audio files inside models/parakeet-ctc-0-6b/
  const walk = (dir) => {
    const out = [];
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) out.push(...walk(full));
      else out.push(full);
    }
    return out;
  };
  const files = walk(path.join(ROOT, "models/parakeet-ctc-0-6b"));
  const audioExt = /\.(wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  const bundledAudio = files.filter((f) => audioExt.test(f));
  assert.deepEqual(bundledAudio, [], "Parakeet CTC 0.6B must bundle zero audio files");
});
