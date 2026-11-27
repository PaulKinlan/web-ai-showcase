import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  CANONICAL_MODEL_ID,
  computeRtf,
  formatMarkdownNotes,
  formatSrt,
  formatVtt,
  FRAME_ALIGNMENT,
  inspectFrameAlignment,
  mergeStreamingTranscript,
  MODEL_REPO,
  MODEL_SHA,
  MODEL_SIZE_MB,
  padToFrameMultiple,
  SAMPLE_CLIPS,
  SAMPLE_RATE,
  sliceProgressiveWindows,
  sliceStreamingChunks,
  summarizeLatencies,
} from "../models/moonshine-streaming-small/streaming-core.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("padToFrameMultiple enforces 80-sample alignment with trailing zeros and preserves aligned inputs", () => {
  assert.equal(FRAME_ALIGNMENT, 80);
  assert.equal(SAMPLE_RATE, 16000);
  assert.equal(CANONICAL_MODEL_ID, "UsefulSensors/moonshine-streaming-small");
  assert.equal(MODEL_REPO, "Workmind/moonshine-streaming-small-ONNX");
  assert.equal(MODEL_SHA, "bfd8beba2893ce694f67ce7c7424843ba3ae91eb");
  assert.equal(MODEL_SIZE_MB, 169.5);

  const empty = padToFrameMultiple(new Float32Array(0), 80);
  assert.equal(empty.length, 0);

  const aligned = new Float32Array(160).fill(0.25);
  const alignedOut = padToFrameMultiple(aligned, 80);
  assert.equal(alignedOut.length, 160);
  assert.equal(alignedOut.length % 80, 0);
  assert.equal(alignedOut[159], 0.25);

  const odd = new Float32Array(123).fill(0.5);
  const padded = padToFrameMultiple(odd, 80);
  assert.equal(padded.length, 160);
  assert.equal(padded.length % 80, 0);
  assert.equal(padded[122], 0.5);
  assert.equal(padded[123], 0);
  assert.equal(padded[159], 0);

  const diag = inspectFrameAlignment(123, 80, 16000);
  assert.equal(diag.originalSamples, 123);
  assert.equal(diag.remainder, 43);
  assert.equal(diag.padSamples, 37);
  assert.equal(diag.alignedSamples, 160);
  assert.equal(diag.wasAligned, false);
});

test("sliceStreamingChunks and sliceProgressiveWindows emit % 80 aligned windows covering the full clip", () => {
  // 5.01 seconds -> 80,160 + 13 = 80,173 samples (deliberately unaligned)
  const pcm = new Float32Array(80173);
  for (let i = 0; i < pcm.length; i++) pcm[i] = Math.sin(i * 0.01);

  const chunks = sliceStreamingChunks(pcm, 2, 2, 16000);
  assert.equal(chunks.length, 3);
  assert.equal(chunks[0].startSample, 0);
  assert.equal(chunks[0].endSample, 32000);
  assert.equal(chunks[2].endSample, 80173);
  for (const ch of chunks) {
    assert.equal(ch.pcm.length % 80, 0, `chunk ${ch.index} must be % 80 aligned`);
    assert.equal(ch.paddedSamples, ch.pcm.length);
  }
  assert.ok(chunks[2].padSamples > 0, "final unaligned chunk must record non-zero padSamples");

  const overlap = sliceStreamingChunks(pcm, 3, 1.5, 16000);
  assert.ok(overlap.length >= 3);
  assert.equal(overlap[1].startSec, 1.5);
  assert.equal(overlap[1].endSec, 4.5);

  const progressive = sliceProgressiveWindows(pcm, 2, 4, 16000);
  assert.equal(progressive.length, 3);
  assert.equal(progressive[0].startSec, 0);
  assert.equal(progressive[0].endSec, 2);
  assert.equal(progressive[2].endSample, pcm.length);
  for (const t of progressive) assert.equal(t.pcm.length % 80, 0);
});

test("mergeStreamingTranscript deduplicates overlapping boundary words cleanly", () => {
  const merged = mergeStreamingTranscript([
    "And so, my fellow Americans, ask not",
    "fellow Americans, ask not what your country can do for you",
    "can do for you; ask what you can do for your country.",
  ]);
  assert.equal(
    merged,
    "And so, my fellow Americans, ask not what your country can do for you; ask what you can do for your country.",
  );

  const disjoint = mergeStreamingTranscript([{ text: "Hello world." }, { text: "" }, { text: "Second line." }]);
  assert.equal(disjoint, "Hello world. Second line.");
});

test("formatSrt, formatVtt, formatMarkdownNotes, computeRtf, and summarizeLatencies produce valid output", () => {
  const entries = [
    { startSec: 0, endSec: 3.25, text: "And so, my fellow Americans," },
    { startSec: 3.25, endSec: 7.5, text: "ask not what your country can do for you." },
    { startSec: 7.5, endSec: 8.0, text: "   " },
  ];

  const srt = formatSrt(entries);
  assert.match(srt, /^1\n00:00:00,000 --> 00:00:03,250\nAnd so, my fellow Americans,/);
  assert.match(srt, /\n\n2\n00:00:03,250 --> 00:00:07,500\nask not what your country can do for you\.\n$/);
  assert.doesNotMatch(srt, /^3$/m);

  const vtt = formatVtt(entries);
  assert.match(vtt, /^WEBVTT\n\n00:00:00\.000 --> 00:00:03\.250\n/);
  assert.match(vtt, /00:00:03\.250 --> 00:00:07\.500\n/);

  const md = formatMarkdownNotes(entries, { title: "Demo Sync", clipLabel: "jfk.wav" });
  assert.match(md, /^# Demo Sync/);
  assert.match(md, /- \*\*\[00:00\.00 – 00:03\.25\]\*\* And so, my fellow Americans,/);

  assert.equal(computeRtf(500, 2.0), 0.25);
  assert.equal(computeRtf(0, 2.0), 0);
  assert.equal(computeRtf(100, 0), 0);

  const stats = summarizeLatencies([410, 220, 310, 520, 290]);
  assert.deepEqual(stats, { count: 5, min: 220, median: 310, p95: 520, max: 520, mean: 350 });
});

test("all 5 Moonshine Streaming Small routes enforce design tokens, zero raw hex, canonical URLs, loaders, 4.3.0 pin, and zero bundled audio", () => {
  const modelDir = path.join(ROOT, "models/moonshine-streaming-small");
  const walk = (dir) => {
    const out = [];
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) out.push(...walk(full));
      else out.push(full);
    }
    return out;
  };
  for (const file of walk(modelDir)) {
    assert.doesNotMatch(
      file,
      /\.(wav|mp3|ogg|m4a|flac|aac|opus|webm|mp4)$/i,
      `Zero bundled audio files allowed in models/moonshine-streaming-small/: found ${file}`,
    );
  }
  assert.equal(SAMPLE_CLIPS.length, 2);
  assert.equal(new Set(SAMPLE_CLIPS.map((c) => c.url)).size, SAMPLE_CLIPS.length);
  for (const c of SAMPLE_CLIPS) {
    assert.doesNotMatch(c.url, /ted\.wav/, "Do not reference legacy rights-unclear ted.wav");
  }

  const worker = fs.readFileSync(path.join(modelDir, "worker.js"), "utf8");
  assert.match(worker, /@huggingface\/transformers@4\.3\.0/);
  assert.match(worker, /pipeline\("automatic-speech-recognition"/);
  assert.match(worker, /padToFrameMultiple/);
  assert.match(worker, /dtype:\s*"q8"/);
  assert.match(worker, /device:\s*"wasm"/);

  const routes = [
    { rel: "models/moonshine-streaming-small/index.html", canonical: "https://webai.show/models/moonshine-streaming-small/" },
    { rel: "models/moonshine-streaming-small/basics/index.html", canonical: "https://webai.show/models/moonshine-streaming-small/basics/" },
    { rel: "models/moonshine-streaming-small/practical/index.html", canonical: "https://webai.show/models/moonshine-streaming-small/practical/" },
    { rel: "models/moonshine-streaming-small/wild/index.html", canonical: "https://webai.show/models/moonshine-streaming-small/wild/" },
    { rel: "models/moonshine-streaming-small/multi-model/index.html", canonical: "https://webai.show/models/moonshine-streaming-small/multi-model/" },
  ];
  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing exact canonical URL`);
    assert.match(html, /\/web-ai-showcase\/public\/styles\.css/);
    assert.match(html, /createModelLoader/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /pagehide/);
    assert.match(html, /status err|status\.err/);
    // Guard runtime-pin raw token boundary: never follow @huggingface/transformers@4.3.0 with punctuation.
    for (const m of html.matchAll(/@huggingface\/transformers@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`]*)/g)) {
      assert.equal(m[1], "4.3.0", `${rel} has invalid trailing punctuation on runtime pin: ${m[0]}`);
    }
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens, not raw hex`,
      );
    }
  }

  // Basics must include Show the code via lib/show-code.js
  const basicsHtml = fs.readFileSync(path.join(modelDir, "basics/index.html"), "utf8");
  assert.match(basicsHtml, /\/web-ai-showcase\/lib\/show-code\.js/);
  assert.match(basicsHtml, /class="show-code"/);

  // Multi-model must chain VadEngine + MoonshineStreamingEngine with two createModelLoader mounts
  const mmHtml = fs.readFileSync(path.join(modelDir, "multi-model/index.html"), "utf8");
  assert.match(mmHtml, /\/web-ai-showcase\/models\/silero-vad\/vad\.js/);
  assert.match(mmHtml, /VadEngine/);
  assert.match(mmHtml, /MoonshineStreamingEngine/);
  assert.equal([...mmHtml.matchAll(/createModelLoader\(/g)].length, 2);
});
