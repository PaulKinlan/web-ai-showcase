// Unit and structural contract tests for /showcases/voice-deck/
// (Tactile Voice Memo Cassette Deck: Silero VAD + Moonshine ASR + Kokoro TTS).
// Browser-free, network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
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
  TONE_PRESETS,
  TOTAL_DECK_SIZE_MB,
  TTS_SIZE_MB,
} from "../showcases/voice-deck/deck-core.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

test("computeSpoolRadii conserves cross-sectional tape area across progress 0..1", () => {
  const start = computeSpoolRadii(0, 16, 46);
  const mid = computeSpoolRadii(0.5, 16, 46);
  const end = computeSpoolRadii(1, 16, 46);

  assert.equal(start.left, 46);
  assert.equal(start.right, 16);
  assert.equal(end.left, 16);
  assert.equal(end.right, 46);
  assert.ok(Math.abs(mid.left - mid.right) < 1e-6, "reels equal radius at midpoint");

  const areaStart = start.left ** 2 + start.right ** 2;
  const areaMid = mid.left ** 2 + mid.right ** 2;
  const areaEnd = end.left ** 2 + end.right ** 2;
  assert.ok(Math.abs(areaStart - areaMid) < 1e-4);
  assert.ok(Math.abs(areaStart - areaEnd) < 1e-4);
});

test("resampleLinear, concatPcmWithPause, encodeMonoWav, and computeWaveformPeaks produce valid audio", () => {
  // 24 kHz -> 16 kHz linear resample preserves duration
  const sr24 = new Float32Array(24000);
  for (let i = 0; i < sr24.length; i++) sr24[i] = Math.sin((2 * Math.PI * 440 * i) / 24000);
  const sr16 = resampleLinear(sr24, 24000, 16000);
  assert.equal(sr16.length, 16000);
  assert.ok(sr16.every((v) => Number.isFinite(v) && Math.abs(v) <= 1.001));

  // Stitching 2 chunks with pause + edge pad
  const a = new Float32Array(8000).fill(0.5);
  const b = new Float32Array(8000).fill(-0.5);
  const joined = concatPcmWithPause([a, b], 16000, 0.5, 0.25);
  assert.equal(joined.length, 4000 + 8000 + 8000 + 8000 + 4000);
  assert.equal(joined[0], 0);
  assert.equal(joined[4000], 0.5);
  assert.equal(joined[12000], 0);
  assert.equal(joined[20000], -0.5);

  // RIFF WAVE encoding header check
  const wav = encodeMonoWav(joined, 16000);
  assert.equal(wav.byteLength, 44 + joined.length * 2);
  const tag = new TextDecoder().decode(new Uint8Array(wav, 0, 4));
  assert.equal(tag, "RIFF");
  const dv = new DataView(wav);
  assert.equal(dv.getUint32(24, true), 16000);

  // Waveform peaks normalized to [0..1]
  const peaks = computeWaveformPeaks(joined, 32);
  assert.equal(peaks.length, 32);
  assert.equal(Math.max(...peaks), 1);
  assert.equal(peaks[0], 0);
});

test("sliceVadSegments merges tiny gaps, pads onsets, and formats timecode + markdown cleanly", () => {
  const pcm = new Float32Array(16000 * 5); // 5 seconds
  const slices = sliceVadSegments(
    pcm,
    [
      { start: 0.4, end: 1.5 },
      { start: 1.6, end: 2.2 }, // within 0.25s mergeGapSec -> merged into 0.4..2.2
      { start: 3.1, end: 4.3 },
    ],
    { padSec: 0.1, mergeGapSec: 0.25, rate: 16000 },
  );
  assert.equal(slices.length, 2);
  assert.equal(slices[0].start, 0.4);
  assert.equal(slices[0].end, 2.2);
  assert.ok(slices[0].pcm.length >= Math.round(1.9 * 16000));
  assert.equal(slices[1].start, 3.1);
  assert.equal(slices[1].end, 4.3);

  assert.equal(formatTimecode(0), "00:00.0");
  assert.equal(formatTimecode(65.38), "01:05.3");

  const md = formatTranscriptMarkdown(
    TAPE_PRESETS.design.title,
    [{ start: 0.4, end: 2.2, text: "Move the cassette reels closer." }],
    { durationSec: 5.0, speechRatio: 0.62 },
  );
  assert.match(md, /^# Studio Note #04/);
  assert.match(md, /62% speech/);
  assert.match(md, /\[00:00\.4 – 00:02\.2\]/);
});

test("showcases/voice-deck/ enforces design-system tokens, shared loaders, show-code, and canonical URL", () => {
  const html = readFileSync(join(ROOT, "showcases/voice-deck/index.html"), "utf8");
  const cssFile = readFileSync(join(ROOT, "showcases/voice-deck/styles.css"), "utf8");
  const js = readFileSync(join(ROOT, "showcases/voice-deck/deck.js"), "utf8");
  const core = readFileSync(join(ROOT, "showcases/voice-deck/deck-core.mjs"), "utf8");

  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/voice-deck\/"/);
  assert.match(html, /href="styles\.css"/);
  const styleBlock = html.match(/<style>([\s\S]*?)<\/style>/)?.[1] || "";
  assert.doesNotMatch(styleBlock, /#[0-9a-fA-F]{3,8}\b/, "voice-deck CSS must use tokens only");
  const strippedCss = cssFile.replace(/\/\*[\s\S]*?\*\//g, "");
  assert.doesNotMatch(strippedCss, /#[0-9a-fA-F]{3,8}\b/, "styles.css must use tokens only");
  assert.doesNotMatch(strippedCss, /999px/, "styles.css must avoid 999px pill clutter");
  assert.match(strippedCss, /min-block-size:\s*44px/);
  assert.match(html, /class="show-code"/);
  assert.match(js, /lib\/show-code\.js/);
  assert.match(js, /createModelLoader/);
  assert.match(js, /createModelPack/);
  assert.match(js, /triggerPrimaryAction/);
  assert.match(js, /TOTAL_DECK_SIZE_MB/);
  assert.match(js, /TTS_SIZE_MB/);
  assert.equal(TOTAL_DECK_SIZE_MB, 162);
  assert.equal(TTS_SIZE_MB, 92);
  assert.ok(CASTING_VOICES.length >= 6);
  assert.ok(TONE_PRESETS.length >= 4);
  assert.deepEqual(parseScreenplayLines("Line one\n\n  Line two  \n"), ["Line one", "Line two"]);
  assert.doesNotMatch(js, /\.innerHTML\s*=/, "deck.js must never assign innerHTML");
  assert.doesNotMatch(js, /#[0-9a-fA-F]{3,8}\b/, "deck.js must not contain raw hex literals");
  assert.match(js, /VadEngine/);
  assert.match(js, /MoonshineEngine/);
  assert.match(js, /KokoroEngine/);

  const fileLineMap = {
    "./deck-core.mjs": core.split("\n"),
    "./deck.js": js.split("\n"),
  };
  const showCodeMatches = [
    ...html.matchAll(
      /<details[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/gs,
    ),
  ];
  assert.equal(showCodeMatches.length, 3);
  for (const [, src, startStr, endStr] of showCodeMatches) {
    const lines = fileLineMap[src];
    assert.ok(lines, `unexpected show-code data-src: ${src}`);
    const startIdx = Number(startStr) - 1;
    const endIdx = Number(endStr) - 1;
    assert.match(lines[startIdx], /^export (async )?(function|class) /);
    assert.equal(lines[endIdx].trim(), "}");
  }
});
