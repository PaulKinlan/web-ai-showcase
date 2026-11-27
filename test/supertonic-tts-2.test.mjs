import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  clampSynthOpts,
  computeAudioStats,
  computeWordErrorRate,
  concatAudioClips,
  encodeMonoWav,
  LANGUAGES,
  parseDialogueScript,
  resamplePcm,
  SAMPLE_RATE,
  voiceEmbeddingUrl,
  VOICES,
  wrapLanguageTag,
} from "../models/supertonic-tts-2/supertonic-core.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("Supertonic voice catalog, language wrapping, and option clamping stay within documented bounds", () => {
  assert.equal(VOICES.length, 10);
  assert.equal(LANGUAGES.length, 5);
  assert.equal(
    voiceEmbeddingUrl("M3"),
    "https://huggingface.co/onnx-community/Supertonic-TTS-2-ONNX/resolve/main/voices/M3.bin",
  );
  assert.equal(
    voiceEmbeddingUrl("INVALID"),
    "https://huggingface.co/onnx-community/Supertonic-TTS-2-ONNX/resolve/main/voices/F1.bin",
  );
  assert.equal(wrapLanguageTag("<en>Hello <world>!</en>", "fr"), "<fr>Hello world!</fr>");
  assert.deepEqual(clampSynthOpts({ voice: "F2", lang: "ko", steps: 99, speed: 5 }), {
    voice: "F2",
    lang: "ko",
    steps: 30,
    speed: 1.3,
  });
});

test("Supertonic audio helpers encode valid 44.1 kHz WAV, concatenate clips, and resample cleanly", () => {
  const tone = new Float32Array(SAMPLE_RATE / 2);
  for (let i = 0; i < tone.length; i++) tone[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / SAMPLE_RATE);

  const stats = computeAudioStats(tone);
  assert.equal(stats.finite, true);
  assert.ok(stats.rms > 0.3 && stats.rms < 0.4);
  assert.ok(stats.peak <= 0.501);

  const wav = encodeMonoWav(tone, SAMPLE_RATE);
  assert.equal(wav.byteLength, 44 + tone.length * 2);
  const dv = new DataView(wav);
  assert.equal(dv.getUint32(24, true), SAMPLE_RATE);

  const joined = concatAudioClips([tone, tone], SAMPLE_RATE, 0.25);
  assert.equal(joined.length, tone.length * 2 + Math.round(0.25 * SAMPLE_RATE));

  const resampled = resamplePcm(tone, SAMPLE_RATE, 16000);
  assert.equal(resampled.length, 8000);
});

test("parseDialogueScript and computeWordErrorRate handle multi-speaker scripts and WER accurately", () => {
  const turns = parseDialogueScript(
    "# Comment\nF1 [en]: Hello world!\nM2 [fr]: Bonjour tout le monde.\nPlain fallback line",
  );
  assert.equal(turns.length, 3);
  assert.deepEqual(turns[0], { voice: "F1", lang: "en", text: "Hello world!" });
  assert.deepEqual(turns[1], { voice: "M2", lang: "fr", text: "Bonjour tout le monde." });
  assert.deepEqual(turns[2], { voice: "F1", lang: "en", text: "Plain fallback line" });

  const exact = computeWordErrorRate("The quick fox jumps!", "the quick fox jumps");
  assert.equal(exact.wer, 0);
  assert.equal(exact.matchPct, 100);

  const oneSub = computeWordErrorRate("one two three four", "one two tree four");
  assert.equal(oneSub.edits, 1);
  assert.equal(oneSub.wer, 0.25);
  assert.equal(oneSub.matchPct, 75);
});

test("all 5 Supertonic TTS 2 routes enforce design tokens, canonical URLs, shared loaders, and 4.3.0 pin", () => {
  const worker = fs.readFileSync(path.join(ROOT, "models/supertonic-tts-2/worker.js"), "utf8");
  assert.match(worker, /@huggingface\/transformers@4\.3\.0/);
  assert.match(worker, /pipeline\("text-to-speech"/);

  const routes = [
    "models/supertonic-tts-2/index.html",
    "models/supertonic-tts-2/basics/index.html",
    "models/supertonic-tts-2/practical/index.html",
    "models/supertonic-tts-2/wild/index.html",
    "models/supertonic-tts-2/multi-model/index.html",
  ];
  for (const rel of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/models\/supertonic-tts-2\//);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /createModelLoader/);
    assert.match(html, /class="ladder-nav"/);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens, not raw hex`,
      );
    }
  }
});
