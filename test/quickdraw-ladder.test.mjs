import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  buildDoodleStoryOpener,
  computeEntropyBits,
  evaluateSpeedGuess,
  lookupQuickDrawIcon,
  pickChallengeRounds,
  PRESET_SKETCHES,
  QUICKDRAW_ICONS,
  SPEED_PROMPTS,
  withArticle,
} from "../models/quickdraw-sketch-recognition/studio-core.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("PRESET_SKETCHES and SPEED_PROMPTS have valid multi-stroke normalized geometry", () => {
  const keys = Object.keys(PRESET_SKETCHES);
  assert.ok(keys.length >= 12, "expected at least 12 preset sketches");
  for (const key of keys) {
    const preset = PRESET_SKETCHES[key];
    assert.equal(preset.label, key);
    assert.ok(Array.isArray(preset.strokes) && preset.strokes.length >= 1, `${key} has strokes`);
    for (const s of preset.strokes) {
      assert.ok(Array.isArray(s.pts) && s.pts.length >= 2, `${key} stroke has >= 2 points`);
      for (const [x, y] of s.pts) {
        assert.ok(x >= 0 && x <= 1 && y >= 0 && y <= 1, `${key} point in [0,1]`);
      }
    }
  }
  assert.ok(SPEED_PROMPTS.length >= 15);
  const picked = pickChallengeRounds(6, () => 0.42);
  assert.equal(picked.length, 6);
  assert.equal(new Set(picked).size, 6, "challenge rounds must be distinct");
});

test("lookupQuickDrawIcon returns clean SVG and emoji for curated and fallback labels", () => {
  assert.ok(Object.keys(QUICKDRAW_ICONS).length >= 100);
  const star = lookupQuickDrawIcon("star");
  assert.equal(star.emoji, "⭐");
  assert.equal(star.curated, true);
  assert.match(star.svg, /^<svg xmlns="http:\/\/www\.w3\.org\/2000\/svg" viewBox="0 0 24 24"/);
  assert.match(star.svg, /<\/svg>$/);

  const unknown = lookupQuickDrawIcon("obscure <script> doodle");
  assert.equal(unknown.curated, false);
  assert.equal(unknown.emoji, "✏️");
  assert.doesNotMatch(unknown.svg, /<script>/);
});

test("evaluateSpeedGuess enforces casual (Top-3) vs strict (Top-1) thresholds", () => {
  const top = [
    { label: "triangle", prob: 0.55 },
    { label: "star", prob: 0.25 },
    { label: "crown", prob: 0.05 },
  ];
  const casual = evaluateSpeedGuess(top, "star", { strictTop1: false, minProb: 0.08 });
  assert.equal(casual.matched, true);
  assert.equal(casual.rank, 2);

  const strict = evaluateSpeedGuess(top, "star", { strictTop1: true, minProb: 0.08 });
  assert.equal(strict.matched, false);
  assert.equal(strict.rank, 2);

  const lowProb = evaluateSpeedGuess(top, "crown", { strictTop1: false, minProb: 0.08 });
  assert.equal(lowProb.matched, false);
});

test("computeEntropyBits and buildDoodleStoryOpener format clean diagnostics and openers", () => {
  const certain = computeEntropyBits([{ label: "star", prob: 1 }]);
  assert.equal(certain, 0);
  const uniform4 = computeEntropyBits([
    { label: "a", prob: 0.25 },
    { label: "b", prob: 0.25 },
    { label: "c", prob: 0.25 },
    { label: "d", prob: 0.25 },
  ]);
  assert.equal(uniform4, 2);

  assert.equal(withArticle("apple"), "an apple");
  assert.equal(withArticle("cat"), "a cat");
  assert.equal(withArticle("The Eiffel Tower"), "The Eiffel Tower");

  const opener = buildDoodleStoryOpener(["cat", "star", "house"], "bedtime");
  assert.match(opener, /cat/);
  assert.match(opener, /star/);
  assert.match(opener, /house/);
});

test("all 5 QuickDraw routes preserve design tokens, shared loader, and ladder links", () => {
  const routes = [
    "models/quickdraw-sketch-recognition/index.html",
    "models/quickdraw-sketch-recognition/basics/index.html",
    "models/quickdraw-sketch-recognition/practical/index.html",
    "models/quickdraw-sketch-recognition/wild/index.html",
    "models/quickdraw-sketch-recognition/multi-model/index.html",
  ];
  for (const rel of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /public\/styles\.css/, `${rel} uses shared styles.css`);
    assert.match(html, /createModelLoader/, `${rel} uses createModelLoader`);
    assert.match(html, /class="ladder-nav"/, `${rel} includes ladder-nav`);
    // Inspect CSS <style> blocks for zero raw hex colors
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens, not raw hex`,
      );
    }
  }
});
