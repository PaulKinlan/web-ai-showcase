// Unit and structural contract tests for /showcases/privacy-redactor/ (PP-OCRv5 + DeBERTa PII).
// Browser-free, network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  buildOcrTranscript,
  hitTestRegion,
  isRegionRedacted,
  paddedRect,
  projectSpansToRegions,
  spanHorizontalFraction,
  subBoxForFraction,
  summarizeGroups,
} from "../showcases/privacy-redactor/redactor-core.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

test("buildOcrTranscript joins same-row OCR boxes with spaces and distinct rows with newlines", () => {
  const lines = [
    { text: "Customer Name:", box: { x0: 50, y0: 100, x1: 180, y1: 124 } },
    { text: "Elena Vance", box: { x0: 240, y0: 100, x1: 420, y1: 124 } },
    { text: "Email: elena@northstar.example", box: { x0: 50, y0: 140, x1: 520, y1: 164 } },
  ];
  const { text, segments } = buildOcrTranscript(lines);
  assert.equal(text, "Customer Name: Elena Vance\nEmail: elena@northstar.example");
  assert.equal(segments.length, 3);
  assert.equal(text.slice(segments[0].start, segments[0].end), lines[0].text);
  assert.equal(text.slice(segments[1].start, segments[1].end), lines[1].text);
  assert.equal(text.slice(segments[2].start, segments[2].end), lines[2].text);
});

test("spanHorizontalFraction prefers CTC character timesteps when aligned, else falls back cleanly", () => {
  const lineWithCtc = {
    text: "Email: a@b.co",
    timeSteps: 100,
    chars: Array.from("Email: a@b.co", (ch, idx) => ({ ch, t: 5 + idx * 7, score: 0.99 })),
  };
  const ctcFrac = spanHorizontalFraction(lineWithCtc, 7, 13);
  assert.equal(ctcFrac.method, "ctc");
  assert.ok(ctcFrac.f0 > 0.4 && ctcFrac.f0 < 0.6);
  assert.ok(ctcFrac.f1 > 0.85 && ctcFrac.f1 <= 1);

  const lineNoCtc = { text: "Email: a@b.co" };
  const propFrac = spanHorizontalFraction(lineNoCtc, 7, 13);
  assert.equal(propFrac.method, "proportional");
  assert.ok(Math.abs(propFrac.f0 - 7 / 13) < 1e-6);
  assert.equal(propFrac.f1, 1);
});

test("subBoxForFraction interpolates both {x,y} object quads (PP-OCRv5) and [x,y] tuple quads", () => {
  const objLine = {
    box: { x0: 100, y0: 200, x1: 500, y1: 230 },
    points: [
      { x: 100, y: 200 },
      { x: 500, y: 200 },
      { x: 500, y: 230 },
      { x: 100, y: 230 },
    ],
  };
  assert.deepEqual(subBoxForFraction(objLine, 0.5, 1.0, 960, 600), {
    x: 300,
    y: 200,
    w: 200,
    h: 30,
  });

  const tupleLine = {
    box: { x0: 100, y0: 200, x1: 500, y1: 230 },
    points: [
      [100, 200],
      [500, 200],
      [500, 230],
      [100, 230],
    ],
  };
  assert.deepEqual(subBoxForFraction(tupleLine, 0.5, 1.0, 960, 600), {
    x: 300,
    y: 200,
    w: 200,
    h: 30,
  });
});

test("projectSpansToRegions maps DeBERTa spans across lines into toggleable pixel regions", () => {
  const lines = [
    { text: "Customer: Elena Vance", box: { x0: 40, y0: 100, x1: 440, y1: 124 } },
    { text: "Email: elena@northstar.example", box: { x0: 40, y0: 140, x1: 540, y1: 164 } },
  ];
  const { text, segments } = buildOcrTranscript(lines);
  const nameStart = text.indexOf("Elena Vance");
  const emailStart = text.indexOf("elena@northstar.example");
  const spans = [
    { type: "FIRSTNAME", start: nameStart, end: nameStart + 5, score: 0.96 },
    { type: "EMAIL", start: emailStart, end: emailStart + 23, score: 0.99 },
  ];
  const regions = projectSpansToRegions({
    spans,
    segments,
    imgW: 960,
    imgH: 600,
    groupOf: (t) => (t === "EMAIL" ? "contact" : "person"),
  });
  assert.equal(regions.length, 2);
  assert.equal(regions[0].text, "Elena");
  assert.equal(regions[0].group, "person");
  assert.ok(regions[0].rect.x > 180, "sub-box must start after 'Customer: ' label");
  assert.equal(regions[1].text, "elena@northstar.example");
  assert.equal(regions[1].group, "contact");

  // Confidence + group filtering + manual override
  assert.equal(
    isRegionRedacted(regions[0], { minConfidence: 0.5, disabledGroups: new Set() }),
    true,
  );
  assert.equal(
    isRegionRedacted(regions[0], { minConfidence: 0.5, disabledGroups: new Set(["person"]) }),
    false,
  );
  regions[0].manualOverride = true;
  assert.equal(
    isRegionRedacted(regions[0], { minConfidence: 0.99, disabledGroups: new Set(["person"]) }),
    true,
  );
  regions[0].manualOverride = false;
  assert.equal(
    isRegionRedacted(regions[0], { minConfidence: 0.1, disabledGroups: new Set() }),
    false,
  );

  // Hit testing and padding
  const hit = hitTestRegion(regions, regions[1].rect.x + 10, regions[1].rect.y + 10);
  assert.equal(hit?.id, regions[1].id);
  const pad = paddedRect({ x: 2, y: 2, w: 40, h: 20 }, 10, 960, 600);
  assert.equal(pad.x, 0);
  assert.equal(pad.y, 0);
  assert.equal(pad.w, 52);

  // Group summary
  const summary = summarizeGroups(regions, { minConfidence: 0.5, disabledGroups: new Set() });
  assert.equal(summary.length, 2);
});

test("showcases/privacy-redactor/index.html enforces design-system tokens, shared loaders, and canonical URL", () => {
  const html = readFileSync(join(ROOT, "showcases/privacy-redactor/index.html"), "utf8");
  const js = readFileSync(join(ROOT, "showcases/privacy-redactor/redactor.js"), "utf8");

  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/privacy-redactor\/"/);
  const styleBlock = html.match(/<style>([\s\S]*?)<\/style>/)?.[1] || "";
  assert.doesNotMatch(
    styleBlock,
    /#[0-9a-fA-F]{3,8}\b/,
    "privacy-redactor CSS must use tokens only",
  );
  assert.match(html, /lib\/show-code\.js/);
  assert.match(html, /id="engine-models"/);
  assert.match(html, /<div data-model-pack><\/div>/);
  assert.ok(
    html.indexOf('id="stageCanvas"') < html.indexOf('id="engine-models"'),
    "Redaction canvas workspace must precede Engine & Local Models section",
  );
  assert.ok(
    html.indexOf("<div data-model-pack></div>") < html.indexOf('id="loader-ocr"'),
    "Model pack mount must precede individual loader slots",
  );
  assert.match(js, /createModelLoader/);
  assert.match(js, /createModelPack/);
  assert.match(js, /triggerPrimaryAction/);
  assert.match(js, /PpOcrEngine/);
  assert.match(js, /PIIEngine/);
  assert.doesNotMatch(html, /999px/, "privacy-redactor must not use 999px pill radii");
  assert.doesNotMatch(
    html,
    /id="runBtn"[^>]*\bdisabled\b/,
    "runBtn must start enabled on fresh visit",
  );
  assert.match(
    html,
    /data-no-media-enhance/,
    "file upload must suppress dashed media-input enhancer",
  );
  assert.doesNotMatch(js, /\.innerHTML\s*=/, "redactor.js must never assign innerHTML");

  const jsLines = js.split("\n");
  const showCodeMatches = [
    ...html.matchAll(
      /<details[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/gs,
    ),
  ];
  assert.ok(
    showCodeMatches.length >= 2,
    "privacy-redactor must have exact data-lines show-code blocks",
  );
  for (const [, src, startStr, endStr] of showCodeMatches) {
    assert.equal(src, "./redactor.js");
    const startIdx = Number(startStr) - 1;
    const endIdx = Number(endStr) - 1;
    assert.match(
      jsLines[startIdx],
      /^\s*(?:async\s+)?function\s+\w+\(/,
      `redactor.js:${startStr} must start on function declaration`,
    );
    assert.equal(
      jsLines[endIdx].trim(),
      "}",
      `redactor.js:${endStr} must finish on closing brace`,
    );
  }
});
