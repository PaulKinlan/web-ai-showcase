// Unit and structural contract tests for models/granite-docling-258m/ (IBM Granite-Docling 258M).
// Browser-free, network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  docLocToPixelRect,
  docTagsToMarkdown,
  docTagsToSafeHtml,
  parseDocTags,
  parseOtslTable,
} from "../models/granite-docling-258m/docling-core.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

test("parseOtslTable decodes headers, filled cells, and empty cells across rows", () => {
  const otsl = "<ched>Service<ched>Total<nl><fcel>Workers<fcel>$0.00<nl><fcel>Audit<ecel><nl>";
  const rows = parseOtslTable(otsl);
  assert.equal(rows.length, 3);
  assert.equal(rows[0][0].text, "Service");
  assert.equal(rows[0][0].isHeader, true);
  assert.equal(rows[1][1].text, "$0.00");
  assert.equal(rows[2][1].text, "");
});

test("parseDocTags extracts headings, OTSL tables, formulas, and 0..500 bounding boxes", () => {
  const raw =
    "<doctag>" +
    "<section_header_level_1><loc_20><loc_15><loc_320><loc_45>Quarterly Invoice</section_header_level_1>" +
    "<text><loc_20><loc_60><loc_410><loc_82>Bill To: Elena &lt;script&gt;</text>" +
    "<otsl><loc_20><loc_100><loc_480><loc_260><ched>Item<ched>Cost<nl><fcel>Audit<fcel>$1200</otsl>" +
    "<formula><loc_30><loc_280><loc_300><loc_340>E = mc^2</formula>" +
    "<code><loc_24><loc_98><loc_476><loc_386><_JavaScript_>export function hi() {}</code>" +
    "</doctag>";

  const els = parseDocTags(raw);
  assert.equal(els.length, 5);
  assert.equal(els[0].type, "section_header_level_1");
  assert.deepEqual(els[0].box, [20, 15, 320, 45]);
  assert.equal(els[2].category, "table");
  assert.equal(els[2].tableRows.length, 2);
  assert.equal(els[4].lang, "javascript");
  assert.equal(els[4].text, "export function hi() {}");

  const md = docTagsToMarkdown(els);
  assert.match(md, /^# Quarterly Invoice/m);
  assert.match(md, /\| Item \| Cost \|/);
  assert.match(md, /\$\$\nE = mc\^2\n\$\$/);
  assert.match(md, /```javascript\nexport function hi\(\) \{\}\n```/);

  const html = docTagsToSafeHtml(els);
  assert.match(html, /<h2>Quarterly Invoice<\/h2>/);
  assert.match(html, /<table>/);
  assert.doesNotMatch(html, /<script>/, "HTML output must escape untrusted markup");

  const rect = docLocToPixelRect([250, 100, 500, 300], 1000, 500);
  assert.deepEqual(rect, { x: 500, y: 100, w: 500, h: 200 });

  // Truncated trailing unclosed block (max_new_tokens cutoff) is rescued cleanly
  const truncated = parseDocTags(
    "<doctag><section_header_level_1>Title</section_header_level_1><code><loc_10><loc_20><loc_400><loc_300><_JavaScript_>const x = 1;",
  );
  assert.equal(truncated.length, 2);
  assert.equal(truncated[1].type, "code");
  assert.equal(truncated[1].lang, "javascript");
  assert.equal(truncated[1].text, "const x = 1;");
});

test("models/granite-docling-258m pages enforce design tokens, canonical URLs, and 4.3.0 worker pin", () => {
  const worker = readFileSync(join(ROOT, "models/granite-docling-258m/worker.js"), "utf8");
  assert.match(worker, /@huggingface\/transformers@4\.3\.0/);
  assert.match(worker, /onnx-community\/granite-docling-258M-ONNX/);

  for (const rel of [
    "models/granite-docling-258m/index.html",
    "models/granite-docling-258m/basics/index.html",
    "models/granite-docling-258m/practical/index.html",
    "models/granite-docling-258m/wild/index.html",
    "models/granite-docling-258m/multi-model/index.html",
  ]) {
    const html = readFileSync(join(ROOT, rel), "utf8");
    const css = html.match(/<style>([\s\S]*?)<\/style>/)?.[1] || "";
    assert.doesNotMatch(css, /#[0-9a-fA-F]{3,8}\b/, `${rel} CSS must use design tokens only`);
    assert.match(html, /createModelLoader/, `${rel} must use shared createModelLoader`);
    assert.match(html, /rel="canonical"/, `${rel} must declare canonical link`);
  }
});
