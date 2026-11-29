// Unit and structural contract tests for /showcases/doc-scanner/
// (Tactile Document-to-Markdown & Table Scanner: PP-OCRv5 Mobile + Table Transformer Structure v1.1).
// Browser-free, network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  detectTableCropRegion,
  DOCUMENT_PRESETS,
  escapeCsvField,
  formatCsv,
  formatMarkdown,
  formatStructuredJson,
  hitTestElement,
  OCR_MODEL_ID,
  PRESET_HEIGHT,
  PRESET_WIDTH,
  reconstructDocument,
  renderDocumentPreset,
  TABLE_MODEL_ID,
} from "../showcases/doc-scanner/scanner-core.mjs";
import { OcrStageClient, TableStageClient } from "../showcases/doc-scanner/scanner.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

function createMockCanvas2dContext() {
  const texts = [];
  const noop = () => {};
  return {
    texts,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    font: "",
    textAlign: "left",
    textBaseline: "alphabetic",
    save: noop,
    restore: noop,
    fillRect: noop,
    strokeRect: noop,
    beginPath: noop,
    moveTo: noop,
    lineTo: noop,
    stroke: noop,
    fillText(text, x, y) {
      texts.push({ text: String(text), x, y });
    },
  };
}

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    postMessage(msg, transfer) {
      posted.push({ msg, transfer });
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of [...(listeners.get(type) || [])]) fn(payload);
    },
  };
}

function parseWebpDimensions(buf) {
  assert.equal(buf.subarray(0, 4).toString("ascii"), "RIFF", "thumbnail must have RIFF header");
  assert.equal(buf.subarray(8, 12).toString("ascii"), "WEBP", "thumbnail must have WEBP signature");
  const chunk = buf.subarray(12, 16).toString("ascii");
  if (chunk === "VP8 ") {
    return {
      width: buf.readUInt16LE(26) & 0x3fff,
      height: buf.readUInt16LE(28) & 0x3fff,
    };
  }
  if (chunk === "VP8L") {
    const bits = buf.readUInt32LE(21);
    return {
      width: (bits & 0x3fff) + 1,
      height: ((bits >> 14) & 0x3fff) + 1,
    };
  }
  if (chunk === "VP8X") {
    return {
      width: (buf[24] | (buf[25] << 8) | (buf[26] << 16)) + 1,
      height: (buf[27] | (buf[28] << 8) | (buf[29] << 16)) + 1,
    };
  }
  throw new Error(`Unsupported WebP chunk type: ${chunk}`);
}

test("all 4 procedural document presets render cleanly onto Canvas 2D with expected headings and tabular text", () => {
  assert.equal(DOCUMENT_PRESETS.length, 4);
  assert.equal(PRESET_WIDTH, 960);
  assert.equal(PRESET_HEIGHT, 640);

  for (const preset of DOCUMENT_PRESETS) {
    const ctx = createMockCanvas2dContext();
    renderDocumentPreset(ctx, preset.id, PRESET_WIDTH, PRESET_HEIGHT);
    assert.ok(
      ctx.texts.length >= 18,
      `${preset.id} must draw header, metadata, table cells, and footer`,
    );
    assert.ok(
      ctx.texts.some((t) =>
        t.text.toLowerCase().includes(preset.label.split(" ")[0].toLowerCase())
      ),
      `${preset.id} must draw its document title`,
    );
  }
});

test("reconstructDocument separates prose from neural table grid, detects headers, and joins multi-fragment cells", () => {
  const ocrLines = [
    // Prose above
    {
      text: "Q4 Cloud Infrastructure Report",
      box: { x0: 48, y0: 56, x1: 480, y1: 92 },
      recScore: 0.99,
    },
    { text: "Period: Oct-Dec 2026", box: { x0: 48, y0: 110, x1: 260, y1: 132 }, recScore: 0.97 },
    // Table header row (y: 185..238)
    { text: "Region", box: { x0: 66, y0: 202, x1: 140, y1: 222 }, recScore: 0.99 },
    { text: "Compute", box: { x0: 360, y0: 202, x1: 445, y1: 222 }, recScore: 0.98 },
    { text: "Spend", box: { x0: 760, y0: 202, x1: 840, y1: 222 }, recScore: 0.99 },
    // Table body row 1 (y: 238..296) — intentionally split into two fragments in col 0
    { text: "US-East", box: { x0: 66, y0: 256, x1: 145, y1: 278 }, recScore: 0.96 },
    { text: "(VA)", box: { x0: 152, y0: 256, x1: 196, y1: 278 }, recScore: 0.94 },
    { text: "148 nodes", box: { x0: 360, y0: 256, x1: 460, y1: 278 }, recScore: 0.98 },
    { text: "$68,400", box: { x0: 760, y0: 256, x1: 860, y1: 278 }, recScore: 0.99 },
    // Table body row 2 (y: 296..354) — includes pipe char to test Markdown escaping
    { text: "EU-West | IE", box: { x0: 66, y0: 314, x1: 198, y1: 336 }, recScore: 0.95 },
    { text: "112 nodes", box: { x0: 360, y0: 314, x1: 460, y1: 336 }, recScore: 0.97 },
    { text: "$51,900", box: { x0: 760, y0: 314, x1: 860, y1: 336 }, recScore: 0.99 },
    // Prose below
    {
      text: "Note: Local WASM cut egress by 34%.",
      box: { x0: 48, y0: 410, x1: 440, y1: 432 },
      recScore: 0.98,
    },
  ];

  const tableBoxes = [
    { label: "table", score: 0.99, box: { xmin: 48, ymin: 184, xmax: 900, ymax: 356 } },
    {
      label: "table column header",
      score: 0.96,
      box: { xmin: 48, ymin: 184, xmax: 900, ymax: 238 },
    },
    { label: "table row", score: 0.98, box: { xmin: 48, ymin: 184, xmax: 900, ymax: 238 } },
    { label: "table row", score: 0.97, box: { xmin: 48, ymin: 238, xmax: 900, ymax: 296 } },
    { label: "table row", score: 0.97, box: { xmin: 48, ymin: 296, xmax: 900, ymax: 356 } },
    // Duplicate slightly overlapping row query should be deduplicated by 1-D NMS
    { label: "table row", score: 0.61, box: { xmin: 50, ymin: 240, xmax: 896, ymax: 294 } },
    { label: "table column", score: 0.98, box: { xmin: 48, ymin: 184, xmax: 300, ymax: 356 } },
    { label: "table column", score: 0.97, box: { xmin: 300, ymin: 184, xmax: 600, ymax: 356 } },
    { label: "table column", score: 0.98, box: { xmin: 600, ymin: 184, xmax: 900, ymax: 356 } },
  ];

  const doc = reconstructDocument(ocrLines, tableBoxes, { imgWidth: 960, imgHeight: 640 });
  assert.equal(doc.table.source, "neural");
  assert.equal(doc.table.rows.length, 3);
  assert.equal(doc.table.cols.length, 3);
  assert.deepEqual(doc.table.headerRows, [0]);
  assert.equal(doc.proseBefore.length, 2);
  assert.equal(doc.proseBefore[0].role, "heading");
  assert.equal(doc.proseAfter.length, 1);
  assert.equal(doc.table.grid[1][0].text, "US-East (VA)");
  assert.equal(doc.table.grid[1][2].text, "$68,400");
  assert.equal(doc.stats.filledCells, 9);

  // Markdown exporter
  const md = formatMarkdown(doc);
  assert.match(md, /^# Q4 Cloud Infrastructure Report/);
  assert.match(md, /\| Region\s+\| Compute\s+\| Spend\s+\|/);
  assert.match(md, /\| ---+/);
  assert.match(md, /EU-West \\\| IE/, "literal pipes inside cells must be escaped in GFM");
  assert.match(md, /Note: Local WASM cut egress by 34%\.$/);

  // RFC 4180 CSV exporter (commas, quotes & formula-injection neutralization)
  const csv = formatCsv(doc);
  const csvLines = csv.split("\r\n");
  assert.equal(csvLines[0], "Region,Compute,Spend");
  assert.equal(csvLines[1], 'US-East (VA),148 nodes,"$68,400"');
  assert.equal(escapeCsvField('Hello, "World"'), '"Hello, ""World"""');
  assert.equal(escapeCsvField("Line1\nLine2"), '"Line1\nLine2"');
  // Formula injection neutralized while preserving signed numeric cells
  assert.equal(escapeCsvField("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvField("@cmd|'/C calc'"), "'@cmd|'/C calc'");
  assert.equal(escapeCsvField("+cmd|calc"), "'+cmd|calc");
  assert.equal(escapeCsvField("-cmd|calc"), "'-cmd|calc");
  assert.equal(escapeCsvField("\tleading"), "'\tleading");
  assert.equal(escapeCsvField("\rcr"), '"\'\rcr"');
  assert.equal(escapeCsvField("-12.50"), "-12.50");
  assert.equal(escapeCsvField("+4.2%"), "+4.2%");
  assert.equal(escapeCsvField("+ 24.1%"), "+ 24.1%");

  // Structured JSON exporter
  const parsed = JSON.parse(formatStructuredJson(doc));
  assert.equal(parsed.schema, "webai.doc-scanner.v1");
  assert.equal(parsed.models.ocr, OCR_MODEL_ID);
  assert.equal(parsed.models.tableStructure, TABLE_MODEL_ID);
  assert.equal(parsed.table.cells.length, 9);
  assert.equal(parsed.prose.length, 3);

  // Bidirectional hitTestElement
  const cellHit = hitTestElement(780, 265, doc);
  assert.equal(cellHit?.kind, "cell");
  assert.equal(cellHit?.id, "R2C3");
  assert.equal(cellHit?.text, "$68,400");

  const proseHit = hitTestElement(120, 72, doc);
  assert.equal(proseHit?.kind, "prose");
  assert.equal(proseHit?.text, "Q4 Cloud Infrastructure Report");

  assert.equal(hitTestElement(955, 635, doc), null);
});

test("reconstructDocument falls back cleanly on borderless tables, pure prose, and wide multi-column OCR lines", () => {
  // 1. Borderless receipt with NO Table Transformer boxes -> geometric fallback grid
  const borderlessOcr = [
    { text: "NORTHSIDE COFFEE", box: { x0: 40, y0: 24, x1: 300, y1: 54 }, recScore: 0.99 },
    { text: "Item", box: { x0: 40, y0: 90, x1: 110, y1: 112 }, recScore: 0.98 },
    { text: "Price", box: { x0: 360, y0: 90, x1: 430, y1: 112 }, recScore: 0.98 },
    { text: "Espresso", box: { x0: 40, y0: 130, x1: 150, y1: 152 }, recScore: 0.97 },
    { text: "$4.20", box: { x0: 360, y0: 130, x1: 430, y1: 152 }, recScore: 0.99 },
    { text: "Croissant", box: { x0: 40, y0: 170, x1: 160, y1: 192 }, recScore: 0.96 },
    { text: "$4.75", box: { x0: 360, y0: 170, x1: 430, y1: 192 }, recScore: 0.99 },
  ];
  const fallbackDoc = reconstructDocument(borderlessOcr, [], { imgWidth: 500, imgHeight: 300 });
  assert.equal(fallbackDoc.table?.source, "fallback");
  assert.equal(fallbackDoc.table?.rows.length, 3);
  assert.equal(fallbackDoc.table?.cols.length, 2);
  assert.equal(fallbackDoc.table?.grid[1][0].text, "Espresso");
  assert.equal(fallbackDoc.table?.grid[1][1].text, "$4.20");
  assert.equal(fallbackDoc.proseBefore[0].text, "NORTHSIDE COFFEE");

  // 2. Pure prose document -> table is null, CSV still exports lines cleanly
  const proseOnly = reconstructDocument(
    [
      { text: "Meeting Summary", box: { x0: 40, y0: 30, x1: 280, y1: 60 }, recScore: 0.99 },
      {
        text: "All checks passed on device.",
        box: { x0: 40, y0: 90, x1: 340, y1: 112 },
        recScore: 0.97,
      },
    ],
    [],
  );
  assert.equal(proseOnly.table, null);
  assert.equal(proseOnly.prose.length, 2);
  assert.match(formatCsv(proseOnly), /^Line,Role,Text\r\n1,heading,Meeting Summary/);

  // 3. Wide OCR line spanning 2 neural columns splits across columns using CTC timesteps
  const wideText = "Espresso  $4.20";
  const chars = Array.from(wideText, (ch, idx) => ({ char: ch, step: idx * 6, prob: 0.99 }));
  const splitDoc = reconstructDocument(
    [{
      text: wideText,
      box: { x0: 50, y0: 110, x1: 420, y1: 134 },
      chars,
      timeSteps: 100,
      recScore: 0.98,
    }],
    [
      { label: "table row", score: 0.95, box: { xmin: 40, ymin: 50, xmax: 450, ymax: 100 } },
      { label: "table row", score: 0.95, box: { xmin: 40, ymin: 100, xmax: 450, ymax: 150 } },
      { label: "table column", score: 0.95, box: { xmin: 40, ymin: 50, xmax: 240, ymax: 150 } },
      { label: "table column", score: 0.95, box: { xmin: 240, ymin: 50, xmax: 450, ymax: 150 } },
    ],
  );
  assert.equal(splitDoc.table.grid[1][0].text, "Espresso");
  assert.equal(splitDoc.table.grid[1][1].text, "$4.20");
});

test("detectTableCropRegion isolates a bordered sub-page table and returns null for full-bleed or blank pages", () => {
  const W = 400;
  const H = 300;
  const rgba = new Uint8ClampedArray(W * H * 4).fill(255);

  const paintRect = (x0, y0, x1, y1, v) => {
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const p = (y * W + x) * 4;
        rgba[p] = v;
        rgba[p + 1] = v;
        rgba[p + 2] = v;
      }
    }
  };

  // Blank white page -> null
  assert.equal(detectTableCropRegion(rgba, W, H), null);

  // Header text + thin divider (y=20..60), clean gap (61..94), bordered table (y=95..220), footer (y=255..270)
  paintRect(20, 26, 180, 40, 20); // title
  paintRect(20, 56, 380, 58, 180); // thin header divider
  paintRect(20, 95, 380, 120, 30); // dark table header band
  paintRect(20, 120, 22, 220, 80); // left border
  paintRect(378, 120, 380, 220, 80); // right border
  paintRect(20, 170, 380, 172, 160); // mid row rule
  paintRect(20, 218, 380, 220, 80); // bottom border
  paintRect(20, 258, 220, 268, 40); // footer text

  const crop = detectTableCropRegion(rgba, W, H);
  assert.ok(crop, "must detect sub-page bordered table region");
  assert.ok(crop.y > 60 && crop.y <= 95, `crop.y (${crop.y}) must exclude header block`);
  assert.ok(
    crop.y + crop.height >= 220 && crop.y + crop.height < 258,
    "crop bottom must exclude footer block",
  );

  // Fully transparent PNG buffer (rgba = 0) composites over white -> null (never treated as black ink)
  const transparent = new Uint8ClampedArray(W * H * 4);
  assert.equal(detectTableCropRegion(transparent, W, H), null);
  // Truncated / invalid dimensions fail closed cleanly
  assert.equal(detectTableCropRegion(new Uint8ClampedArray(100), W, H), null);
  assert.equal(detectTableCropRegion(rgba, NaN, H), null);
});

test("reconstructDocument re-indexes ocrLines.assignment.targetId when pruning empty phantom columns", () => {
  const doc = reconstructDocument(
    [
      { text: "A", box: { x0: 50, y0: 60, x1: 110, y1: 82 }, recScore: 0.99 },
      { text: "C", box: { x0: 360, y0: 60, x1: 420, y1: 82 }, recScore: 0.99 },
      { text: "1", box: { x0: 50, y0: 110, x1: 110, y1: 132 }, recScore: 0.99 },
      { text: "3", box: { x0: 360, y0: 110, x1: 420, y1: 132 }, recScore: 0.99 },
    ],
    [
      { label: "table row", score: 0.98, box: { xmin: 40, ymin: 50, xmax: 450, ymax: 95 } },
      { label: "table row", score: 0.98, box: { xmin: 40, ymin: 95, xmax: 450, ymax: 145 } },
      { label: "table column", score: 0.98, box: { xmin: 40, ymin: 50, xmax: 160, ymax: 145 } },
      { label: "table column", score: 0.92, box: { xmin: 160, ymin: 50, xmax: 300, ymax: 145 } }, // empty phantom
      { label: "table column", score: 0.98, box: { xmin: 300, ymin: 50, xmax: 450, ymax: 145 } },
    ],
  );
  assert.equal(doc.table.cols.length, 2);
  assert.equal(doc.table.grid[0][1].id, "R1C2");
  assert.equal(doc.table.grid[1][1].id, "R2C2");
  assert.equal(doc.ocrLines[1].assignment.targetId, "R1C2");
  assert.equal(doc.ocrLines[3].assignment.targetId, "R2C2");
});

test("OcrStageClient and TableStageClient serialize concurrent recognize() calls and close queued bitmaps on dispose()", async () => {
  // 1. OcrStageClient serialization
  const ocrWorkers = [];
  const ocr = new OcrStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      ocrWorkers.push(w);
      return w;
    },
  });
  const ocrLoad = ocr.load();
  ocrWorkers[0].emit("message", { data: { type: "ready", device: "wasm", dictSize: 18383 } });
  await ocrLoad;

  const bmp1 = {
    id: 1,
    closed: false,
    close() {
      this.closed = true;
    },
  };
  const bmp2 = {
    id: 2,
    closed: false,
    close() {
      this.closed = true;
    },
  };
  const r1 = ocr.recognize(bmp1, { limit: 960 });
  const r2 = ocr.recognize(bmp2, { limit: 960 });

  // Only ONE { type: "run" } may be posted while the first is in-flight
  const runsBefore = ocrWorkers[0].posted.filter((p) => p.msg.type === "run");
  assert.equal(runsBefore.length, 1);
  assert.equal(runsBefore[0].msg.bitmap, bmp1);

  // Settle #1 -> #2 dispatches immediately afterwards
  ocrWorkers[0].emit("message", {
    data: { type: "result", id: runsBefore[0].msg.id, lines: [], totalMs: 12 },
  });
  const res1 = await r1;
  assert.equal(res1.totalMs, 12);
  const runsAfter = ocrWorkers[0].posted.filter((p) => p.msg.type === "run");
  assert.equal(runsAfter.length, 2);
  assert.equal(runsAfter[1].msg.bitmap, bmp2);

  // Queue #3 while #2 is in-flight, then dispose() -> both #2 and #3 reject and bmp3 is closed
  const bmp3 = {
    id: 3,
    closed: false,
    close() {
      this.closed = true;
    },
  };
  const r3 = ocr.recognize(bmp3, { limit: 960 });
  assert.equal(ocrWorkers[0].posted.filter((p) => p.msg.type === "run").length, 2);
  const disp = ocr.dispose();
  ocrWorkers[0].emit("message", { data: { type: "disposed" } });
  await disp;
  await assert.rejects(r2, /released from memory/);
  await assert.rejects(r3, /released from memory/);
  assert.equal(bmp3.closed, true, "queued bitmap must be closed when disposed before dispatch");

  // 2. TableStageClient serialization
  const tblWorkers = [];
  const tbl = new TableStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      tblWorkers.push(w);
      return w;
    },
  });
  const tblLoad = tbl.load();
  tblWorkers[0].emit("message", {
    data: { type: "ready", device: "wasm", modelId: TABLE_MODEL_ID },
  });
  await tblLoad;

  const t1 = tbl.recognize("data:image/png;base64,MQ==", 0.25);
  const t2 = tbl.recognize("data:image/png;base64,Mg==", 0.25);
  const tRunsBefore = tblWorkers[0].posted.filter((p) => p.msg.type === "run");
  assert.equal(tRunsBefore.length, 1);

  tblWorkers[0].emit("message", {
    data: { type: "result", id: tRunsBefore[0].msg.id, parts: [], ms: 20 },
  });
  const tres1 = await t1;
  assert.equal(tres1.ms, 20);
  const tRunsAfter = tblWorkers[0].posted.filter((p) => p.msg.type === "run");
  assert.equal(tRunsAfter.length, 2);

  tblWorkers[0].emit("message", {
    data: { type: "result", id: tRunsAfter[1].msg.id, parts: [], ms: 25 },
  });
  const tres2 = await t2;
  assert.equal(tres2.ms, 25);
});

test("OcrStageClient coalesces load(), handles error/messageerror with worker-identity guard, and rejects pending on dispose()", async () => {
  const spawned = [];
  const client = new OcrStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  // Concurrent loads coalesce into ONE { type: "load" } message
  const l1 = client.load();
  const l2 = client.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((p) => p.msg.type === "load").length, 1);

  // Worker error terminates worker & rejects both load promises
  spawned[0].emit("error", { message: "ORT WASM init failed" });
  await assert.rejects(l1, /ORT WASM init failed/);
  await assert.rejects(l2, /ORT WASM init failed/);
  assert.equal(spawned[0].terminated, true);
  assert.equal(client.worker, null);
  assert.equal(client.ready, false);

  // Retry spawns worker #2 cleanly; stale events from worker #1 are ignored
  const retryP = client.load();
  assert.equal(spawned.length, 2);
  spawned[0].emit("error", { message: "late stale error" });
  assert.equal(client.worker, spawned[1], "stale worker error must not kill active worker #2");
  spawned[1].emit("message", { data: { type: "ready", device: "wasm", dictSize: 18383 } });
  const info = await retryP;
  assert.equal(info.device, "wasm");
  assert.equal(client.ready, true);

  // Subsequent load() sends zero extra messages
  await client.load();
  assert.equal(spawned[1].posted.filter((p) => p.msg.type === "load").length, 1);

  // messageerror during recognize() terminates worker and rejects
  const fakeBmp = {
    closed: false,
    close() {
      this.closed = true;
    },
  };
  const recP = client.recognize(fakeBmp, { limit: 960 });
  spawned[1].emit("messageerror", {});
  await assert.rejects(recP, /unreadable message/);
  assert.equal(spawned[1].terminated, true);
  assert.equal(client.worker, null);

  // Reload + dispose() mid-inference rejects pending promise and terminates worker
  const l3 = client.load();
  spawned[2].emit("message", { data: { type: "ready", device: "wasm", dictSize: 18383 } });
  await l3;
  const inflight = client.recognize({ close() {} });
  const disposeP = client.dispose();
  spawned[2].emit("message", { data: { type: "disposed" } });
  await disposeP;
  await assert.rejects(inflight, /released from memory/);
  assert.equal(spawned[2].terminated, true);
  assert.equal(client.ready, false);
});

test("TableStageClient coalesces load(), handles error/messageerror with worker-identity guard, and rejects pending on dispose()", async () => {
  const spawned = [];
  const client = new TableStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = client.load();
  const l2 = client.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((p) => p.msg.type === "load").length, 1);

  spawned[0].emit("error", { message: "DETR session failed" });
  await assert.rejects(l1, /DETR session failed/);
  await assert.rejects(l2, /DETR session failed/);
  assert.equal(spawned[0].terminated, true);
  assert.equal(client.worker, null);

  const retry = client.load();
  assert.equal(spawned.length, 2);
  spawned[0].emit("messageerror", {});
  assert.equal(client.worker, spawned[1], "stale worker messageerror must be ignored");
  spawned[1].emit("message", { data: { type: "ready", device: "wasm", modelId: TABLE_MODEL_ID } });
  const info = await retry;
  assert.equal(info.modelId, TABLE_MODEL_ID);
  assert.equal(client.ready, true);

  await client.load();
  assert.equal(spawned[1].posted.filter((p) => p.msg.type === "load").length, 1);

  const runP = client.recognize("data:image/png;base64,AA==", 0.25);
  spawned[1].emit("messageerror", {});
  await assert.rejects(runP, /unreadable message/);
  assert.equal(spawned[1].terminated, true);

  const l3 = client.load();
  spawned[2].emit("message", { data: { type: "ready", device: "wasm", modelId: TABLE_MODEL_ID } });
  await l3;
  const inflight = client.recognize("data:image/png;base64,AA==", 0.25);
  const disposeP = client.dispose();
  const dispMsg = spawned[2].posted.find((p) => p.msg.type === "dispose");
  spawned[2].emit("message", { data: { type: "disposed", id: dispMsg?.msg?.id } });
  await disposeP;
  await assert.rejects(inflight, /released from memory/);
  assert.equal(spawned[2].terminated, true);
  assert.equal(client.ready, false);
});

test("showcases/doc-scanner/ enforces design tokens, exact data-lines, reused workers, a11y, canonical URL, and 3:2 WebP thumbnail", () => {
  const dir = join(ROOT, "showcases/doc-scanner");
  const files = readdirSync(dir);
  assert.ok(
    !files.includes("worker.js"),
    "must reuse existing model workers rather than duplicating worker.js",
  );

  const html = readFileSync(join(dir, "index.html"), "utf8");
  const js = readFileSync(join(dir, "scanner.js"), "utf8");
  const core = readFileSync(join(dir, "scanner-core.mjs"), "utf8");

  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/doc-scanner\/"/);
  assert.match(html, /<main[\s>]/, "index.html must include <main> landmark");
  assert.match(html, /min-block-size:\s*44px/, "index.html must enforce >=44px tap targets");
  assert.match(html, /lib\/show-code\.js/, "index.html must wire lib/show-code.js");
  assert.match(
    html,
    /id="engine-models"/,
    "index.html must include quiet Engine & Local Models section",
  );
  assert.match(
    html,
    /<div data-model-pack><\/div>/,
    "index.html must include explicit model-pack mount",
  );
  assert.ok(
    html.indexOf('id="stageCanvas"') < html.indexOf('id="engine-models"'),
    "Document scanner stage must precede Engine & Local Models section",
  );
  assert.ok(
    html.indexOf("<div data-model-pack></div>") < html.indexOf('id="loader-ocr"'),
    "Model pack mount must precede individual loader slots",
  );

  // Zero raw hex anywhere in <style> and no hardcoded aspect-ratio on .stage-canvas
  for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
    assert.doesNotMatch(
      m[1],
      /#[0-9a-fA-F]{3,8}\b/,
      "showcases/doc-scanner/index.html <style> must use design-system tokens only (zero raw hex)",
    );
    const canvasRule = m[1].match(/\.stage-canvas\s*\{[^}]*\}/)?.[0] || "";
    assert.doesNotMatch(
      canvasRule,
      /aspect-ratio:/,
      ".stage-canvas must not hardcode aspect-ratio so portrait/square uploads render without distortion",
    );
  }

  // Exact string-literal modelIds matching cache keys, onDispose, pagehide, zero innerHTML
  assert.match(js, /createModelLoader\(/);
  assert.match(js, /modelId:\s*"PaddlePaddle\/PP-OCRv5_mobile_det_onnx"/);
  assert.match(js, /modelId:\s*"Xenova\/table-transformer-structure-recognition-v1\.1-all"/);
  assert.match(js, /\.\.\/\.\.\/models\/pp-ocrv5-mobile\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/table-transformer-structure\/worker\.js/);
  assert.match(js, /onDispose:/);
  assert.match(js, /pagehide/);
  assert.doesNotMatch(js, /\.innerHTML\s*=/, "scanner.js must never assign innerHTML");
  assert.doesNotMatch(html, /999px/, "doc-scanner must not use 999px pill radii");
  assert.doesNotMatch(
    html,
    /id="runFullBtn"[^>]*\bdisabled\b/,
    "runFullBtn must start enabled on fresh visit",
  );
  assert.doesNotMatch(
    html,
    /id="runOcrBtn"[^>]*\bdisabled\b/,
    "runOcrBtn must start enabled on fresh visit",
  );
  assert.doesNotMatch(
    html,
    /id="runTableBtn"[^>]*\bdisabled\b/,
    "runTableBtn must start enabled on fresh visit",
  );
  assert.match(
    html,
    /data-no-media-enhance/,
    "file upload must suppress dashed media-input enhancer",
  );
  assert.match(js, /triggerPrimaryAction/, "scanner.js must invoke triggerPrimaryAction()");

  // Verify exact complete-function data-lines boundaries on every show-code disclosure
  const coreLines = core.split("\n");
  const showCodeMatches = [
    ...html.matchAll(
      /<details[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/gs,
    ),
  ];
  assert.ok(
    showCodeMatches.length >= 1,
    "index.html must include Show the code panel with data-lines",
  );
  for (const [, src, startStr, endStr] of showCodeMatches) {
    assert.equal(src, "./scanner-core.mjs");
    const startIdx = Number(startStr) - 1;
    const endIdx = Number(endStr) - 1;
    assert.match(
      coreLines[startIdx],
      /^export function /,
      `data-lines start (${startStr}) must begin on function header`,
    );
    assert.equal(
      coreLines[endIdx].trim(),
      "}",
      `data-lines end (${endStr}) must finish on function closing brace`,
    );
  }

  // Thumbnail exists, valid WebP, exact 3:2 aspect ratio
  const thumbPath = join(ROOT, "showcases/thumbs/doc-scanner.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/doc-scanner.webp must exist");
  const thumbBuf = readFileSync(thumbPath);
  const dims = parseWebpDimensions(thumbBuf);
  assert.ok(dims.width >= 720, `thumbnail width should be >= 720px, got ${dims.width}`);
  assert.equal(
    dims.width * 2,
    dims.height * 3,
    `thumbnail must have exact 3:2 aspect ratio, got ${dims.width}x${dims.height}`,
  );
  assert.ok(
    thumbBuf.byteLength > 8_000 && thumbBuf.byteLength < 250_000,
    `unexpected thumbnail size: ${thumbBuf.byteLength} bytes`,
  );
});
