// Comprehensive browser-free unit & structural contract tests for
// /showcases/imagine-studio/ (Signature Showcase #47: Imagine Studio — Emoji & Compact Text-to-Image Studio).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  applyU2NetCutout,
  buildCrispPixelSvg,
  buildFaviconIcoBytes,
  buildGenerationRecipeJson,
  ClipTokenizer,
  composePrompt,
  computeContactSheetLayout,
  CORE_PACK_SIZE_MB,
  countRgbaStats,
  createMiniT2INoise,
  FULL_STUDIO_SIZE_MB,
  getPresetById,
  MINIT2I_LICENSE,
  MINIT2I_MODEL_ID,
  MINIT2I_SIZE_MB,
  miniT2ITensorToRgba,
  mulberry32,
  NEGATIVE_CHIPS,
  PROMPT_PRESETS,
  resizeRgbaNearest,
  sanitizeExportText,
  slugifyFilename,
  STYLE_CHIPS,
  T5Tokenizer,
  TESSERA_GRID,
  TESSERA_LICENSE,
  TESSERA_MODEL_ID,
  TESSERA_SIZE_MB,
  tesseraTokensToRgba,
  U2NETP_MODEL_ID,
  U2NETP_SIZE_MB,
} from "../showcases/imagine-studio/imagine-core.mjs";
import {
  isDisposedError,
  registerImagineStudioWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/imagine-studio/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/imagine-studio");
const read = (rel) => readFileSync(join(ROOT, rel), "utf8");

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
    postMessage(msg) {
      posted.push(msg);
    },
    terminate() {
      terminated = true;
    },
    emit(data) {
      for (const fn of [...(listeners.get("message") || [])]) fn({ data });
    },
  };
}

// ── 1. Grounded Budgets, Licenses, Presets & Prompt Composition ──────────────

test("grounded model sizes, CC-BY-NC-4.0 / MIT / Apache-2.0 budgets, and prompt composer", () => {
  assert.equal(TESSERA_MODEL_ID, "cfahlgren1/tessera-small-onnx");
  assert.equal(TESSERA_LICENSE, "CC-BY-NC-4.0");
  assert.equal(TESSERA_SIZE_MB, 117.13);

  assert.equal(MINIT2I_MODEL_ID, "cfahlgren1/MiniT2I-B-16-MF-compact-webgpu-int8");
  assert.equal(MINIT2I_LICENSE, "MIT");
  assert.equal(MINIT2I_SIZE_MB, 313.95);

  assert.equal(U2NETP_MODEL_ID, "BritishWerewolf/U-2-Netp");
  assert.equal(U2NETP_SIZE_MB, 4.57);

  assert.equal(CORE_PACK_SIZE_MB, Number((TESSERA_SIZE_MB + U2NETP_SIZE_MB).toFixed(2)));
  assert.equal(CORE_PACK_SIZE_MB, 121.7);
  assert.equal(FULL_STUDIO_SIZE_MB, Number((CORE_PACK_SIZE_MB + MINIT2I_SIZE_MB).toFixed(2)));
  assert.equal(FULL_STUDIO_SIZE_MB, 435.65);

  assert.equal(PROMPT_PRESETS.length, 8);
  assert.equal(STYLE_CHIPS.length, 6);
  assert.equal(NEGATIVE_CHIPS.length, 4);
  assert.equal(getPresetById("missing").id, PROMPT_PRESETS[0].id);

  // Tessera keeps prompts compact (no MiniT2I negative clause bloat); MiniT2I applies both style + negative
  const tessPrompt = composePrompt({
    basePrompt: "rubber duck",
    styleIds: ["vinyl-sticker"],
    negativeIds: ["no-text", "clean-backdrop"],
    engine: "tessera",
  });
  assert.equal(tessPrompt, "rubber duck, sticker");

  const miniPrompt = composePrompt({
    basePrompt: "rubber duck",
    styleIds: ["flat-vector"],
    negativeIds: ["no-text", "no-watermark"],
    engine: "minit2i",
  });
  assert.match(miniPrompt, /clean flat vector badge/);
  assert.match(miniPrompt, /no text, no letters/);
  assert.match(miniPrompt, /no watermark, no signature/);

  assert.equal(slugifyFilename("Astronaut Cat! #42"), "astronaut-cat-42");
  assert.equal(sanitizeExportText('=HYPERLINK("x")'), '\'=HYPERLINK("x")');
  assert.equal(sanitizeExportText("+CMD"), "'+CMD");
});

// ── 2. T5 Unigram Tokenizer, CLIP BPE Tokenizer & Deterministic Gaussian Noise ─

test("T5 Unigram tokenizer, CLIP BPE tokenizer, deterministic PRNG, and MiniT2I tensor decoding", () => {
  const miniVocab = [
    ["<pad>", 0],
    ["</s>", 0],
    ["<unk>", 0],
    ["▁rubber", -1.5],
    ["▁duck", -1.2],
    ["▁", -3.0],
    ["r", -4.0],
  ];
  const t5 = new T5Tokenizer(miniVocab);
  const enc = t5.encodePadded("rubber duck", 8);
  assert.equal(enc.ids.length, 8);
  assert.equal(enc.mask.length, 8);
  assert.deepEqual([...enc.ids], [3n, 4n, 1n, 0n, 0n, 0n, 0n, 0n]);
  assert.deepEqual([...enc.mask], [1n, 1n, 1n, 0n, 0n, 0n, 0n, 0n]);
  assert.equal(enc.tokenCount, 3);
  assert.equal(enc.truncated, false);

  const clip = new ClipTokenizer({
    model: {
      vocab: {
        "<|startoftext|>": 49406,
        "<|endoftext|>": 49407,
        "duck</w>": 1200,
        "d": 10,
        "u": 11,
        "c": 12,
        "k</w>": 13,
        "du": 14,
        "ck</w>": 15,
      },
      merges: ["d u", "c k</w>", "du ck</w>"],
    },
  });
  const clipEnc = clip.encode("DUCK", 6);
  assert.deepEqual(clipEnc.ids, [49406, 1200, 49407, 49407, 49407, 49407]);
  assert.equal(clipEnc.tokenCount, 3);

  // Deterministic PRNG & Gaussian noise reproducibility
  const r1 = mulberry32(42);
  const r2 = mulberry32(42);
  assert.equal(r1(), r2());

  const n1 = createMiniT2INoise(7, 2.0, 16);
  const n2 = createMiniT2INoise(7, 2.0, 16);
  assert.equal(n1.length, 3 * 16 * 16);
  assert.deepEqual(n1, n2);
  for (let i = 0; i < n1.length; i++) {
    assert.ok(Number.isFinite(n1[i]), "noise tensor must be finite");
  }

  // MiniT2I CHW float32 -> RGBA mapping & NaN detection
  const chw = new Float32Array(3 * 4);
  chw.fill(1.0, 0, 4); // R = +1 -> 255
  chw.fill(-1.0, 4, 8); // G = -1 -> 0
  chw.fill(0.0, 8, 12); // B = 0 -> 128
  const dec = miniT2ITensorToRgba(chw, 2, 2);
  assert.equal(dec.nanCount, 0);
  assert.equal(dec.infCount, 0);
  assert.deepEqual([...dec.rgba.slice(0, 4)], [255, 0, 128, 255]);
});

// ── 3. Tessera Palette Decode, U-2-Netp Cutout + Die-Cut Rim & Vector/ICO Exports ─

test("Tessera decode, U-2-Netp die-cut sticker matting, crisp SVG decal, binary .ICO, and recipe JSON", () => {
  const palette = new Uint8ClampedArray(512 * 4);
  palette.set([0, 0, 0, 0], 0);
  palette.set([255, 200, 30, 255], 4);
  palette.set([63, 53, 232, 255], 8);
  const tokens = new Int32Array(TESSERA_GRID * TESSERA_GRID);
  tokens[0] = 1;
  tokens[1] = 1;
  tokens[2] = 2;
  const sprite = tesseraTokensToRgba(tokens, palette);
  assert.equal(sprite.filledPixels, 3);
  assert.equal(sprite.uniqueColors, 2);

  // Nearest-neighbor scaling preserves exact pixel colors and transparency
  const scaled = resizeRgbaNearest(sprite.rgba, 16, 16, 32, 32);
  assert.equal(scaled.length, 32 * 32 * 4);
  assert.deepEqual([...scaled.slice(0, 4)], [255, 200, 30, 255]);
  assert.equal(scaled[(31 * 32 + 31) * 4 + 3], 0);

  // Crisp pixel SVG run-length merges adjacent matching pixels & uses zero raw hex
  const svg = buildCrispPixelSvg(sprite.rgba, 16, 16, { scale: 8, title: "Rubber Duck <test>" });
  assert.match(svg, /<svg xmlns="http:\/\/www\.w3\.org\/2000\/svg" viewBox="0 0 16 16" width="128" height="128"/);
  assert.match(svg, /width="2" height="1" fill="rgb\(255 200 30\)"/);
  assert.match(svg, /width="1" height="1" fill="rgb\(63 53 232\)"/);
  assert.doesNotMatch(svg, /#[0-9a-fA-F]{3,8}\b/);

  // U-2-Netp cutout matting + white die-cut outline rim
  const srcW = 32;
  const srcH = 32;
  const srcRgba = new Uint8ClampedArray(srcW * srcH * 4);
  for (let i = 0; i < srcW * srcH; i++) {
    srcRgba[i * 4] = 240;
    srcRgba[i * 4 + 1] = 120;
    srcRgba[i * 4 + 2] = 60;
    srcRgba[i * 4 + 3] = 255;
  }
  const saliency = new Float32Array(32 * 32);
  for (let y = 10; y < 22; y++) {
    for (let x = 10; x < 22; x++) saliency[y * 32 + x] = 0.95;
  }
  const cut = applyU2NetCutout(srcRgba, srcW, srcH, saliency, {
    maskSide: 32,
    threshold: 0.45,
    feather: 0.08,
    outlinePx: 3,
    outlineRgb: [255, 255, 255],
  });
  assert.equal(cut.rgba[3], 0, "outer corner must stay transparent");
  assert.equal(cut.rgba[(16 * srcW + 16) * 4 + 3], 255, "subject center must stay opaque");
  // Pixel just outside foreground (y=8, x=16) should carry white die-cut sticker rim
  const rimOff = (8 * srcW + 16) * 4;
  assert.equal(cut.rgba[rimOff], 255);
  assert.equal(cut.rgba[rimOff + 1], 255);
  assert.equal(cut.rgba[rimOff + 2], 255);
  assert.equal(cut.rgba[rimOff + 3], 255);
  assert.ok(countRgbaStats(cut.rgba).coveragePct > 15);

  // Binary multi-frame .ICO favicon
  const fakePng16 = Uint8Array.from([137, 80, 78, 71, 13, 10, 26, 10, 1, 2, 3]);
  const fakePng32 = Uint8Array.from([137, 80, 78, 71, 13, 10, 26, 10, 4, 5, 6, 7]);
  const ico = buildFaviconIcoBytes([
    { size: 16, bytes: fakePng16 },
    { size: 32, bytes: fakePng32 },
  ]);
  const dv = new DataView(ico.buffer);
  assert.equal(dv.getUint16(0, true), 0);
  assert.equal(dv.getUint16(2, true), 1);
  assert.equal(dv.getUint16(4, true), 2);
  assert.equal(dv.getUint8(6), 16);
  assert.equal(dv.getUint32(14, true), fakePng16.byteLength);
  assert.equal(dv.getUint8(22), 32);
  assert.equal(dv.getUint32(30, true), fakePng32.byteLength);

  // 4-up contact sheet layout & OWASP-safe recipe JSON
  const sheet = computeContactSheetLayout(4, 256);
  assert.equal(sheet.cols, 2);
  assert.equal(sheet.rows, 2);
  assert.equal(sheet.slots.length, 4);

  const recipe = JSON.parse(
    buildGenerationRecipeJson({
      engine: "tessera",
      basePrompt: "=rubber duck",
      composedPrompt: "=rubber duck, sticker",
      seed: 7,
      steps: 16,
      guidance: 3.0,
      cutoutApplied: true,
      diagnostics: { device: "webgpu", inferMs: 1661, cutoutMs: 910, nanCount: 0 },
    }),
  );
  assert.equal(recipe.schema, "webai.imagine-studio-recipe.v1");
  assert.equal(recipe.prompt, "'=rubber duck");
  assert.equal(recipe.models.tesseraEmoji.license, "CC-BY-NC-4.0");
  assert.equal(recipe.models.miniT2I.license, "MIT");
  assert.equal(recipe.diagnostics.nanCount, 0);
});

// ── 4. StageWorkerClient FIFO, Live Streaming, Cancel/Dispose & WebMCP ───────

test("StageWorkerClient FIFO queue, streaming steps/tiles, cancel, dispose, and WebMCP registration", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "Tessera",
    workerUrl: WORKER_URLS.tessera,
    workerFactory: () => fakeWorker,
  });

  const l1 = client.load();
  const l2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent load() calls must coalesce");
  fakeWorker.emit({ type: "ready", device: "webgpu", storageSource: "OPFS" });
  const [r1, r2] = await Promise.all([l1, l2]);
  assert.equal(r1.device, "webgpu");
  assert.equal(r2.storageSource, "OPFS");

  const streamed = [];
  client.onStream = (ev) => streamed.push(ev.step);
  const req1 = client.request({ type: "generate", prompt: "rubber duck" });
  const req2 = client.request({ type: "generate", prompt: "coffee cup" });
  assert.equal(fakeWorker.posted.length, 2, "second request queues strictly FIFO");

  fakeWorker.emit({ type: "step", id: fakeWorker.posted[1].id, step: 4, totalSteps: 16, sprites: [] });
  fakeWorker.emit({ type: "step", id: fakeWorker.posted[1].id, step: 16, totalSteps: 16, sprites: [] });
  assert.deepEqual(streamed, [4, 16]);

  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, sprites: [] });
  await req1;
  assert.equal(fakeWorker.posted.length, 3, "queued request dispatches after first resolves");

  client.cancel();
  fakeWorker.emit({ type: "cancelled", id: fakeWorker.posted[2].id });
  await assert.rejects(req2, (err) => isDisposedError(err));

  await client.dispose("released");
  assert.equal(fakeWorker.terminated, true);
  await yieldToMain();

  // Imperative 2-arg WebMCP registration + AbortController teardown
  const registeredTools = new Map();
  let aborted = false;
  const fakeModelContext = {
    registerTool(def, { signal }) {
      registeredTools.set(def.name, def);
      signal.addEventListener("abort", () => {
        aborted = true;
      });
    },
  };
  const mcp = registerImagineStudioWebMcpTools(
    {
      getSnapshot: () => ({ engine: "tessera", seed: 7 }),
      configure: ({ engine, seed }) => ({ ok: true, engine, seed }),
      exportRecipe: () => '{"schema":"webai.imagine-studio-recipe.v1"}',
    },
    fakeModelContext,
  );
  assert.deepEqual(mcp.registered, [
    "inspect_imagine_studio",
    "configure_imagine_prompt",
    "export_imagine_recipe",
  ]);
  assert.equal((await registeredTools.get("configure_imagine_prompt").execute({ engine: "minit2i", seed: 42 })).ok, true);
  mcp.cleanup();
  assert.equal(aborted, true);
});

// ── 5. Static Design-System, License, Show-Code vm.Script, Thumbnail & Wiring Gates ─

test("showcases/imagine-studio static invariants: zero raw hex, zero innerHTML, vm.Script show-code, thumb & wiring", () => {
  const html = read("showcases/imagine-studio/index.html");
  const css = read("showcases/imagine-studio/styles.css");
  const appJs = read("showcases/imagine-studio/app.js");
  const coreJs = read("showcases/imagine-studio/imagine-core.mjs");
  const tesseraWorker = read("showcases/imagine-studio/worker-tessera.js");
  const miniWorker = read("showcases/imagine-studio/worker-minit2i.js");
  const manifest = read("showcases/imagine-studio/manifest.webmanifest");
  const iconSvg = read("showcases/imagine-studio/icon.svg");
  const wiringRaw = read("reports/w29-imagine-wiring.json");

  // App-first ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Required primitives, attribution, standalone PWA wiring & declarative export dialog
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/imagine-studio\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/imagine\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(html, /CC BY-NC 4\.0/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // Zero camera/mic APIs
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["imagine-core.mjs", coreJs],
    ["worker-tessera.js", tesseraWorker],
    ["worker-minit2i.js", miniWorker],
  ]) {
    assert.doesNotMatch(src, /getUserMedia|MediaRecorder|AudioWorklet/i, `${name} must stay zero camera/mic`);
  }

  // Exact allowlisted ORT 1.21.0 pins ONLY inside the two worker files; zero @version: prose punctuation anywhere
  assert.match(
    tesseraWorker,
    /const ORT_WEBGPU_URL = "https:\/\/cdn\.jsdelivr\.net\/npm\/onnxruntime-web@1\.21\.0\/dist\/ort\.webgpu\.min\.mjs";/,
  );
  assert.match(
    miniWorker,
    /const ORT_WEBGPU_URL = "https:\/\/cdn\.jsdelivr\.net\/npm\/onnxruntime-web@1\.21\.0\/dist\/ort\.webgpu\.min\.mjs";/,
  );
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["imagine-core.mjs", coreJs],
    ["worker-tessera.js", tesseraWorker],
    ["worker-minit2i.js", miniWorker],
    ["w29-imagine-wiring.json", wiringRaw],
  ]) {
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: punctuation`);
  }
  for (const [name, src] of [
    ["app.js", appJs],
    ["imagine-core.mjs", coreJs],
  ]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not duplicate CDN URLs`);
  }

  // NON_LITERAL_STAGE_PATTERNS compliance
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [
    ["app.js", appJs],
    ["imagine-core.mjs", coreJs],
    ["worker-tessera.js", tesseraWorker],
    ["worker-minit2i.js", miniWorker],
  ]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML anywhere
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["imagine-core.mjs", coreJs],
    ["worker-tessera.js", tesseraWorker],
    ["worker-minit2i.js", miniWorker],
  ]) {
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
  }

  // Zero raw hex literals anywhere in showcase files
  for (const [name, src] of [
    ["styles.css", css],
    ["index.html", html],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["imagine-core.mjs", coreJs],
    ["worker-tessera.js", tesseraWorker],
    ["worker-minit2i.js", miniWorker],
  ]) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Zero dashed borders, zero 999px pills, zero --ok/--err, mandatory [hidden] rule
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pills");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);

  // Valid PWA manifest + SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Imagine Studio");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["image/png"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file and is vm.Script-balanced
  const panels = [
    ...html.matchAll(
      /<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
    ),
  ];
  assert.ok(panels.length >= 5 && panels.length <= 6, `expected 5-6 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const lines = readFileSync(abs, "utf8").split("\n");
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(start >= 1 && end >= start && end <= lines.length, `invalid data-lines ${start}-${end} for ${src}`);
    const slice = lines.slice(start - 1, end).join("\n").replace(/^\s*export\s+(default\s+)?/gm, "");
    assert.doesNotThrow(() => new vm.Script(slice), `unbalanced show-code slice ${src}:${start}-${end}`);
  }

  // Live-captured 1080x720 WebP thumbnail matches reports/w29-imagine-wiring.json
  const thumbPath = join(ROOT, "showcases/thumbs/imagine-studio.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/imagine-studio.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 5000, "imagine-studio.webp must be a real captured image");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiring = JSON.parse(wiringRaw);
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.equal(wiring.licenseNotice.tesseraEmojiModel.license, "CC-BY-NC-4.0");
  assert.equal(wiring.licenseNotice.miniT2IModel.license, "MIT");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 7);
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(), microphone=(), geolocation=()");
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "MAGIC_CANVAS_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "imagine.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="vision"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/imagine-studio\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:imagine-studio");

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/imagine-studio/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
