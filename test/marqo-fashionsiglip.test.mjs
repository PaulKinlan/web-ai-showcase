import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  APPAREL_SCENES,
  applyFashionStress,
  ARTIFACTS,
  ATTRIBUTE_GROUPS,
  BACKEND_PLANS,
  biasSweep,
  buildFacetRecord,
  calibrateScores,
  canonicalizePrompt,
  CARD_SOFTMAX_SCALE,
  CATALOG_FACETS,
  chooseBackendPlan,
  computeMarginLift,
  computeStressRow,
  CONTEXT_LENGTH,
  cosineSimilarity,
  countNonFinite,
  csvCell,
  EMBED_DIM,
  FAMILY,
  flattenGroupPrompts,
  formatCatalogCsv,
  formatMultiCsv,
  formatScoresCsv,
  formatStressCsv,
  GARMENT_TAGS,
  garmentComponentMask,
  l2normalize,
  LICENSE,
  LOGIT_BIAS,
  LOGIT_SCALE,
  LOGIT_SCALE_LN,
  MODALITY,
  MODEL_ID,
  MODEL_REVISION,
  RUNTIME,
  sanitizeText,
  scoreAttributeGroups,
  SEG_DTYPE,
  SEG_GARMENT_INDICES,
  SEG_MODEL_ID,
  SEG_ONNX_BYTES,
  SEG_REVISION,
  SEG_SIZE_MB,
  segClassesForTarget,
  sigmoid,
  SIZE_MB_INT8,
  SIZE_MB_Q4F16,
  softmaxScaled,
  STRESS_REGIMES,
  stripBackground,
  summarizeStress,
  TASK,
  temperatureSweep,
  totalDownloadBytes,
  TRANSFORMERS_VERSION,
  validateProbeText,
  validateUploadMeta,
} from "../models/marqo-fashionsiglip/fashion-core.mjs";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const REPO_ROOT = fileURLToPath(new URL("..", import.meta.url));
const MODEL_DIR = join(REPO_ROOT, "models", "marqo-fashionsiglip");
const ROUTE_FILES = ["index.html", "basics/index.html", "practical/index.html", "wild/index.html", "multi-model/index.html"];

function createMockWorker() {
  const listeners = { message: [], error: [], messageerror: [] };
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      listeners[type]?.push(fn);
    },
    postMessage(msg, transfer) {
      posted.push({ msg, transfer });
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of [...(listeners[type] || [])]) fn(type === "message" ? { data: payload } : payload);
    },
  };
}

function solidRgba(w, h, rgb) {
  const a = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    a[i * 4] = rgb[0];
    a[i * 4 + 1] = rgb[1];
    a[i * 4 + 2] = rgb[2];
    a[i * 4 + 3] = 255;
  }
  return a;
}

describe("marqo-fashionsiglip verified contract", () => {
  it("pins the exact HF API metadata, byte totals and runtime plan", () => {
    assert.equal(MODEL_ID, "Marqo/marqo-fashionSigLIP");
    assert.equal(MODEL_REVISION, "c56244cc94f92419e8369fa71efdaf403b124ce8");
    assert.equal(TASK, "zero-shot-image-classification");
    assert.equal(MODALITY, "vision");
    assert.equal(FAMILY, "marqo-fashionsiglip");
    assert.equal(LICENSE, "apache-2.0");
    assert.equal(RUNTIME, "transformers.js");
    assert.equal(TRANSFORMERS_VERSION, "4.3.2");
    assert.equal(ARTIFACTS.int8.textModel.bytes, 111125229);
    assert.equal(ARTIFACTS.int8.visionModel.bytes, 93973410);
    assert.equal(ARTIFACTS.q4f16.textModel.bytes, 108904023);
    assert.equal(ARTIFACTS.q4f16.visionModel.bytes, 53686874);
    assert.equal(totalDownloadBytes("int8"), 207541336);
    assert.equal(totalDownloadBytes("q4f16"), 165033594);
    assert.equal(SIZE_MB_INT8, 207.5);
    assert.equal(SIZE_MB_Q4F16, 165);
    assert.equal(EMBED_DIM, 768);
    assert.equal(CONTEXT_LENGTH, 64);
    assert.equal(LOGIT_SCALE_LN, 4.520287036895752);
    assert.ok(Math.abs(LOGIT_SCALE - 91.862) < 0.001);
    assert.equal(LOGIT_BIAS, 0);
    assert.equal(CARD_SOFTMAX_SCALE, 100);
    assert.equal(SEG_MODEL_ID, "Xenova/segformer_b0_clothes");
    assert.equal(SEG_REVISION, "a2489ea8e7ec1ee912190546bad31a4906ccca76");
    assert.equal(SEG_DTYPE, "q8");
    assert.equal(SEG_ONNX_BYTES, 4384537);
    assert.equal(SEG_SIZE_MB, 4.4);
  });

  it("chooses WebGPU q4f16 only with an adapter AND shader-f16, else universal CPU WASM int8", () => {
    assert.equal(chooseBackendPlan({ hasAdapter: true, shaderF16: true }), BACKEND_PLANS.webgpu);
    assert.equal(chooseBackendPlan({ hasAdapter: true, shaderF16: false }), BACKEND_PLANS.wasm);
    assert.equal(chooseBackendPlan({ hasAdapter: false }), BACKEND_PLANS.wasm);
    assert.equal(chooseBackendPlan({ hasAdapter: true, shaderF16: true, forceWasm: true }), BACKEND_PLANS.wasm);
    assert.deepEqual([BACKEND_PLANS.webgpu.device, BACKEND_PLANS.webgpu.dtype], ["webgpu", "q4f16"]);
    assert.deepEqual([BACKEND_PLANS.wasm.device, BACKEND_PLANS.wasm.dtype], ["wasm", "int8"]);
  });

  it("ships rights-safe scenes, tag banks, attribute groups, facets and 5 stress regimes", () => {
    assert.equal(APPAREL_SCENES.length, 5);
    for (const s of APPAREL_SCENES) {
      if (s.kind === "asset") assert.match(s.file, /^media\/assets\/fashion-(shirt|sneaker)\.webp$/);
      assert.ok(GARMENT_TAGS.some((t) => t.id === s.target), `${s.id} target must be in the tagbank`);
    }
    assert.ok(GARMENT_TAGS.length >= 10);
    assert.ok(GARMENT_TAGS.some((t) => t.prompt === "a button-down oxford shirt"));
    assert.ok(GARMENT_TAGS.some((t) => t.prompt === "an athletic running sneaker"));
    assert.ok(GARMENT_TAGS.some((t) => t.prompt === "a tailored blazer"));
    assert.deepEqual(ATTRIBUTE_GROUPS.map((g) => g.id), ["material", "color", "silhouette"]);
    assert.deepEqual(CATALOG_FACETS.map((g) => g.id), ["category", "color", "material", "occasion"]);
    assert.deepEqual(STRESS_REGIMES.map((r) => r.id), ["macro-crop", "grayscale", "street", "rotate-15", "low-res"]);
  });
});

describe("marqo-fashionsiglip calibration math", () => {
  it("canonicalises prompts exactly like open_clip canonicalize_text", () => {
    assert.equal(canonicalizePrompt("An A-line, midi Dress!"), "an aline midi dress");
    assert.equal(canonicalizePrompt("  button_down   OXFORD "), "button down oxford");
    assert.throws(() => validateProbeText("   "), /Type a garment/);
    assert.throws(() => validateProbeText("!!!"), /letters or numbers/);
    assert.equal(validateProbeText("<b>trench</b> coat"), "trench coat");
  });

  it("computes stable sigmoid / softmax with 0 NaN and ranking invariant to temperature", () => {
    assert.equal(sigmoid(0), 0.5);
    assert.ok(sigmoid(800) <= 1 && sigmoid(-800) >= 0);
    const tags = GARMENT_TAGS.slice(0, 4);
    const cos = [0.0596, -0.002, -0.0338, 0.01];
    const cal = calibrateScores(cos, tags);
    assert.equal(cal.top.id, tags[0].id);
    assert.equal(cal.nanCount, 0);
    assert.ok(Math.abs(cal.rows.reduce((s, r) => s + r.softmax, 0) - 1) < 1e-9);
    assert.ok(Math.abs(cal.rows[0].logit - LOGIT_SCALE * 0.0596) < 1e-9);
    const sweep = temperatureSweep(cos, tags);
    assert.equal(new Set(sweep.map((s) => s.top)).size, 1, "temperature must never change the rank-1 tag");
    assert.ok(sweep[0].entropyBits > sweep[sweep.length - 1].entropyBits);
    const bias = biasSweep(cos, tags);
    assert.ok(bias[0].meanSigmoidPct > bias[bias.length - 1].meanSigmoidPct);
    assert.equal(countNonFinite(softmaxScaled([1e6, -1e6], 100)), 0);
  });

  it("scores independent attribute groups and routes low-margin facets to review", () => {
    const { prompts, index } = flattenGroupPrompts(ATTRIBUTE_GROUPS);
    assert.equal(prompts.length, index.length);
    const cos = prompts.map((_, i) => (i % 6 === 0 ? 0.08 : 0.0));
    const groups = scoreAttributeGroups(cos, ATTRIBUTE_GROUPS);
    assert.equal(groups.length, 3);
    for (const g of groups) assert.equal(g.winner.id, g.options[0].id);
    const rec = buildFacetRecord({ sku: "=SKU-1", name: "<i>Blazer</i>", groupScores: groups, visionMs: 25, nanCount: 0, minMarginPp: 8 });
    assert.equal(rec.readiness, "Auto-Tagged");
    assert.equal(rec.name, "Blazer");
    const flat = scoreAttributeGroups(prompts.map(() => 0.01), ATTRIBUTE_GROUPS);
    assert.equal(buildFacetRecord({ sku: "S", name: "N", groupScores: flat }).readiness, "Needs-Review");
    assert.equal(buildFacetRecord({ sku: "S", name: "N", groupScores: groups, nanCount: 2 }).readiness, "Error");
  });
});

describe("marqo-fashionsiglip stress regimes, background stripping and exports", () => {
  it("applies all 5 stress regimes deterministically with 0 NaN and the frame size preserved", () => {
    const w = 32;
    const h = 40;
    const src = solidRgba(w, h, [180, 60, 40]);
    const bg = { rgba: solidRgba(10, 10, [20, 200, 20]), width: 10, height: 10 };
    for (const r of STRESS_REGIMES) {
      const out = applyFashionStress(src, w, h, r.id, { background: bg });
      assert.equal(out.rgba.length, src.length, r.id);
      assert.equal(countNonFinite(out.rgba), 0, r.id);
    }
    const gray = applyFashionStress(src, w, h, "grayscale");
    assert.equal(gray.rgba[0], gray.rgba[1]);
    const street = applyFashionStress(src, w, h, "street", { background: bg });
    assert.equal(street.rgba[1], 200, "top-left street pixel comes from the plate");
    assert.throws(() => applyFashionStress(src, w, h, "nope"), /Unknown stress regime/);
  });

  it("computes rank-1 retention, probability delta and embedding cosine", () => {
    const tags = GARMENT_TAGS.slice(0, 3);
    const base = calibrateScores([0.08, 0.01, 0.0], tags);
    const flipped = calibrateScores([0.0, 0.07, 0.01], tags);
    const e1 = l2normalize(new Float32Array([1, 0, 0]));
    const e2 = l2normalize(new Float32Array([1, 1, 0]));
    const row = computeStressRow({ regime: STRESS_REGIMES[0], baseline: base, stressed: flipped, baseEmbedding: e1, stressEmbedding: e2 });
    assert.equal(row.rank1Retained, false);
    assert.equal(row.trackedRank, 3);
    assert.ok(row.probDeltaPp < 0);
    assert.ok(Math.abs(row.embeddingCosine - Math.SQRT1_2) < 1e-6);
    assert.ok(Math.abs(cosineSimilarity(e1, e1) - 1) < 1e-6);
    const s = summarizeStress([row, { ...row, rank1Retained: true }]);
    assert.equal(s.retained, 1);
    assert.equal(s.retentionPct, 50);
    assert.ok(formatStressCsv([row]).includes("Flipped") || formatStressCsv([row]).includes(",no,"));
  });

  it("builds a component-filtered garment mask, strips the background and measures margin lift", () => {
    const w = 20;
    const h = 20;
    const classMap = new Uint8Array(w * h);
    for (let y = 4; y < 14; y++) for (let x = 4; x < 14; x++) classMap[y * w + x] = 4; // big Upper-clothes block
    classMap[18 * w + 18] = 4; // stray pedestrian pixel
    classMap[2 * w + 2] = 11; // face (never a garment)
    const m = garmentComponentMask(classMap, w, h, segClassesForTarget("blazer"), 0.25);
    assert.equal(m.components, 2);
    assert.equal(m.keptComponents, 1);
    assert.equal(m.keptPixels, 100);
    assert.deepEqual(segClassesForTarget("canvas"), [9, 10]);
    assert.deepEqual(segClassesForTarget("blazer", "all"), SEG_GARMENT_INDICES);
    const iso = stripBackground({ rgba: solidRgba(w, h, [30, 40, 50]), width: w, height: h, mask: m.mask });
    assert.equal(iso.width, iso.height);
    assert.equal(iso.keptPct, 25);
    assert.equal(iso.rgba[0], 128, "corner of the square pad is neutral gray");
    assert.throws(() => stripBackground({ rgba: solidRgba(2, 2, [0, 0, 0]), width: 2, height: 2, mask: new Uint8Array(4) }), /no garment pixels/);

    const tags = GARMENT_TAGS.slice(0, 3);
    const raw = calibrateScores([0.02, 0.03, 0.0], tags);
    const isoCal = calibrateScores([0.06, 0.01, 0.0], tags);
    const lift = computeMarginLift(raw, isoCal, tags[0].id);
    assert.equal(lift.lifted, true);
    assert.ok(lift.liftPp > 0);
    assert.equal(lift.raw.rank, 2);
    assert.equal(lift.isolated.rank, 1);
    assert.ok(formatMultiCsv(lift, raw, isoCal).includes("target-margin-lift"));
  });

  it("escapes OWASP formula injection and rejects non-image uploads", () => {
    assert.equal(csvCell("=CMD()"), "'=CMD()");
    assert.equal(csvCell("+1"), "'+1");
    assert.equal(csvCell("-2"), "'-2");
    assert.equal(csvCell("@SUM(A1)"), "'@SUM(A1)");
    assert.equal(csvCell('a,"b"'), '"a,""b"""');
    assert.equal(sanitizeText("a<b>c\u0000"), "ac");
    const cal = calibrateScores([0.05, 0.0], GARMENT_TAGS.slice(0, 2));
    assert.ok(formatScoresCsv(cal, "=evil").includes("'=evil"));
    const rec = buildFacetRecord({ sku: "=X", name: "n", groupScores: scoreAttributeGroups(flattenGroupPrompts(CATALOG_FACETS).prompts.map((_, i) => (i === 0 ? 0.1 : 0)), CATALOG_FACETS) });
    assert.ok(formatCatalogCsv([rec]).includes("'=X"));
    assert.throws(() => validateUploadMeta({ name: "bad.exe", type: "application/x-msdownload", size: 10 }), /Unsupported file/);
    assert.throws(() => validateUploadMeta({ name: "big.png", type: "image/png", size: 26 * 1024 * 1024 }), /25 MB/);
    assert.equal(validateUploadMeta({ name: "ok.webp", type: "", size: 10 }), true);
  });
});

describe("marqo-fashionsiglip worker clients", async () => {
  const { FashionSigLIPEngine, SegFormerStageClient } = await import("../models/marqo-fashionsiglip/fashion.js").catch(() => ({}));

  it("FashionSigLIPEngine coalesces load(), forwards the plan, serialises FIFO score(), and recovers after a crash", async (t) => {
    if (!FashionSigLIPEngine) {
      t.skip("fashion.js imports a browser-only sibling module");
      return;
    }
    const mocks = [];
    const engine = new FashionSigLIPEngine({
      plan: BACKEND_PLANS.webgpu,
      workerFactory: () => {
        const w = createMockWorker();
        mocks.push(w);
        return w;
      },
    });
    const p1 = engine.load();
    const p2 = engine.load();
    assert.equal(mocks.length, 1);
    assert.deepEqual(mocks[0].posted[0].msg, { type: "load", device: "webgpu", dtype: "q4f16" });
    mocks[0].emit("message", { type: "ready", device: "webgpu", dtype: "q4f16", initMs: 6140 });
    const [r1] = await Promise.all([p1, p2]);
    assert.equal(r1.sizeMB, 165);

    const img = { rgba: new Uint8ClampedArray(16 * 16 * 4), width: 16, height: 16 };
    const s1 = engine.score([img], ["a tailored blazer", "a graphic t-shirt"]);
    const s2 = engine.score([img], ["a tailored blazer"]);
    assert.equal(mocks[0].posted.filter((x) => x.msg.type === "score").length, 1);
    const first = mocks[0].posted[1];
    assert.equal(first.transfer.length, 1, "RGBA buffer must be transferred");
    mocks[0].emit("message", {
      type: "scored",
      id: first.msg.id,
      results: [{ cosines: [0.06, -0.01], embedding: new Float32Array(768), visionMs: 25, nanCount: 0 }],
      textMs: 237,
      textEncoded: 2,
      nanCount: 0,
      device: "webgpu",
      dtype: "q4f16",
    });
    const out1 = await s1;
    assert.equal(out1.results[0].cosines[0], 0.06);
    assert.equal(mocks[0].posted.filter((x) => x.msg.type === "score").length, 2);

    engine.dispose();
    await assert.rejects(s2, (err) => err?.cancelledByEpoch === true);
    assert.equal(mocks[0].terminated, true);

    const pCrash = engine.load();
    mocks[1].emit("error", { message: "simulated WASM abort" });
    await assert.rejects(pCrash, /simulated WASM abort/);
    const pRetry = engine.load();
    assert.equal(mocks.length, 3);
    mocks[2].emit("message", { type: "ready", device: "webgpu", dtype: "q4f16" });
    assert.equal((await pRetry).dtype, "q4f16");
  });

  it("SegFormerStageClient reuses the built segformer worker protocol with an independent lifecycle", async (t) => {
    if (!SegFormerStageClient) {
      t.skip("fashion.js imports a browser-only sibling module");
      return;
    }
    const mocks = [];
    const client = new SegFormerStageClient({
      workerFactory: (url) => {
        assert.ok(String(url).endsWith("/models/segformer-b0-clothes/worker.js"));
        const w = createMockWorker();
        mocks.push(w);
        return w;
      },
    });
    const p = client.load();
    assert.equal(mocks[0].posted[0].msg.type, "load");
    mocks[0].emit("message", { type: "ready", device: "wasm", dtype: "q8" });
    assert.equal((await p).sizeMB, 4.4);
    const seg = client.segment({ rgba: new Uint8ClampedArray(8 * 8 * 4), width: 8, height: 8 });
    const id = mocks[0].posted[1].msg.id;
    mocks[0].emit("message", { type: "segmented", id, width: 8, height: 8, classMapBuffer: new Uint8Array(64).buffer, confMapBuffer: new Uint8Array(64).buffer, nanCount: 0, elapsedMs: 40 });
    const res = await seg;
    assert.equal(res.classMap.length, 64);
    client.dispose();
    assert.equal(mocks[0].terminated, true);
  });
});

describe("marqo-fashionsiglip static route, design-system, show-code & schema invariants", () => {
  it("enforces zero innerHTML, zero raw hex, zero dashed borders, zero pills, [hidden], and shared hooks", () => {
    const css = readFileSync(join(MODEL_DIR, "fashion.css"), "utf8");
    assert.ok(/\[hidden\]\s*\{\s*display:\s*none\s*!important;?\s*\}/.test(css));
    assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(css), "fashion.css must contain zero raw hex colours");
    assert.ok(!/border[^;]*dashed/i.test(css), "zero dashed borders");
    assert.ok(!/999px|9999px/.test(css), "zero pill radii");
    assert.ok(!/var\(--(?:ok|err)\)/.test(css), "use --good/--bad, never --ok/--err");

    for (const f of ["fashion-core.mjs", "fashion.js", "worker.js"]) {
      const src = readFileSync(join(MODEL_DIR, f), "utf8");
      assert.ok(!/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(src), `${f} zero innerHTML`);
      assert.ok(!/["']#[0-9a-fA-F]{3,8}["']/.test(src), `${f} zero raw hex`);
    }

    const worker = readFileSync(join(MODEL_DIR, "worker.js"), "utf8");
    assert.ok(worker.includes('"https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2"'), "worker pins 4.3.2 locally");
    assert.ok(!/from\s+["'][^"']*lib\/webai\.js["']/.test(worker), "worker must not import the shared 3.7.5 pin");
    assert.equal((worker.match(/from_pretrained\("Marqo\/marqo-fashionSigLIP"/g) || []).length, 4);
    assert.ok(/\.dispose\?\.\(\)/.test(worker), "worker genuinely disposes ONNX sessions");
    assert.ok(worker.includes('padding: "max_length"') && worker.includes("max_length: CONTEXT_LENGTH"));
    const webai = readFileSync(join(REPO_ROOT, "lib", "webai.js"), "utf8");
    assert.ok(webai.includes("@huggingface/transformers@3.7.5"), "shared lib/webai.js stays on 3.7.5");

    for (const rel of ROUTE_FILES) {
      const html = readFileSync(join(MODEL_DIR, rel), "utf8");
      assert.ok(!/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(html), `${rel} zero innerHTML`);
      const noIcon = html.replace(/href="data:image\/svg\+xml,[^"]*"/g, "");
      assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(noIcon), `${rel} zero raw hex`);
      assert.ok(html.includes("createModelLoader"), `${rel} adopts createModelLoader`);
      assert.ok(html.includes("public/image-credit.js"), `${rel} includes image-credit.js`);
      assert.ok(html.includes("lib/show-code.js"), `${rel} includes show-code.js`);
      assert.ok(html.includes('modelId: "Marqo/marqo-fashionSigLIP"'), `${rel} loads the literal model id`);
      assert.ok(!/@\d+\.\d+\.\d+[.,;)]/.test(html), `${rel} no trailing punctuation after @version`);
      assert.ok(!html.includes("file-btn"), `${rel} no legacy dashed .file-btn`);
      assert.ok(/role="status"[^>]*aria-live="polite"/.test(html), `${rel} has a polite live status`);
    }

    const overview = readFileSync(join(MODEL_DIR, "index.html"), "utf8");
    for (const s of ["Marqo/marqo-fashionSigLIP", "zero-shot-image-classification", "q4f16", "int8", "Apache-2.0", "165.0 MB", "207.5 MB"]) {
      assert.ok(overview.includes(s), `overview must declare ${s}`);
    }
    const multi = readFileSync(join(MODEL_DIR, "multi-model/index.html"), "utf8");
    assert.ok(multi.includes("createModelPack"));
    assert.ok(multi.includes("tuckIndividual: true"));
    assert.ok(multi.includes('modelId: "Xenova/segformer_b0_clothes"'));
    const packPos = multi.indexOf("data-model-pack");
    assert.ok(packPos > 0 && multi.indexOf("fs-stage-grid") > packPos, "pack bar precedes stage cards");
    const fashionJs = readFileSync(join(MODEL_DIR, "fashion.js"), "utf8");
    assert.ok(fashionJs.includes('new URL("../segformer-b0-clothes/worker.js", import.meta.url)'), "Stage 1 reuses the built worker");
    assert.ok(existsSync(join(REPO_ROOT, "models/segformer-b0-clothes/worker.js")));
  });

  it("validates conformance.json and _questions.json", () => {
    const suite = JSON.parse(readFileSync(join(MODEL_DIR, "conformance.json"), "utf8"));
    assert.deepEqual(validateSuite(suite), []);
    assert.deepEqual(suite.identity, { hfId: "Marqo/marqo-fashionSigLIP", task: "zero-shot-image-classification", backend: "wasm" });
    const critique = JSON.parse(readFileSync(join(MODEL_DIR, "_questions.json"), "utf8"));
    assert.deepEqual(validateCritique(critique), []);
    assert.ok(critique.guidanceConsulted.length >= 4);
  });

  it("maps every show-code data-lines range to a balanced, vm.Script-parseable function", () => {
    let checked = 0;
    for (const rel of ROUTE_FILES) {
      const routePath = join(MODEL_DIR, rel);
      const html = readFileSync(routePath, "utf8");
      for (const m of html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)) {
        const [, srcRel, a, b] = m;
        const start = Number(a);
        const end = Number(b);
        const lines = readFileSync(join(routePath, "..", srcRel), "utf8").split("\n");
        assert.ok(start >= 1 && end <= lines.length && end > start, `${rel} invalid range ${start}-${end}`);
        const slice = lines.slice(start - 1, end).join("\n");
        assert.equal((slice.match(/\{/g) || []).length, (slice.match(/\}/g) || []).length, `${rel} ${srcRel}:${start}-${end} unbalanced`);
        assert.equal(lines[end - 1].trim(), "}", `${rel} ${srcRel}:${start}-${end} must end on a closing brace`);
        assert.doesNotThrow(() => new vm.Script(slice.replace(/^export\s+/, "")), `${rel} ${srcRel}:${start}-${end} must parse`);
        checked += 1;
      }
    }
    assert.equal(checked, 10, "expected 10 show-code blocks across all 5 routes");
  });

  it("passes the NON_LITERAL_STAGE_PATTERNS guard across all routes and JS/MJS files", () => {
    const NON_LITERAL_STAGE_PATTERNS = [
      /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
      /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
      /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
      /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
    ];
    const blankStringsAndComments = (src) => {
      const out = src.split("");
      for (let i = 0; i < src.length; ) {
        const ch = src[i];
        if (ch === "/" && src[i + 1] === "/") {
          while (i < src.length && src[i] !== "\n") out[i++] = " ";
        } else if (ch === "/" && src[i + 1] === "*") {
          while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
            if (src[i] !== "\n") out[i] = " ";
            i++;
          }
          for (let k = 0; k < 2 && i < src.length; k++, i++) if (src[i] !== "\n") out[i] = " ";
        } else if (ch === '"' || ch === "'" || ch === "`") {
          const q = ch;
          i++;
          while (i < src.length && src[i] !== q) {
            if (q !== "`" && src[i] === "\n") break;
            if (src[i] !== "\n") out[i] = " ";
            i++;
            if (src[i - 1] === "\\" && i < src.length) {
              if (src[i] !== "\n") out[i] = " ";
              i++;
            }
          }
          i++;
        } else {
          i++;
        }
      }
      return out.join("");
    };
    const blankNonScript = (html) => {
      const out = html.split("").map((c) => (c === "\n" ? "\n" : " "));
      for (const m of html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
        const bodyStart = m.index + m[0].indexOf(">") + 1;
        for (let i = 0; i < m[1].length; i++) out[bodyStart + i] = m[1][i];
      }
      return out.join("");
    };
    const hits = [];
    for (const rel of [...ROUTE_FILES, "worker.js", "fashion.js", "fashion-core.mjs"]) {
      const src = readFileSync(join(MODEL_DIR, rel), "utf8");
      const scan = blankStringsAndComments(rel.endsWith(".html") ? blankNonScript(src) : src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        let m;
        while ((m = re.exec(scan))) {
          hits.push(`${rel}: ${src.slice(m.index, m.index + 60).replace(/\s+/g, " ")}`);
          if (re.lastIndex === m.index) re.lastIndex++;
        }
      }
    }
    assert.deepEqual(hits, []);
  });
});
