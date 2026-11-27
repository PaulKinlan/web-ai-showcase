import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  AA_GROUPS,
  AA_META,
  AMINO_ACIDS,
  AMINO_BY_GROUP,
  AMINO_LIST,
  buildDmsMatrix,
  classifyVariantEffect,
  computeConservationIndex,
  computeEntropy,
  computeKlDivergence,
  computeLlr,
  computeLlrFromProbs,
  computePearson,
  computePseudoLogLikelihood,
  computeSequenceProfile,
  computeSpearman,
  EVOLUTION_SEEDS,
  formatDmsCsv,
  formatDmsJson,
  MAX_AA_ENTROPY,
  parseProteinSequence,
  pickEvolutionCandidate,
  PROTEIN_PRESETS,
} from "../models/esm-protein/esm-core.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("AA_META, AA_GROUPS, PROTEIN_PRESETS, and EVOLUTION_SEEDS cover canonical biochemistry and real proteins", () => {
  assert.equal(AMINO_LIST.length, 20);
  assert.equal(AMINO_ACIDS.length, 20);
  assert.equal(Object.keys(AA_META).length, 20);
  assert.equal(AMINO_BY_GROUP.length, 20);
  assert.equal(new Set(AMINO_BY_GROUP).size, 20);

  const expectedGroups = new Set(["hydrophobic", "polar", "positive", "negative", "aromatic", "special"]);
  assert.deepEqual(new Set(AA_GROUPS.map((g) => g.id)), expectedGroups);

  for (const aa of AMINO_LIST) {
    const m = AA_META[aa];
    assert.ok(m, `missing AA_META for ${aa}`);
    assert.equal(m.code, aa);
    assert.equal(m.code3.length, 3);
    assert.ok(expectedGroups.has(m.group));
    assert.ok(Number.isFinite(m.hydropathy));
    assert.ok(m.mw > 70 && m.mw < 210);
    assert.ok(Number.isFinite(m.charge));
  }

  // Known classic protein features
  const hbb = PROTEIN_PRESETS.find((p) => p.id === "hbb");
  assert.ok(hbb);
  assert.equal(hbb.seq[5], "E", "HBB position 6 (0-based 5) is wild-type E");
  assert.equal(hbb.featuredMutation.wt, "E");
  assert.equal(hbb.featuredMutation.mut, "V");

  const insulin = PROTEIN_PRESETS.find((p) => p.id === "insulin-b");
  assert.ok(insulin);
  assert.equal(insulin.seq[6], "C", "Insulin B C7 disulfide cysteine");
  assert.equal(insulin.seq[18], "C", "Insulin B C19 disulfide cysteine");

  const gfp = PROTEIN_PRESETS.find((p) => p.id === "gfp-loop");
  assert.ok(gfp);
  assert.ok(gfp.seq.includes("SYG"), "GFP preset contains SYG chromophore triad");

  const ubi = PROTEIN_PRESETS.find((p) => p.id === "ubiquitin");
  assert.ok(ubi);
  assert.equal(ubi.seq[5], "K", "Ubiquitin K6");

  assert.ok(EVOLUTION_SEEDS.length >= 4);
  for (const seed of EVOLUTION_SEEDS) {
    assert.equal(seed.seq.length, seed.wildType.length);
    assert.notEqual(seed.seq, seed.wildType);
  }
});

test("parseProteinSequence strips FASTA headers, whitespace, XSS payloads, enforces valid AAs, and tracks <mask>", () => {
  const fasta = `>sp|P68871|HBB_HUMAN Hemoglobin subunit beta\n  vhl tpe eks 123! <script>alert(1)</script>\n  avtalwgk`;
  const p1 = parseProteinSequence(fasta);
  assert.equal(p1.header, "sp|P68871|HBB_HUMAN Hemoglobin subunit beta");
  assert.match(p1.sequence, /^[ACDEFGHIKLMNPQRSTVWY]+$/);
  assert.ok(p1.sequence.startsWith("VHLTPEEKS"));
  assert.ok(p1.droppedCount > 0);
  assert.equal(p1.hasExplicitMask, false);
  assert.equal(p1.maskPos, null);

  // Explicit <mask> tracking
  const withMask = parseProteinSequence(">HBB\nVHLTP<mask>EKSAV");
  assert.equal(withMask.sequence, "VHLTPEKSAV");
  assert.equal(withMask.hasExplicitMask, true);
  assert.equal(withMask.maskPos, 5);

  // Clamping requested maskPos & maxLength
  const clamped = parseProteinSequence("ACDEFGHIKLMNPQRSTVWY", { maxLength: 10, maskPos: 99 });
  assert.equal(clamped.sequence, "ACDEFGHIKL");
  assert.equal(clamped.truncated, true);
  assert.equal(clamped.maskPos, 9);
});

test("computeLlr, computeEntropy, computeKlDivergence, computeSpearman, and computePearson obey exact math", () => {
  // LLR
  assert.ok(Math.abs(computeLlr(-2.5, -0.5) - -2.0) < 1e-12);
  assert.equal(computeLlr(Number.NaN, -1), 0);
  assert.ok(Math.abs(computeLlrFromProbs(0.05, 0.5) - Math.log(0.1)) < 1e-9);

  // Variant tiers
  assert.equal(classifyVariantEffect(0, true).tier, "wild-type");
  assert.equal(classifyVariantEffect(0.4, false).tier, "favorable");
  assert.equal(classifyVariantEffect(-1.2, false).tier, "tolerated");
  assert.equal(classifyVariantEffect(-3.5, false).tier, "ambiguous");
  assert.equal(classifyVariantEffect(-6.8, false).tier, "damaging");

  // Entropy
  const uniform = Object.fromEntries(AMINO_LIST.map((aa) => [aa, 1 / 20]));
  assert.ok(Math.abs(computeEntropy(uniform) - MAX_AA_ENTROPY) < 1e-9);
  assert.ok(Math.abs(computeConservationIndex(uniform) - 0) < 1e-9);

  const delta = Object.fromEntries(AMINO_LIST.map((aa) => [aa, aa === "G" ? 1 : 0]));
  assert.equal(computeEntropy(delta), 0);
  assert.equal(computeConservationIndex(delta), 1);

  const halfHalf = [0.5, 0.5, 0, 0];
  assert.ok(Math.abs(computeEntropy(halfHalf) - 1.0) < 1e-9);

  // KL divergence
  assert.equal(computeKlDivergence(uniform, uniform), 0);
  const skewed = Object.fromEntries(AMINO_LIST.map((aa, i) => [aa, i === 0 ? 0.62 : 0.38 / 19]));
  const klBits = computeKlDivergence(skewed, uniform, { unit: "bits" });
  const klNats = computeKlDivergence(skewed, uniform, { unit: "nats" });
  assert.ok(klBits > 0.5);
  assert.ok(Math.abs(klBits * Math.LN2 - klNats) < 1e-9);

  // Spearman & Pearson (including ties and constant edge cases)
  assert.ok(Math.abs(computeSpearman([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) - 1) < 1e-9);
  assert.ok(Math.abs(computeSpearman([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]) - -1) < 1e-9);
  assert.ok(Math.abs(computeSpearman([1, 2, 2, 4], [2, 3, 3, 9]) - 1) < 1e-9);
  assert.equal(computeSpearman([5, 5, 5], [1, 2, 3]), 0);
  assert.ok(Math.abs(computePearson([1, 2, 3], [2, 4, 6]) - 1) < 1e-9);
  assert.equal(computePearson([1, 1, 1], [1, 2, 3]), 0);
});

test("computeSequenceProfile computes exact MW (with water loss), pH 7.4 charge, and GRAVY", () => {
  const empty = computeSequenceProfile("");
  assert.equal(empty.length, 0);
  assert.equal(empty.mwDa, 0);
  assert.equal(empty.mwKda, 0);

  // Simple tripeptide K-D-I: charge = +1 + (-1) + 0 = 0; hydro = (-3.9 - 3.5 + 4.5) / 3 = -0.967
  const prof = computeSequenceProfile("KDI");
  assert.equal(prof.length, 3);
  assert.equal(prof.netCharge, 0);
  const expectedMw = AA_META.K.mw + AA_META.D.mw + AA_META.I.mw - 2 * 18.01528;
  assert.ok(Math.abs(prof.mwDa - expectedMw) < 0.02);
  assert.ok(Math.abs(prof.mwKda - expectedMw / 1000) < 0.002);
  assert.ok(Math.abs(prof.gravy - (-3.9 - 3.5 + 4.5) / 3) < 0.002);
  assert.equal(prof.groupCounts.positive, 1);
  assert.equal(prof.groupCounts.negative, 1);
  assert.equal(prof.groupCounts.hydrophobic, 1);
});

test("buildDmsMatrix, formatDmsCsv, formatDmsJson, and pickEvolutionCandidate work end-to-end", () => {
  const seq = "VHLTP";
  const makeProbs = (favAA) => {
    const probs = {};
    const logProbs = {};
    for (const aa of AMINO_LIST) {
      probs[aa] = aa === favAA ? 0.62 : 0.38 / 19;
      logProbs[aa] = Math.log(probs[aa]);
    }
    return { probs, logProbs };
  };

  const scanRows = [
    { pos: 0, wt: "V", ...makeProbs("V") },
    { pos: 1, wt: "H", ...makeProbs("H") },
    { pos: 2, wt: "L", ...makeProbs("E") }, // strong improvement opportunity L->E
    { pos: 3, wt: "T", ...makeProbs("T") },
  ];

  const matrix = buildDmsMatrix(seq, scanRows);
  assert.equal(matrix.length, 4);
  assert.equal(matrix.rows[0].cells.length, 20);
  assert.equal(matrix.summary.variantCount, 4 * 19);

  // Strictly conserved window (every non-WT substitution has negative LLR): maxLlr must stay < 0, not clamp to 0
  const conservedMatrix = buildDmsMatrix("VH", [
    { pos: 0, wt: "V", ...makeProbs("V") },
    { pos: 1, wt: "H", ...makeProbs("H") },
  ]);
  assert.ok(conservedMatrix.summary.maxLlr < 0, `expected negative maxLlr, got ${conservedMatrix.summary.maxLlr}`);
  assert.ok(conservedMatrix.summary.minLlr <= conservedMatrix.summary.maxLlr);

  const csv = formatDmsCsv(matrix);
  const csvLines = csv.trim().split("\n");
  assert.equal(csvLines[0], "position,wild_type,mutant,variant,prob_mut,prob_wt,llr,entropy_bits,effect_tier");
  assert.equal(csvLines.length, 1 + 4 * 20);

  const json = JSON.parse(formatDmsJson(matrix, { ms: 123 }));
  assert.equal(json.schema, "web-ai-showcase.esm2-dms.v1");
  assert.equal(json.latencyMs, 123);
  assert.equal(json.positions.length, 4);
  assert.equal(json.positions[0].variants.length, 20);
  assert.match(json.disclaimer, /not clinical pathogenicity/i);

  // Directed evolution: greedy picks pos 2 (L->E)
  const pll = computePseudoLogLikelihood(seq, scanRows);
  assert.ok(pll.meanPll < 0 && pll.perplexity > 1);

  const greedy = pickEvolutionCandidate(seq, scanRows, { mode: "greedy" });
  assert.equal(greedy.mutated, true);
  assert.equal(greedy.pos, 2);
  assert.equal(greedy.fromAA, "L");
  assert.equal(greedy.toAA, "E");
  assert.equal(greedy.newSeq, "VHETP");
  assert.ok(greedy.llrGain > 3);

  // Respects locked positions
  const locked = pickEvolutionCandidate(seq, scanRows, {
    mode: "greedy",
    lockedPositions: new Set([2]),
  });
  assert.equal(locked.mutated, false);
  assert.equal(locked.newSeq, seq);

  // Temperature sampling with deterministic rng
  const sampled = pickEvolutionCandidate(seq, scanRows, {
    mode: "sample",
    temperature: 0.7,
    rng: () => 0.25,
  });
  assert.equal(sampled.mutated, true);
  assert.equal(sampled.pos, 2);
});

test("EsmEngine and Esm35mEngine coalesce load(), guard worker identity on error/messageerror, respawn on Retry, and reject on dispose()", async () => {
  const instances = [];
  class MockWorker {
    constructor(url) {
      this.url = String(url);
      this.listeners = new Map();
      this.posted = [];
      this.terminated = 0;
      instances.push(this);
    }
    addEventListener(type, fn) {
      const list = this.listeners.get(type) || [];
      list.push(fn);
      this.listeners.set(type, list);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {
      this.terminated++;
    }
    emit(type, evt) {
      for (const fn of this.listeners.get(type) || []) fn(evt);
    }
  }

  const prevWorker = globalThis.Worker;
  globalThis.Worker = MockWorker;
  try {
    const { EsmEngine, Esm35mEngine } = await import("../models/esm-protein/esm.js");

    // 1) Coalescing concurrent load() + ready + predict
    const eng8 = new EsmEngine();
    const l1 = eng8.load();
    const l2 = eng8.load();
    const w1 = instances.at(-1);
    assert.equal(w1.posted.filter((m) => m.type === "load").length, 1, "concurrent load() posts once");
    w1.emit("message", { data: { type: "ready", device: "wasm" } });
    assert.deepEqual(await Promise.all([l1, l2]), ["wasm", "wasm"]);
    assert.equal(eng8.ready, true);

    // 2) Fatal "error" terminates worker, rejects pending, and Retry spawns a fresh worker
    const inflight = eng8.predict("VHLTPEE", 5);
    w1.emit("error", { message: "WASM OOM crash" });
    await assert.rejects(inflight, /WASM OOM crash/);
    assert.equal(w1.terminated, 1);
    assert.equal(eng8.worker, null);
    assert.equal(eng8.ready, false);

    const retryLoad = eng8.load();
    const w2 = instances.at(-1);
    assert.notEqual(w2, w1, "Retry spawns a fresh worker");
    // Stale event from dead w1 must be ignored by worker-identity guard!
    w1.emit("message", { data: { type: "ready", device: "stale" } });
    w1.emit("error", { message: "stale error" });
    assert.equal(eng8.worker, w2, "stale worker events must not corrupt fresh worker");
    w2.emit("message", { data: { type: "ready", device: "wasm" } });
    assert.equal(await retryLoad, "wasm");

    // 3) Fatal "messageerror" terminates worker & rejects cleanly
    const scanP = eng8.scanMatrix("VHLTPEE", 0, 5);
    w2.emit("messageerror", {});
    await assert.rejects(scanP, /deserialization/i);
    assert.equal(w2.terminated, 1);
    assert.equal(eng8.worker, null);

    // 4) Explicit dispose() rejects in-flight immediately without deadlock
    const reload3 = eng8.load();
    const w3 = instances.at(-1);
    eng8.dispose("User cleared cache");
    assert.equal(w3.terminated, 1);
    assert.equal(eng8.worker, null);
    await assert.rejects(reload3, /User cleared cache/);
    await assert.rejects(eng8.predict("VHLT", 0), /not loaded/i);

    // 5) Worker { type: "error" } during load() terminates worker & allows clean Retry respawn (8M + 35M)
    const eng8ErrLoad = new EsmEngine();
    const failLoad8 = eng8ErrLoad.load();
    const w8Fail = instances.at(-1);
    w8Fail.emit("message", { data: { type: "error", message: "Network offline during 8M fetch" } });
    await assert.rejects(failLoad8, /Network offline during 8M fetch/);
    assert.equal(w8Fail.terminated, 1, "8M worker terminated on load error message");
    assert.equal(eng8ErrLoad.worker, null);
    assert.equal(eng8ErrLoad.ready, false);
    const retry8AfterErr = eng8ErrLoad.load();
    const w8Retry = instances.at(-1);
    assert.notEqual(w8Retry, w8Fail, "8M Retry after load error spawns fresh worker");
    w8Retry.emit("message", { data: { type: "ready", device: "wasm" } });
    assert.equal(await retry8AfterErr, "wasm");

    // 6) Esm35mEngine Stage 2 load error -> terminate -> Retry respawn + serialized concurrent scan() queue
    const eng35 = new Esm35mEngine();
    const failLoad35 = eng35.load();
    const w35Fail = instances.at(-1);
    w35Fail.emit("message", { data: { type: "error", message: "35M weight fetch failed" } });
    await assert.rejects(failLoad35, /35M weight fetch failed/);
    assert.equal(w35Fail.terminated, 1, "35M worker terminated on load error message");
    assert.equal(eng35.worker, null);
    assert.equal(eng35.ready, false);

    const p35a = eng35.load();
    const p35b = eng35.load();
    const w35 = instances.at(-1);
    assert.notEqual(w35, w35Fail, "35M Retry spawns a fresh worker");
    assert.equal(w35.posted.filter((m) => m.type === "load").length, 1);
    w35.emit("message", { data: { type: "ready", device: "wasm" } });
    assert.deepEqual(await Promise.all([p35a, p35b]), ["wasm", "wasm"]);

    // Non-integer position rejected cleanly
    await assert.rejects(eng35.scan("VHLTPEE", 1.5), /Invalid sequence or residue position/);
    await assert.rejects(eng35.scan("VHLTPEE", Number.NaN), /Invalid sequence or residue position/);

    // Concurrent scan() calls MUST serialize: only 1 scan message posted until first result resolves
    const scanA = eng35.scan("VHLTPEE", 5);
    const scanB = eng35.scan("VHLTPEE", 2);
    const scansPosted1 = w35.posted.filter((m) => m.type === "scan");
    assert.equal(scansPosted1.length, 1, "only one 35M scan posted while in-flight");
    assert.equal(scansPosted1[0].pos, 5);

    w35.emit("message", {
      data: { type: "result", id: scansPosted1[0].id, pos: 5, wtAA: "E", probs: { E: 0.7 }, ms: 42, device: "wasm" },
    });
    const resA = await scanA;
    assert.equal(resA.wtAA, "E");
    assert.equal(resA.ms, 42);

    const scansPosted2 = w35.posted.filter((m) => m.type === "scan");
    assert.equal(scansPosted2.length, 2, "second queued 35M scan dispatches after first completes");
    assert.equal(scansPosted2[1].pos, 2);
    w35.emit("message", {
      data: { type: "result", id: scansPosted2[1].id, pos: 2, wtAA: "L", probs: { L: 0.6 }, ms: 38, device: "wasm" },
    });
    const resB = await scanB;
    assert.equal(resB.wtAA, "L");

    // Dispose/messageerror rejects BOTH in-flight AND queued 35M scans cleanly
    const pendingInFlight = eng35.scan("VHLTPEE", 1);
    const pendingQueued = eng35.scan("VHLTPEE", 3);
    w35.emit("messageerror", {});
    await assert.rejects(pendingInFlight, /deserialization/i);
    await assert.rejects(pendingQueued, /deserialization/i);
    assert.equal(w35.terminated, 1);
    assert.equal(eng35.worker, null);
  } finally {
    globalThis.Worker = prevWorker;
  }
});

test("all 5 esm-protein routes satisfy design tokens, safe DOM, ladder-nav, >=44px, Show-the-code, and zero bundled media invariants", () => {
  const routes = [
    { rel: "models/esm-protein/index.html", rung: null },
    { rel: "models/esm-protein/basics/index.html", rung: "basics" },
    { rel: "models/esm-protein/practical/index.html", rung: "practical" },
    { rel: "models/esm-protein/wild/index.html", rung: "wild" },
    { rel: "models/esm-protein/multi-model/index.html", rung: "multi-model" },
  ];

  for (const { rel, rung } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /\/web-ai-showcase\/public\/styles\.css/, `${rel} links shared styles.css`);
    assert.match(html, /createModelLoader/, `${rel} uses createModelLoader`);
    assert.match(html, /<main[\s>]/, `${rel} has <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} has .ladder-nav`);
    assert.match(html, /aria-live="polite"/, `${rel} has polite aria-live status`);
    assert.match(html, /pagehide/, `${rel} cleans up on pagehide`);
    assert.match(html, /runSeq/, `${rel} uses monotonic runSeq guard`);
    assert.doesNotMatch(html, /\.innerHTML\s*=/, `${rel} must never assign .innerHTML`);

    // Zero raw hex colors in CSS <style> blocks
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens only (no raw hex)`,
      );
    }

    if (rung) {
      assert.match(
        html,
        new RegExp(`href="https://webai\\.show/models/esm-protein/${rung}/"`),
        `${rel} has canonical URL`,
      );
      assert.match(html, /class="status err"/, `${rel} exposes visible .status.err`);
      assert.match(html, /min-block-size:\s*44px/, `${rel} enforces >=44px interactive controls`);
    }
  }

  // Shared esm.js has zero raw hex and zero .innerHTML
  const esmJs = fs.readFileSync(path.join(ROOT, "models/esm-protein/esm.js"), "utf8");
  assert.doesNotMatch(esmJs, /\.innerHTML\s*=/, "esm.js must never assign .innerHTML");
  assert.doesNotMatch(esmJs, /#[0-9a-fA-F]{3,8}\b/, "esm.js ESM_CSS must use design tokens only");

  // worker.js always posts ready on "load" and serializes inference via inferChain + activeJobId
  const workerJs = fs.readFileSync(path.join(ROOT, "models/esm-protein/worker.js"), "utf8");
  assert.match(
    workerJs,
    /if\s*\(type\s*===\s*"load"\)\s*\{\s*try\s*\{\s*await\s+ensureLoaded\(\);\s*post\(\{\s*type:\s*"ready"/,
    "worker.js must always emit ready on load",
  );
  assert.match(workerJs, /let inferChain = Promise\.resolve\(\);/);
  assert.match(workerJs, /const jobId = \+\+activeJobId;/);
  assert.match(workerJs, /if\s*\(jobId\s*!==\s*activeJobId\)/);

  // Practical clears stale outputs on preset switch / custom apply; Wild guards busy & converged
  const practicalHtml = fs.readFileSync(path.join(ROOT, "models/esm-protein/practical/index.html"), "utf8");
  assert.match(practicalHtml, /function clearScanOutputs\(\)/);
  assert.equal((practicalHtml.match(/clearScanOutputs\(\);/g) || []).length, 2);

  const wildHtml = fs.readFileSync(path.join(ROOT, "models/esm-protein/wild/index.html"), "utf8");
  assert.match(wildHtml, /if\s*\(!ready\s*\|\|\s*busy\s*\|\|\s*!engine/);
  assert.match(wildHtml, /let converged = false;/);
  assert.match(wildHtml, /const candidateSeq = pick\.newSeq;/);

  // Overview preserves original identity & IDs
  const overviewHtml = fs.readFileSync(path.join(ROOT, "models/esm-protein/index.html"), "utf8");
  for (const id of ["model-loader", "chips", "seq", "scanBtn", "seqView", "pred", "status"]) {
    assert.match(overviewHtml, new RegExp(`id="${id}"`), `overview preserves id="${id}"`);
  }

  // Basics </> Show the code panels reference exact in-bounds complete functions
  const basicsHtml = fs.readFileSync(path.join(ROOT, "models/esm-protein/basics/index.html"), "utf8");
  assert.match(basicsHtml, /lib\/show-code\.js/);
  const showCodeMatches = [...basicsHtml.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
  assert.ok(showCodeMatches.length >= 2, "basics has at least two Show the code panels");
  for (const [, src, s, e] of showCodeMatches) {
    const resolved = path.resolve(ROOT, "models/esm-protein/basics", src);
    const lines = fs.readFileSync(resolved, "utf8").split("\n");
    const start = Number(s);
    const end = Number(e);
    assert.ok(start >= 1 && end >= start && end <= lines.length, `valid range ${start}-${end} for ${src}`);
    const slice = lines.slice(start - 1, end).join("\n");
    assert.match(slice, /\bfunction\b/, `${src} slice starts/includes function declaration`);
    assert.equal(lines[end - 1].trim(), "}", `${src} line ${end} ends cleanly on closing brace`);
  }

  // Multi-model reuses protein-mutation-oracle/worker.js + per-stage busy flags & isolated onDispose
  const multiHtml = fs.readFileSync(path.join(ROOT, "models/esm-protein/multi-model/index.html"), "utf8");
  assert.match(multiHtml, /\.\.\/\.\.\/protein-mutation-oracle\/worker\.js/);
  assert.match(multiHtml, /Xenova\/esm2_t6_8M_UR50D/);
  assert.match(multiHtml, /Xenova\/esm2_t12_35M_UR50D/);
  assert.match(multiHtml, /let smallBusy = false;/);
  assert.match(multiHtml, /let largeBusy = false;/);
  assert.match(multiHtml, /return smallBusy \|\| largeBusy;/);

  // Zero bundled audio or raster image files anywhere under models/esm-protein/
  const walk = (dir) => {
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) walk(full);
      else {
        assert.doesNotMatch(
          ent.name,
          /\.(wav|mp3|ogg|webm|flac|m4a|aac|opus|mp4|mkv|mov|png|jpe?g|webp|avif|gif)$/i,
          `no bundled audio/raster files under models/esm-protein: ${full}`,
        );
      }
    }
  };
  walk(path.join(ROOT, "models/esm-protein"));
});
