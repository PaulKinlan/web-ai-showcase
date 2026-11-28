// Unit, BIO span merger, Unicode offset, redaction, CSV formula-safety, dynamic NLI mapping,
// worker lifecycle/FIFO, NON_LITERAL_STAGE_PATTERNS, and static-contract tests for models/rampart-pii/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  alignTokensToText,
  buildNormalizedIndexMap,
  csvCell,
  ENTITY_TYPES,
  formatCsvMatrix,
  formatExportCsv,
  ID2LABEL,
  LANGUAGE_PRESETS,
  mapNliClassProbabilities,
  mergeBioSpans,
  MODEL_ID,
  MODEL_LICENSE,
  normalizeCsvRow,
  NUM_ENTITY_TYPES,
  NUM_LABELS,
  parseBioLabel,
  parseCsvRows,
  redactText,
  rehydrateText,
  STAGE2_MODEL_ID,
  summarizeComplianceRisk,
  WASM_DTYPE,
  WASM_SIZE_BYTES,
  WASM_SIZE_MB,
} from "../models/rampart-pii/rampart-core.mjs";
import { RampartEngine, ZeroShotComplianceClient } from "../models/rampart-pii/rampart.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "rampart-pii");

// ── 1. Model Metadata & 35-Label Schema ──────────────────────────────────────

test("model metadata and 35-label BIO schema match live nationaldesignstudio/rampart/config.json", () => {
  assert.equal(MODEL_ID, "nationaldesignstudio/rampart");
  assert.equal(MODEL_LICENSE, "CC-BY-4.0");
  assert.equal(WASM_DTYPE, "q4");
  assert.equal(WASM_SIZE_BYTES, 14_693_379);
  assert.equal(WASM_SIZE_MB, 14.7);
  assert.equal(STAGE2_MODEL_ID, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(Object.keys(ID2LABEL).length, NUM_LABELS);
  assert.equal(NUM_LABELS, 35);
  assert.equal(ENTITY_TYPES.length, NUM_ENTITY_TYPES);
  assert.equal(NUM_ENTITY_TYPES, 17);
  assert.equal(ID2LABEL[0], "O");

  for (const item of ENTITY_TYPES) {
    const [bId, iId] = item.bioIds;
    assert.equal(ID2LABEL[bId], `B-${item.type}`);
    assert.equal(ID2LABEL[iId], `I-${item.type}`);
  }

  const codes = LANGUAGE_PRESETS.map((p) => p.id);
  assert.deepEqual(codes, ["en", "es", "fr", "de", "it", "pt", "nl"]);
});

// ── 2. Unicode-Safe Normalized Index Map & Alignment ─────────────────────────

test("buildNormalizedIndexMap and alignTokensToText preserve Unicode offsets across accented 7-language text", () => {
  const text = "Hola María García, François Müller en São Paulo (e\u0301cole)";
  const map = buildNormalizedIndexMap(text);
  assert.ok(map.norm.includes("maria garcia"));
  assert.ok(map.norm.includes("francois muller"));
  assert.ok(map.norm.includes("sao paulo"));
  assert.ok(map.norm.includes("ecole"));

  const rawTokens = [
    { index: 1, word: "hola", entity: "O", score: 0.99 },
    { index: 2, word: "maria", entity: "B-GIVEN_NAME", score: 0.98 },
    { index: 3, word: "gar", entity: "B-SURNAME", score: 0.95 },
    { index: 4, word: "##cia", entity: "I-SURNAME", score: 0.94 },
    { index: 5, word: ",", entity: "O", score: 0.99 },
    { index: 6, word: "fran", entity: "B-GIVEN_NAME", score: 0.96 },
    { index: 7, word: "##cois", entity: "I-GIVEN_NAME", score: 0.95 },
    { index: 8, word: "mull", entity: "B-SURNAME", score: 0.97 },
    { index: 9, word: "##er", entity: "I-SURNAME", score: 0.96 },
    { index: 10, word: "en", entity: "O", score: 0.99 },
    { index: 11, word: "sao", entity: "B-CITY", score: 0.92 },
    { index: 12, word: "paulo", entity: "I-CITY", score: 0.91 },
  ];

  const { tokens, nanCount } = alignTokensToText(rawTokens, text);
  assert.equal(nanCount, 0);
  assert.equal(tokens[1].surface, "María");
  assert.equal(tokens[2].surface, "Gar");
  assert.equal(tokens[3].surface, "cía");
  assert.equal(tokens[5].surface, "Fran");
  assert.equal(tokens[6].surface, "çois");
  assert.equal(tokens[7].surface, "Müll");
  assert.equal(tokens[8].surface, "er");
  assert.equal(tokens[10].surface, "São");
  assert.equal(tokens[11].surface, "Paulo");

  const merged = mergeBioSpans(rawTokens, text);
  assert.deepEqual(
    merged.spans.map((s) => [s.type, s.text]),
    [
      ["GIVEN_NAME", "María"],
      ["SURNAME", "García"],
      ["GIVEN_NAME", "François"],
      ["SURNAME", "Müller"],
      ["CITY", "São Paulo"],
    ],
  );
});

// ── 3. Deterministic BIO Span Merger Edge Cases ──────────────────────────────

test("mergeBioSpans handles B-/I-, subword B-TYPE continuation, trailing O subword rescue, orphan I-, and punctuation bridges", () => {
  const text = "Email clara.bennett@acme.org or call +1-415-555-0192 for Okonkwo.";
  const rawTokens = [
    { index: 1, word: "email", entity: "O", score: 0.99 },
    // Orphan I-EMAIL + punctuation O bridge + I-EMAIL continuation
    { index: 2, word: "clara", entity: "I-EMAIL", score: 0.95 },
    { index: 3, word: ".", entity: "O", score: 0.6 },
    { index: 4, word: "bennett", entity: "I-EMAIL", score: 0.96 },
    { index: 5, word: "@", entity: "I-EMAIL", score: 0.97 },
    { index: 6, word: "acme", entity: "I-EMAIL", score: 0.96 },
    { index: 7, word: ".", entity: "I-EMAIL", score: 0.94 },
    { index: 8, word: "org", entity: "I-EMAIL", score: 0.95 },
    { index: 9, word: "or", entity: "O", score: 0.99 },
    { index: 10, word: "call", entity: "O", score: 0.99 },
    // Phone with O hyphen bridges
    { index: 11, word: "+", entity: "B-PHONE", score: 0.92 },
    { index: 12, word: "1", entity: "I-PHONE", score: 0.93 },
    { index: 13, word: "-", entity: "O", score: 0.55 },
    { index: 14, word: "415", entity: "B-PHONE", score: 0.94 },
    { index: 15, word: "-", entity: "O", score: 0.55 },
    { index: 16, word: "555", entity: "I-PHONE", score: 0.95 },
    { index: 17, word: "-", entity: "I-PHONE", score: 0.95 },
    { index: 18, word: "0192", entity: "I-PHONE", score: 0.96 },
    { index: 19, word: "for", entity: "O", score: 0.99 },
    // Multi-subword surname with B-SURNAME + B-SURNAME ##subword + O ##subword tail rescue
    { index: 20, word: "okon", entity: "B-SURNAME", score: 0.91 },
    { index: 21, word: "##kw", entity: "B-SURNAME", score: 0.89 },
    { index: 22, word: "##o", entity: "O", score: 0.51 },
    { index: 23, word: ".", entity: "O", score: 0.99 },
  ];

  const res = mergeBioSpans(rawTokens, text, { minScore: 0.5 });
  assert.equal(res.nanCount, 0);
  assert.deepEqual(
    res.spans.map((s) => [s.type, s.text]),
    [
      ["EMAIL", "clara.bennett@acme.org"],
      ["PHONE", "+1-415-555-0192"],
      ["SURNAME", "Okonkwo"],
    ],
  );

  // Threshold & allowedTypes filtering
  const contactOnly = mergeBioSpans(rawTokens, text, {
    minScore: 0.93,
    allowedTypes: new Set(["EMAIL", "PHONE"]),
  });
  assert.deepEqual(
    contactOnly.spans.map((s) => s.type),
    ["EMAIL", "PHONE"],
  );
});

test("parseBioLabel and NaN score diagnostics", () => {
  assert.deepEqual(parseBioLabel("O"), { raw: "O", bioTag: "O", entityType: "O" });
  assert.deepEqual(parseBioLabel("B-TAX_ID"), { raw: "B-TAX_ID", bioTag: "B", entityType: "TAX_ID" });
  assert.deepEqual(parseBioLabel("I-ZIP_CODE"), { raw: "I-ZIP_CODE", bioTag: "I", entityType: "ZIP_CODE" });

  const { nanCount, tokens } = alignTokensToText(
    [{ index: 1, word: "clara", entity: "B-GIVEN_NAME", score: Number.NaN }],
    "Clara",
  );
  assert.equal(nanCount, 1);
  assert.equal(tokens[0].score, 0);
});

// ── 4. Redaction Modes & Client-Side Rehydration ─────────────────────────────

test("redactText supports [TYPE] tags, block masks, synthetic pseudonyms, consistent repeats, and rehydrateText()", () => {
  const text = "Clara emailed clara.b@acme.org; please reply to Clara soon.";
  const spans = [
    { type: "GIVEN_NAME", group: "identity", start: 0, end: 5, score: 0.99 },
    { type: "EMAIL", group: "contact", start: 14, end: 30, score: 0.98 },
    { type: "GIVEN_NAME", group: "identity", start: 48, end: 53, score: 0.97 },
  ];

  const tagged = redactText(text, spans, { mode: "tag" });
  assert.equal(tagged.redactedText, "[GIVEN_NAME_1] emailed [EMAIL_1]; please reply to [GIVEN_NAME_1] soon.");
  assert.equal(tagged.redactedCount, 3);

  const revealed = rehydrateText("Hi [GIVEN_NAME_1], we sent notes to [EMAIL_1].", tagged.replacements);
  assert.equal(revealed, "Hi Clara, we sent notes to clara.b@acme.org.");

  const blocked = redactText(text, spans, { mode: "block" });
  assert.ok(blocked.redactedText.includes("█████"));
  assert.ok(!blocked.redactedText.includes("Clara"));
  assert.ok(!blocked.redactedText.includes("clara.b@acme.org"));

  const pseudo = redactText(text, spans, { mode: "pseudonym" });
  assert.equal(pseudo.redactedText, "Alex emailed user1@example.invalid; please reply to Alex soon.");
});

// ── 5. RFC 4180 CSV Parsing & Formula-Safe Export ────────────────────────────

test("parseCsvRows and formula-safe RFC 4180 CSV neutralization", () => {
  const csvIn = 'id,note\r\n1,"Hello, ""Clara""\nLine 2"\r\n2,"=HYPERLINK(""https://evil.test"",""click"")"\r\n';
  const rows = parseCsvRows(csvIn);
  assert.equal(rows.length, 3);
  assert.deepEqual(rows[0], ["id", "note"]);
  assert.deepEqual(rows[1], ["1", 'Hello, "Clara"\nLine 2']);
  assert.deepEqual(rows[2], ["2", '=HYPERLINK("https://evil.test","click")']);

  assert.equal(csvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(csvCell("+1-415-555-0192"), "'+1-415-555-0192");
  assert.equal(csvCell("-42"), "'-42");
  assert.equal(csvCell("@cmd"), "'@cmd");
  assert.equal(csvCell("  =1+1"), "'  =1+1");
  assert.equal(csvCell('a, "b"'), '"a, ""b"""');

  const outCsv = formatExportCsv([{ a: "=1+1", b: "ok, fine" }], ["a", "b"]);
  assert.equal(outCsv, 'a,b\r\n\'=1+1,"ok, fine"\r\n');

  const matCsv = formatCsvMatrix([["h1", "h2"], ["+123", "safe"]]);
  assert.equal(matCsv, "h1,h2\r\n'+123,safe\r\n");
});

test("normalizeCsvRow keeps ragged CSV rows 1:1 aligned with header columns and flat batch result indices", () => {
  const raggedCsv = "id,priority,note\nR1,high\nR2,low,Clara Bennett,EXTRA_COL\nR3\n";
  const parsed = parseCsvRows(raggedCsv);
  const header = parsed[0];
  const grid = parsed.slice(1);
  assert.equal(header.length, 3);

  const flatInputs = [];
  for (const row of grid) {
    const norm = normalizeCsvRow(row, header.length);
    assert.equal(norm.length, header.length);
    for (let c = 0; c < header.length; c++) flatInputs.push(norm[c]);
  }
  assert.deepEqual(flatInputs, ["R1", "high", "", "R2", "low", "Clara Bennett", "R3", "", ""]);

  // Reconstruct via header.length iteration — resultIdx stays synchronized across every row
  let resultIdx = 0;
  const reconstructed = grid.map((row) => {
    const norm = normalizeCsvRow(row, header.length);
    const out = [];
    for (let c = 0; c < header.length; c++) {
      assert.equal(flatInputs[resultIdx], norm[c]);
      out.push(flatInputs[resultIdx++]);
    }
    return out;
  });
  assert.equal(resultIdx, flatInputs.length);
  assert.deepEqual(reconstructed[1], ["R2", "low", "Clara Bennett"]);
  assert.deepEqual(reconstructed[2], ["R3", "", ""]);
});

// ── 6. Compliance Risk Summary & Dynamic res.classNames NLI Mapping ──────────

test("summarizeComplianceRisk and mapNliClassProbabilities handle arbitrary id2label orderings", () => {
  const highRisk = summarizeComplianceRisk([
    { type: "BANK_ACCOUNT", group: "sensitive" },
    { type: "EMAIL", group: "contact" },
  ]);
  assert.equal(highRisk.severity, "bad");
  assert.ok(highRisk.regimes.includes("PCI-DSS"));
  assert.ok(highRisk.regimes.includes("GDPR"));

  const clean = summarizeComplianceRisk([]);
  assert.equal(clean.severity, "good");

  // DeBERTa-v3 ordering: [contradiction, entailment, neutral] (entailment at index 1!)
  const mappedDeberta = mapNliClassProbabilities(
    [{ label: "PCI-DSS", probs: [0.05, 0.88, 0.07], logits: [-1.2, 2.4, -0.8] }],
    ["contradiction", "entailment", "neutral"],
  );
  assert.deepEqual(mappedDeberta.indices, { contradiction: 0, entailment: 1, neutral: 2 });
  assert.equal(mappedDeberta.rows[0].entailment, 0.88);
  assert.equal(mappedDeberta.rows[0].neutral, 0.07);
  assert.equal(mappedDeberta.rows[0].contradiction, 0.05);

  // Alternative ordering: [entailment, neutral, contradiction]
  const mappedAlt = mapNliClassProbabilities(
    [{ label: "GDPR", probs: [0.91, 0.06, 0.03], logits: [3.0, -0.5, -1.8] }],
    ["ENTAILMENT", "NEUTRAL", "CONTRADICTION"],
  );
  assert.deepEqual(mappedAlt.indices, { entailment: 0, neutral: 1, contradiction: 2 });
  assert.equal(mappedAlt.rows[0].entailment, 0.91);
  assert.equal(mappedAlt.rows[0].contradiction, 0.03);
});

// ── 7. Mocked Worker Clients: FIFO, Coalesced Load, Teardown & err.isDisposed ─

function createMockWorkerFactory() {
  const spawned = [];
  const factory = () => {
    const listeners = { message: [], error: [], messageerror: [] };
    const w = {
      posted: [],
      terminated: false,
      addEventListener(type, fn) {
        listeners[type]?.push(fn);
      },
      postMessage(msg) {
        this.posted.push(msg);
      },
      terminate() {
        this.terminated = true;
      },
      emit(type, payload) {
        for (const fn of listeners[type] || []) fn(payload);
      },
    };
    spawned.push(w);
    return w;
  };
  return { spawned, factory };
}

test("RampartEngine enforces coalesced load, strict FIFO serialization, fatal teardown, and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new RampartEngine({ workerFactory: factory });

  // Coalesced concurrent load() sends only 1 load message
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "q4", sizeMB: 14.7 } });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q4");
  assert.equal(i2.device, "wasm");

  // Strict FIFO: second analyze stays queued until first resolves
  const p1 = engine.analyze("First");
  const p2 = engine.analyze("Second");
  assert.equal(spawned[0].posted.filter((m) => m.type === "analyze").length, 1);
  const firstId = spawned[0].posted.find((m) => m.type === "analyze").id;
  spawned[0].emit("message", { data: { type: "result", id: firstId, spans: [], tokens: [], ms: 12 } });
  await p1;

  // Now second analyze dispatches
  const analyzePosts = spawned[0].posted.filter((m) => m.type === "analyze");
  assert.equal(analyzePosts.length, 2);

  // dispose() immediately rejects in-flight promise with err.isDisposed = true and sends dispose message
  engine.dispose("Released");
  await assert.rejects(p2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.ok(spawned[0].posted.some((m) => m.type === "dispose"));

  // Late message from terminated worker is ignored
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal(engine.ready, false);

  // Load-phase fatal error tears down worker so Retry spawns a clean worker
  const failLoad = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("error", { message: "WASM OOM" });
  await assert.rejects(failLoad, /WASM OOM/);
  assert.equal(spawned[1].terminated, true);

  const retryLoad = engine.load();
  assert.equal(spawned.length, 3);
  spawned[2].emit("message", { data: { type: "ready", device: "wasm", dtype: "q4" } });
  await retryLoad;
  assert.equal(engine.ready, true);
  engine.dispose();
});

test("ZeroShotComplianceClient enforces strict FIFO serialization and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new ZeroShotComplianceClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await loadP;

  const c1 = client.classify("Redacted A", ["GDPR", "PCI-DSS"], true);
  const c2 = client.classify("Redacted B", ["GDPR", "PCI-DSS"], true);
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "run").id;
  spawned[0].emit("message", {
    data: { type: "result", id: id1, scored: [{ label: "GDPR", score: 0.9 }], nli: [], classNames: ["contradiction", "entailment", "neutral"], ms: 35 },
  });
  const r1 = await c1;
  assert.equal(r1.scored[0].label, "GDPR");
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 2);

  client.dispose("Released");
  await assert.rejects(c2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.equal(client.ready, false);
});

// ── 8. Exact NON_LITERAL_STAGE_PATTERNS & Static Invariant Suite ─────────────

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function stripCommentsAndStringsForStageScan(src) {
  let out = "";
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    const nxt = src[i + 1];
    if (ch === "/" && nxt === "/") {
      while (i < src.length && src[i] !== "\n") {
        out += " ";
        i++;
      }
    } else if (ch === "/" && nxt === "*") {
      out += "  ";
      i += 2;
      while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }
      if (i < src.length) {
        out += "  ";
        i += 2;
      }
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const q = ch;
      out += q;
      i++;
      while (i < src.length && src[i] !== q) {
        if (src[i] === "\\") {
          out += "  ";
          i += 2;
        } else {
          out += src[i] === "\n" ? "\n" : " ";
          i++;
        }
      }
      if (i < src.length) {
        out += q;
        i++;
      }
    } else {
      out += ch;
      i++;
    }
  }
  return out;
}

test("all 5 routes, worker, client, CSS, and schemas satisfy strict static contracts and NON_LITERAL_STAGE_PATTERNS", () => {
  const walkFiles = (d) => {
    const out = [];
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, ent.name);
      if (ent.isDirectory()) out.push(...walkFiles(full));
      else out.push(full);
    }
    return out;
  };
  const allFiles = walkFiles(MODEL_DIR);

  // Zero bundled media files & no acceptance.json
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), [], "Zero bundled raster/audio files allowed");
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false, "Must not create acceptance.json");

  const pinRe = /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);

    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `${rel} must use --good/--bad, never --ok/--err`);
    if (f.endsWith(".css") || f.endsWith(".js") || f.endsWith(".mjs") || f.endsWith(".html")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} must contain zero raw hex colors`);
    }
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Non-semver runtime pin "${m[0]}" in ${rel}`);
    }

    if (f.endsWith(".js") || f.endsWith(".mjs")) {
      const scan = stripCommentsAndStringsForStageScan(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const m = re.exec(scan);
        assert.equal(m, null, `Non-literal stage load in ${rel}: ${m ? src.slice(m.index, m.index + 80) : ""}`);
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)) {
        const scan = stripCommentsAndStringsForStageScan(sm[1]);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const m = re.exec(scan);
          assert.equal(m, null, `Non-literal stage load in ${rel}: ${m ? sm[1].slice(m.index, m.index + 80) : ""}`);
        }
      }
    }
  }

  // Worker invariants
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/, "worker.js must use shared ../../lib/webai.js");
  assert.match(
    workerSrc,
    /pipeline\(\s*"token-classification",\s*"nationaldesignstudio\/rampart"/,
    "worker.js must pass literal model ID to pipeline()",
  );
  assert.match(workerSrc, /device:\s*"wasm"/);
  assert.match(workerSrc, /dtype:\s*"q4"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;[\s\S]*?enqueueOp/);
  assert.match(workerSrc, /await ensureLoaded\([\s\S]*?const myLoadEpoch = loadEpoch;/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch\) return;/);

  // Client invariants
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "rampart.js"), "utf8");
  assert.match(clientSrc, /new URL\("\.\.\/zero-shot-text\/worker\.js",\s*import\.meta\.url\)/);
  assert.match(clientSrc, /err\.isDisposed = true/);

  // All 5 HTML routes structural checks
  const routes = [
    { rel: "models/rampart-pii/index.html", canonical: "https://webai.show/models/rampart-pii/" },
    { rel: "models/rampart-pii/basics/index.html", canonical: "https://webai.show/models/rampart-pii/basics/" },
    { rel: "models/rampart-pii/practical/index.html", canonical: "https://webai.show/models/rampart-pii/practical/" },
    { rel: "models/rampart-pii/wild/index.html", canonical: "https://webai.show/models/rampart-pii/wild/" },
    { rel: "models/rampart-pii/multi-model/index.html", canonical: "https://webai.show/models/rampart-pii/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /<nav class="crumbs"/, `${rel} missing <nav class="crumbs">`);
    assert.match(html, /createModelLoader\(/, `${rel} missing createModelLoader`);
    assert.match(html, /modelId:\s*"nationaldesignstudio\/rampart"/, `${rel} missing literal Rampart modelId`);
    assert.match(html, /CC-BY-4\.0/, `${rel} must disclose CC-BY-4.0 prominently`);
    assert.match(html, /details class="show-code"/, `${rel} missing Show the code`);
    assert.match(html, /pagehide/, `${rel} missing pagehide cleanup`);
    assert.match(html, /isDisposed/, `${rel} must suppress err.isDisposed`);
  }

  // Multi-model specific checks
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(mmHtml, /mapNliClassProbabilities\(/);

  // Practical monotonic renderSeq & ragged CSV alignment checks
  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(practicalHtml, /let renderSeq = 0;/);
  assert.match(practicalHtml, /const myRender = \+\+renderSeq;/);
  assert.match(practicalHtml, /if \(myRender !== renderSeq\) return;/);
  assert.match(practicalHtml, /normalizeCsvRow\(cellGrid\[r\], header\.length\)/);
  assert.match(practicalHtml, /for \(let c = 0; c < header\.length; c\+\+\)/);

  // Exact Show the code data-lines boundaries across all 5 HTML routes
  let totalShowCode = 0;
  for (const { rel } of routes) {
    const routePath = path.join(ROOT, rel);
    const html = fs.readFileSync(routePath, "utf8");
    const dir = path.dirname(routePath);
    for (const m of html.matchAll(/<details\s+class="show-code"\s+data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)) {
      totalShowCode += 1;
      const srcPath = path.resolve(dir, m[1]);
      const startLine = Number(m[2]);
      const endLine = Number(m[3]);
      assert.ok(fs.existsSync(srcPath), `${rel}: missing show-code target ${m[1]}`);
      const lines = fs.readFileSync(srcPath, "utf8").split("\n");
      assert.ok(startLine >= 1 && endLine <= lines.length && startLine < endLine, `${rel}: bad range ${startLine}-${endLine} for ${m[1]}`);
      const first = lines[startLine - 1];
      const last = lines[endLine - 1];
      assert.match(first, /^(?:export\s+)?(?:async\s+)?(?:function|class|const)\s+/, `${rel} ${m[1]}:${startLine} must start on a declaration, got: "${first}"`);
      assert.equal(last, "}", `${rel} ${m[1]}:${endLine} must end cleanly on closing "}", got: "${last}"`);
    }
  }
  assert.equal(totalShowCode, 11, "Expected 11 Show the code disclosures across all 5 routes");

  // Schema validation for conformance.json & _questions.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), [], "conformance.json must pass validateSuite()");

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique()");
  assert.ok(Array.isArray(critique.followUpGoals) && critique.followUpGoals.length > 0);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind), `Invalid followUpGoal kind: ${g.kind}`);
  }
});
