import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ADVERSARIAL_PRESETS,
  ALL_CATEGORIES,
  applyRedaction,
  BASICS_PRESETS,
  BATCH_PRESETS,
  blackoutValue,
  categoriesInGroup,
  chunkTextWithOffsets,
  compareSentimentPreservation,
  computeExposureScore,
  createPseudonymVault,
  defaultGroupPolicies,
  escapeCsvCell,
  evaluateStressTargets,
  filterSpansByThreshold,
  formatAuditCsv,
  formatAuditJson,
  formatMultiModelCsv,
  getTaxonomyByGroup,
  GROUP_ORDER,
  groupOf,
  GROUPS,
  locateTokens,
  mergeBioTokens,
  mergeChunkSpans,
  MODEL_ID,
  parseBatchRecords,
  partialMaskValue,
  POLICY_PRESETS,
  PRIVACY_SENTIMENT_PRESETS,
  redactWithPlaceholders,
  restoreFromVault,
  SENTIMENT_MODEL_ID,
  trimSpan,
  TYPE_GROUP,
} from "../models/pii-detection-redaction/pii-core.mjs";

import {
  groupStyleCSS,
  PII_CSS,
  PIIEngine,
  SentimentStageClient,
} from "../models/pii-detection-redaction/pii.js";

const ROOT = path.resolve(import.meta.dirname, "..");

test("60-category taxonomy, 9 groups + other, and design-system-only tokens", () => {
  assert.equal(MODEL_ID, "phatvo/deberta_finetuned_pii-ONNX");
  assert.equal(SENTIMENT_MODEL_ID, "Xenova/distilbert-base-uncased-finetuned-sst-2-english");
  assert.equal(ALL_CATEGORIES.length, 60, "must expose all 60 PII categories");
  assert.equal(Object.keys(TYPE_GROUP).length, 60);
  assert.equal(GROUP_ORDER.length, 10, "9 named groups + other fallback");

  for (const gId of GROUP_ORDER) {
    const grp = GROUPS[gId];
    assert.ok(grp, `missing group ${gId}`);
    assert.doesNotMatch(grp.color, /#[0-9a-fA-F]{3,8}\b/, `group ${gId} color must use CSS tokens, no raw hex`);
    assert.match(grp.color, /var\(--/, `group ${gId} color must reference design-system token`);
  }

  assert.equal(groupOf("EMAIL"), "contact");
  assert.equal(groupOf("B-EMAIL"), "contact");
  assert.equal(groupOf("I-CREDITCARDNUMBER"), "financial");
  assert.equal(groupOf("SSN"), "secret");
  assert.equal(groupOf("BITCOINADDRESS"), "crypto");
  assert.equal(groupOf("UNKNOWN_CUSTOM"), "other");
  assert.ok(categoriesInGroup("secret").includes("PASSWORD"));
  assert.equal(getTaxonomyByGroup().reduce((n, g) => n + g.categories.length, 0), 60);
});

test("preset suites cover all four rungs cleanly", () => {
  assert.ok(BASICS_PRESETS.length >= 5);
  assert.ok(BATCH_PRESETS.length >= 3);
  assert.ok(ADVERSARIAL_PRESETS.length >= 5);
  assert.ok(PRIVACY_SENTIMENT_PRESETS.length >= 5);
  assert.ok(POLICY_PRESETS.length >= 3);
  for (const p of ADVERSARIAL_PRESETS) {
    assert.ok(p.targets.length >= 3, `${p.id} defines >= 3 ground-truth stress targets`);
    for (const t of p.targets) {
      assert.ok(p.text.includes(t.value), `stress preset ${p.id} text contains target ${t.value}`);
    }
  }
});

test("locateTokens, trimSpan, mergeBioTokens, and filterSpansByThreshold align exact offsets and stitch subwords", () => {
  const text = 'Email ("sam.lee@acme.io") or call 415-555-0182.';
  const rawTokens = [
    { entity: "B-EMAIL", word: '▁("sam', score: 0.96, index: 2 },
    { entity: "I-EMAIL", word: ".lee", score: 0.98, index: 3 },
    { entity: "I-EMAIL", word: "@acme", score: 0.99, index: 4 },
    { entity: "I-EMAIL", word: '.io")', score: 0.95, index: 5 },
    { entity: "B-PHONE_NUMBER", word: "▁415", score: 0.62, index: 8 },
    { entity: "B-PHONE_NUMBER", word: "-555-0182.", score: 0.68, index: 9 }, // continuation B- without leading ▁
  ];

  const located = locateTokens(rawTokens, text);
  assert.equal(located[0].start, text.indexOf('("sam'));
  assert.equal(located[3].end, text.indexOf('.io")') + 5);

  const spans = mergeBioTokens(located, text);
  assert.equal(spans.length, 2);
  assert.equal(spans[0].type, "EMAIL");
  assert.equal(spans[0].text, "sam.lee@acme.io");
  assert.equal(text.slice(spans[0].start, spans[0].end), "sam.lee@acme.io");
  assert.equal(spans[0].tokenCount, 4);

  assert.equal(spans[1].type, "PHONE_NUMBER");
  assert.equal(spans[1].text, "415-555-0182");
  assert.equal(text.slice(spans[1].start, spans[1].end), "415-555-0182");

  // Live threshold filter drops 0.65 phone at 0.80 while retaining 0.97 email
  const highThr = filterSpansByThreshold(spans, 0.8);
  assert.equal(highThr.length, 1);
  assert.equal(highThr[0].type, "EMAIL");

  // Boundary trim sanity
  const trimmed = trimSpan({ start: 0, end: 11 }, '("abc@x.io")');
  assert.equal('("abc@x.io")'.slice(trimmed.start, trimmed.end), "abc@x.io");
});

test("multi-strategy redaction engine handles all 4 strategies, keep policies, and reversible pseudonym vault round-trip", () => {
  const text =
    "Jordan Mitchell (jordan.mitchell@gmail.com) paid with 4539 1488 0343 6467, SSN 078-05-1120, pass Tr0ub4dor&3, IP 192.168.1.24, BTC 1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa, reply to jordan.mitchell@gmail.com on 2026-07-14.";

  const spanOf = (sub, type, fromIdx = 0) => {
    const start = text.indexOf(sub, fromIdx);
    assert.ok(start >= 0, `expected substring ${sub}`);
    return { type, start, end: start + sub.length, text: sub, score: 0.97 };
  };

  const firstEmail = spanOf("jordan.mitchell@gmail.com", "EMAIL", 0);
  const secondEmail = spanOf("jordan.mitchell@gmail.com", "EMAIL", firstEmail.end);
  const spans = [
    spanOf("Jordan Mitchell", "FULLNAME"),
    firstEmail,
    spanOf("4539 1488 0343 6467", "CREDITCARDNUMBER"),
    spanOf("078-05-1120", "SSN"),
    spanOf("Tr0ub4dor&3", "PASSWORD"),
    spanOf("192.168.1.24", "IP"),
    spanOf("1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa", "BITCOINADDRESS"),
    secondEmail,
    spanOf("2026-07-14", "DATE"),
  ];

  // 1) [CATEGORY] placeholder
  const ph = redactWithPlaceholders(text, spans);
  assert.ok(ph.includes("[EMAIL]"));
  assert.ok(ph.includes("[CREDITCARDNUMBER]"));
  assert.ok(ph.includes("[SSN]"));
  assert.ok(!ph.includes("jordan.mitchell@gmail.com"));
  assert.ok(!ph.includes("4539 1488 0343 6467"));

  // 2) Deterministic reversible pseudonym vault (same email twice -> SAME [EMAIL_1], reversible!)
  const vault = createPseudonymVault();
  const pseudo = applyRedaction(text, spans, { strategy: "pseudonym", vault });
  const emailTokens = pseudo.redactedText.match(/\[EMAIL_\d+\]/g) || [];
  assert.deepEqual(emailTokens, ["[EMAIL_1]", "[EMAIL_1]"], "repeated email maps to identical vault token");
  assert.ok(!pseudo.redactedText.includes("jordan.mitchell@gmail.com"));
  assert.equal(vault.lookup("[EMAIL_1]"), "jordan.mitchell@gmail.com");
  const emailEntry = pseudo.vaultEntries.find((e) => e.token === "[EMAIL_1]");
  assert.equal(emailEntry.count, 2);

  // Reversible round-trip restores EXACT original text
  const restored = restoreFromVault(pseudo.redactedText, pseudo.vaultEntries);
  assert.equal(restored, text);
  assert.equal(vault.restore(pseudo.redactedText), text);

  // 3) Partial masking (with strict password/PIN/CVV full masking!)
  assert.equal(partialMaskValue("jordan.mitchell@gmail.com", "EMAIL"), "j***@gmail.com");
  assert.equal(partialMaskValue("4539 1488 0343 6467", "CREDITCARDNUMBER"), "**** **** **** 6467");
  assert.equal(partialMaskValue("078-05-1120", "SSN"), "***-**-1120");
  assert.equal(partialMaskValue("192.168.1.24", "IP"), "192.168.*.*");
  assert.equal(partialMaskValue("1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa", "BITCOINADDRESS"), "1A1z…vfNa");
  assert.equal(partialMaskValue("Tr0ub4dor&3", "PASSWORD"), "••••••••");
  assert.equal(partialMaskValue("4921", "PIN"), "••••••••");
  assert.equal(partialMaskValue("842", "CREDITCARDCVV"), "••••••••");

  const partial = applyRedaction(text, spans, { strategy: "partial" });
  assert.ok(partial.redactedText.includes("j***@gmail.com"));
  assert.ok(partial.redactedText.includes("**** **** **** 6467"));
  assert.ok(partial.redactedText.includes("••••••••"));
  assert.ok(!partial.redactedText.includes("Tr0ub4dor&3"));

  // 4) Blackout
  assert.equal(blackoutValue("abc"), "████");
  assert.equal(blackoutValue("123456789012345678901234"), "████████████████");
  const blackout = applyRedaction(text, spans, { strategy: "blackout" });
  assert.ok(blackout.redactedText.includes("████"));
  assert.ok(!blackout.redactedText.includes("078-05-1120"));

  // 5) Per-group policy matrix (keep temporal date, blackout secrets, pseudonymize contact)
  const policies = defaultGroupPolicies();
  const mixed = applyRedaction(text, spans, { groupPolicies: policies });
  assert.ok(mixed.redactedText.includes("2026-07-14"), "temporal group set to keep stays unredacted");
  assert.ok(mixed.redactedText.includes("[EMAIL_1]"), "contact group pseudonymized");
  assert.ok(!mixed.redactedText.includes("078-05-1120"), "secret group blacked out");
  assert.equal(mixed.keptCount, 1);
  assert.equal(mixed.redactedCount, spans.length - 1);
});

test("computeExposureScore, chunkTextWithOffsets, mergeChunkSpans, parseBatchRecords, evaluateStressTargets, and compareSentimentPreservation", () => {
  // Exposure score monotonicity
  const cleanRisk = computeExposureScore("Just a friendly hello.", []);
  assert.equal(cleanRisk.score, 0);
  assert.equal(cleanRisk.level, "clean");

  const dateRisk = computeExposureScore("Born 1988-07-14.", [
    { type: "DATE", start: 5, end: 15, text: "1988-07-14", score: 0.95 },
  ]);
  const ssnRisk = computeExposureScore("SSN 078-05-1120.", [
    { type: "SSN", start: 4, end: 15, text: "078-05-1120", score: 0.98 },
  ]);
  assert.ok(ssnRisk.score > dateRisk.score, "secret SSN carries higher risk than a lone date");

  // Chunk splitting & overlap deduplication
  const words = Array.from({ length: 80 }, (_, i) => (i === 32 ? "sam.lee@acme.io" : `word${i}`));
  const fullText = words.join(" ");
  const chunks = chunkTextWithOffsets(fullText, { maxWords: 35, overlapWords: 8 });
  assert.ok(chunks.length >= 3);
  for (const ch of chunks) {
    assert.equal(fullText.slice(ch.charStart, ch.charEnd), ch.text);
  }
  const c0Idx = chunks[0].text.indexOf("sam.lee@acme.io");
  const c1Idx = chunks[1].text.indexOf("sam.lee@acme.io");
  assert.ok(c0Idx >= 0 && c1Idx >= 0, "email appears inside overlap window of chunk 0 and chunk 1");
  const merged = mergeChunkSpans(
    [
      { charStart: chunks[0].charStart, spans: [{ type: "EMAIL", start: c0Idx, end: c0Idx + 15, score: 0.81 }] },
      { charStart: chunks[1].charStart, spans: [{ type: "EMAIL", start: c1Idx, end: c1Idx + 15, score: 0.97 }] },
    ],
    { fullText },
  );
  assert.equal(merged.length, 1);
  assert.equal(merged[0].score, 0.97);
  assert.equal(fullText.slice(merged[0].start, merged[0].end), "sam.lee@acme.io");

  // Batch record parsers (TXT, CSV, JSON)
  const csvParsed = parseBatchRecords('id,message\nT-1,"Hello, sam@acme.io"\nT-2,"Clean note"', {
    filename: "tickets.csv",
  });
  assert.equal(csvParsed.format, "csv");
  assert.equal(csvParsed.records.length, 2);
  assert.equal(csvParsed.records[0].id, "T-1");
  assert.equal(csvParsed.records[0].text, "Hello, sam@acme.io");

  const jsonParsed = parseBatchRecords(JSON.stringify([{ id: "J-1", text: "Call 415-555-0182" }]), {
    filename: "events.json",
  });
  assert.equal(jsonParsed.format, "json");
  assert.equal(jsonParsed.records[0].text, "Call 415-555-0182");

  // Stress recall evaluator (never fakes catches)
  const stressText = "Email sam@acme.io or s a m [at] acme";
  const stressSpans = [{ type: "EMAIL", start: 6, end: 17, text: "sam@acme.io", score: 0.98 }];
  const stressEval = evaluateStressTargets(stressText, stressSpans, [
    { label: "Plain", value: "sam@acme.io", expectedGroup: "contact" },
    { label: "Obfuscated", value: "s a m [at] acme", expectedGroup: "contact" },
  ]);
  assert.equal(stressEval.caughtCount, 1);
  assert.equal(stressEval.missedCount, 1);
  assert.equal(stressEval.recall, 0.5);

  // Multi-model preservation comparison & leak verification
  const cmpPreserved = compareSentimentPreservation(
    { label: "NEGATIVE", pos: 0.01, neg: 0.99 },
    { label: "NEGATIVE", pos: 0.02, neg: 0.98 },
    [{ type: "EMAIL", start: 0, end: 15, text: "sam.lee@acme.io", score: 0.99 }],
    "Awful billing for [EMAIL]!",
  );
  assert.equal(cmpPreserved.labelPreserved, true);
  assert.equal(cmpPreserved.verdict, "preserved");
  assert.equal(cmpPreserved.rawLeakCount, 1);
  assert.equal(cmpPreserved.scrubbedLeakCount, 0);

  const cmpFlipped = compareSentimentPreservation(
    { label: "POSITIVE", pos: 0.72, neg: 0.28 },
    { label: "NEGATIVE", pos: 0.35, neg: 0.65 },
    [{ type: "EMAIL", start: 0, end: 15, text: "sam.lee@acme.io", score: 0.99 }],
    "Leaked sam.lee@acme.io",
  );
  assert.equal(cmpFlipped.labelPreserved, false);
  assert.equal(cmpFlipped.verdict, "flipped");
  assert.equal(cmpFlipped.scrubbedLeakCount, 1);
});

test("escapeCsvCell neutralizes formula injection and audit exporters format valid CSV/JSON", () => {
  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell("+1-415-555-0182"), "'+1-415-555-0182");
  assert.equal(escapeCsvCell("-100"), "'-100");
  assert.equal(escapeCsvCell("@admin"), "'@admin");
  assert.equal(escapeCsvCell("\t=CMD()"), "'\t=CMD()");
  assert.equal(escapeCsvCell("  =1+1,2"), "\"'  =1+1,2\"");
  assert.equal(escapeCsvCell("\r=1+1"), "\"'\r=1+1\"");
  assert.equal(escapeCsvCell('a,"b"\nc'), '"a,""b""\nc"');

  const csvDefault = formatAuditCsv([
    {
      recordId: "REC-1",
      type: "EMAIL",
      group: "contact",
      action: "pseudonym",
      replacement: "[EMAIL_1]",
      original: "=evil@corp.io",
      score: 0.99,
      start: 5,
      end: 18,
    },
  ]);
  assert.ok(!csvDefault.includes("evil@corp.io"), "default CSV audit omits raw original value");
  assert.match(csvDefault, /^recordId,type,group,action,replacement,score,start,end\n/);

  const csvWithOrig = formatAuditCsv(
    [
      {
        recordId: "REC-1",
        type: "EMAIL",
        group: "contact",
        action: "pseudonym",
        replacement: "[EMAIL_1]",
        original: "=evil@corp.io",
        score: 0.99,
        start: 5,
        end: 18,
      },
    ],
    { includeOriginal: true },
  );
  assert.ok(csvWithOrig.includes("'=evil@corp.io"), "original column is formula-neutralized when included");

  const mmCsv = formatMultiModelCsv([
    {
      preset: "@Ticket",
      piiSpans: 3,
      leakedAfterScrub: 0,
      rawLabel: "NEGATIVE",
      rawPosPct: "0.4",
      scrubbedLabel: "NEGATIVE",
      scrubbedPosPct: "0.6",
      deltaPosPp: "+0.20",
      labelPreserved: true,
      stage1Ms: 120,
      stage2Ms: 44,
    },
  ]);
  assert.ok(mmCsv.includes("'@Ticket,3,0,NEGATIVE,0.4,NEGATIVE,0.6,'+0.20,true,120,44"));
  assert.deepEqual(JSON.parse(formatAuditJson({ ok: true })).ok, true);
});

test("PIIEngine and SentimentStageClient enforce coalesced load, FIFO serialization, error/messageerror + load-error teardown, unmatched id isolation, and clean dispose", async () => {
  class MockWorker {
    constructor(url) {
      this.url = String(url);
      this.listeners = new Map();
      this.posted = [];
      this.terminated = 0;
    }
    addEventListener(type, fn) {
      this.listeners.set(type, fn);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {
      this.terminated++;
    }
    emit(type, evt) {
      this.listeners.get(type)?.(evt);
    }
  }

  // --- 1) PIIEngine lifecycle ---
  const piiWorkers = [];
  const pii = new PIIEngine({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      piiWorkers.push(w);
      return w;
    },
  });

  // Coalesced concurrent load()
  const l1 = pii.load();
  const l2 = pii.load();
  assert.equal(piiWorkers.length, 1);
  assert.equal(piiWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  // Fatal "error" terminates & nulls worker
  piiWorkers[0].emit("error", { message: "WASM instantiate OOM" });
  await assert.rejects(l1, /WASM instantiate OOM/);
  await assert.rejects(l2, /WASM instantiate OOM/);
  assert.equal(piiWorkers[0].terminated, 1);
  assert.equal(pii.worker, null);
  assert.equal(pii.ready, false);

  // Retry spawns fresh worker #2; load-phase { type: "error" } ALSO terminates & nulls worker!
  const l3 = pii.load();
  assert.equal(piiWorkers.length, 2);
  // Stale ready from terminated worker 0 ignored
  piiWorkers[0].emit("message", { data: { type: "ready", device: "stale" } });
  assert.equal(pii.ready, false);

  piiWorkers[1].emit("message", { data: { type: "error", message: "HTTP 503 fetching ONNX" } });
  await assert.rejects(l3, /HTTP 503/);
  assert.equal(piiWorkers[1].terminated, 1);
  assert.equal(pii.worker, null);

  // Retry spawns fresh worker #3 and succeeds
  const l4 = pii.load();
  assert.equal(piiWorkers.length, 3);
  piiWorkers[2].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal(await l4, "wasm");
  assert.equal(pii.ready, true);

  // Strictly FIFO detect queue + unmatched msg.id isolation
  const d1 = pii.detect("First");
  const d2 = pii.detect("Second");
  const d3 = pii.detect("Third");
  const posts1 = piiWorkers[2].posted.filter((m) => m.type === "detect");
  assert.equal(posts1.length, 1, "strictly one detect request posted in flight at a time");
  assert.equal(posts1[0].text, "First");

  // Unmatched detect/error id must NOT resolve d1 or advance queue
  piiWorkers[2].emit("message", { data: { type: "detect", id: 99999, spans: [], tokens: [], text: "x", ms: 1 } });
  piiWorkers[2].emit("message", { data: { type: "error", id: 88888, message: "stale error" } });
  assert.equal(piiWorkers[2].posted.filter((m) => m.type === "detect").length, 1);

  piiWorkers[2].emit("message", {
    data: { type: "detect", id: posts1[0].id, text: "First", spans: [], tokens: [], ms: 7, device: "wasm" },
  });
  assert.equal((await d1).text, "First");

  const posts2 = piiWorkers[2].posted.filter((m) => m.type === "detect");
  assert.equal(posts2.length, 2);
  assert.equal(posts2[1].text, "Second");

  // Fatal "messageerror" rejects both in-flight d2 and queued d3, terminates worker
  piiWorkers[2].emit("messageerror", {});
  await assert.rejects(d2, /deserialization/i);
  await assert.rejects(d3, /deserialization/i);
  assert.equal(piiWorkers[2].terminated, 1);
  assert.equal(pii.worker, null);

  // Reload + dispose mid-flight rejects queued & in-flight cleanly
  const l5 = pii.load();
  assert.equal(piiWorkers.length, 4);
  piiWorkers[3].emit("message", { data: { type: "ready", device: "wasm" } });
  await l5;
  const d4 = pii.detect("In flight");
  const d5 = pii.detect("Queued");
  pii.dispose("Released mid-batch");
  await assert.rejects(d4, /Released mid-batch/);
  await assert.rejects(d5, /Released mid-batch/);
  assert.equal(piiWorkers[3].terminated, 1);
  assert.equal(pii.worker, null);
  assert.ok(piiWorkers[3].posted.some((m) => m.type === "dispose"));

  // --- 2) SentimentStageClient lifecycle (outbound FIFO over unqueued sentiment-classifier/worker.js) ---
  const sWorkers = [];
  const sent = new SentimentStageClient({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      sWorkers.push(w);
      return w;
    },
  });

  const s1 = sent.load();
  const s2 = sent.load();
  assert.equal(sWorkers.length, 1);
  assert.match(sWorkers[0].url, /sentiment-classifier\/worker\.js$/);
  assert.equal(sWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  sWorkers[0].emit("message", { data: { type: "error", message: "DistilBERT fetch failed" } });
  await assert.rejects(s1, /DistilBERT fetch failed/);
  await assert.rejects(s2, /DistilBERT fetch failed/);
  assert.equal(sWorkers[0].terminated, 1);
  assert.equal(sent.worker, null);

  const s3 = sent.load();
  assert.equal(sWorkers.length, 2);
  sWorkers[1].emit("message", { data: { type: "ready", device: "wasm" } });
  await s3;

  const c1 = sent.classify("Raw text");
  const c2 = sent.classify("Scrubbed text");
  const runPosts1 = sWorkers[1].posted.filter((m) => m.type === "run");
  assert.equal(runPosts1.length, 1, "SentimentStageClient must post strictly 1 run at a time FIFO");
  assert.equal(runPosts1[0].text, "Raw text");

  sWorkers[1].emit("message", {
    data: { type: "result", id: runPosts1[0].id, pos: 0.02, neg: 0.98, label: "NEGATIVE", ms: 12, device: "wasm" },
  });
  assert.equal((await c1).label, "NEGATIVE");

  const runPosts2 = sWorkers[1].posted.filter((m) => m.type === "run");
  assert.equal(runPosts2.length, 2);
  assert.equal(runPosts2[1].text, "Scrubbed text");

  sent.dispose("Stage 2 released mid-run");
  await assert.rejects(c2, /Stage 2 released mid-run/);
  assert.equal(sWorkers[1].terminated, 1);
  assert.equal(sent.worker, null);
});

test("all 5 PII routes satisfy design tokens, zero hex, zero innerHTML, Show-the-code line ranges, ladder-nav, and worker invariants", () => {
  const routes = [
    { rel: "models/pii-detection-redaction/index.html", rung: null },
    { rel: "models/pii-detection-redaction/basics/index.html", rung: "basics" },
    { rel: "models/pii-detection-redaction/practical/index.html", rung: "practical" },
    { rel: "models/pii-detection-redaction/wild/index.html", rung: "wild" },
    { rel: "models/pii-detection-redaction/multi-model/index.html", rung: "multi-model" },
  ];

  // Zero raw hex in PII_CSS, groupStyleCSS(), pii.js, and pii-core.mjs
  assert.doesNotMatch(PII_CSS, /#[0-9a-fA-F]{3,8}\b/, "PII_CSS must contain zero raw hex");
  assert.doesNotMatch(groupStyleCSS(), /#[0-9a-fA-F]{3,8}\b/, "groupStyleCSS() must contain zero raw hex");

  const piiJs = fs.readFileSync(path.join(ROOT, "models/pii-detection-redaction/pii.js"), "utf8");
  assert.doesNotMatch(piiJs, /\.innerHTML\s*=/, "pii.js must never assign innerHTML");
  assert.doesNotMatch(piiJs, /#[0-9a-fA-F]{3,8}\b/, "pii.js must contain zero raw hex");

  const piiCore = fs.readFileSync(path.join(ROOT, "models/pii-detection-redaction/pii-core.mjs"), "utf8");
  assert.doesNotMatch(piiCore, /#[0-9a-fA-F]{3,8}\b/, "pii-core.mjs must contain zero raw hex");

  // Worker preserves literal repo ID, shared lib/webai.js, FIFO opQueue, separated loadEpoch + disposeEpoch, dispose, cancel suppression
  const workerJs = fs.readFileSync(path.join(ROOT, "models/pii-detection-redaction/worker.js"), "utf8");
  assert.ok(workerJs.includes('"phatvo/deberta_finetuned_pii-ONNX"'), "worker preserves literal repo ID");
  assert.match(workerJs, /\/web-ai-showcase\/lib\/webai\.js/, "worker uses shared lib/webai.js");
  assert.match(workerJs, /let opQueue = Promise\.resolve\(\);/);
  assert.match(workerJs, /enqueueOp\(/);
  assert.match(workerJs, /let loadEpoch = 0;/);
  assert.match(workerJs, /let disposeEpoch = 0;/);
  assert.match(workerJs, /reqDisposeEpoch !== disposeEpoch/);
  assert.match(workerJs, /dispose\?\.\(\)/);
  assert.match(workerJs, /cancelledByEpoch/);

  for (const { rel, rung } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /\/web-ai-showcase\/public\/styles\.css/, `${rel} links styles.css`);
    assert.match(html, /createModelLoader/, `${rel} uses createModelLoader`);
    assert.match(html, /<main[\s>][\s\S]*<\/main>/, `${rel} includes <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} includes 5-route .ladder-nav`);
    assert.match(html, /role="status"/, `${rel} exposes polite status live region`);
    assert.match(html, /pagehide/, `${rel} disposes worker on pagehide`);
    assert.match(html, /onDispose:/, `${rel} hooks createModelLoader onDispose`);
    assert.doesNotMatch(html, /\.innerHTML\s*=/, `${rel} must never assign innerHTML`);

    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens only (zero raw hex)`,
      );
    }

    if (rung) {
      assert.match(
        html,
        new RegExp(`<link rel="canonical" href="https://webai\\.show/models/pii-detection-redaction/${rung}/" />`),
        `${rel} declares canonical URL`,
      );
      assert.match(html, /class="status err"/, `${rel} exposes visible .status.err`);
      assert.match(html, /min-block-size:\s*44px/, `${rel} enforces >=44px interactive targets`);
      assert.ok(html.includes('href="../"'), `${rel} .ladder-nav links overview`);
    } else {
      // Overview preserves durable IDs & links all 4 rungs
      for (const id of [
        "glance-h",
        "run-h",
        "model-loader",
        "runStatus",
        "text",
        "chips",
        "redactToggle",
        "copyBtn",
        "out",
        "legend",
        "readout",
        "tokens",
      ]) {
        assert.match(html, new RegExp(`id="${id}"`), `overview preserves id="${id}"`);
      }
      for (const href of ["./basics/", "./practical/", "./wild/", "./multi-model/"]) {
        assert.ok(html.includes(`href="${href}"`), `overview links ${href}`);
      }
    }
  }

  // Exact complete-function data-lines verification in basics/index.html
  const basicsHtml = fs.readFileSync(path.join(ROOT, "models/pii-detection-redaction/basics/index.html"), "utf8");
  assert.match(basicsHtml, /lib\/show-code\.js/);
  const showCodeMatches = [
    ...basicsHtml.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g),
  ];
  assert.ok(showCodeMatches.length >= 2, "basics/ includes >= 2 Show the code panels");
  for (const [, src, sStr, eStr] of showCodeMatches) {
    const start = Number(sStr);
    const end = Number(eStr);
    const resolved = path.resolve(ROOT, "models/pii-detection-redaction/basics", src);
    const lines = fs.readFileSync(resolved, "utf8").split("\n");
    assert.ok(start >= 1 && end >= start && end <= lines.length, `${src} ${start}-${end} within bounds`);
    const firstLine = lines[start - 1];
    const lastLine = lines[end - 1];
    assert.match(
      firstLine,
      /^(export\s+)?(async\s+)?function\s+\w+/,
      `${src}:${start} starts at function header: ${firstLine}`,
    );
    assert.equal(lastLine, "}", `${src}:${end} ends at exact closing brace: ${lastLine}`);
  }

  // Multi-model decoupled seqs, Promise.allSettled, winning-class table probs, snapshot-aligned JSON, denominator scoping, Stage 2 worker reuse
  const multiHtml = fs.readFileSync(
    path.join(ROOT, "models/pii-detection-redaction/multi-model/index.html"),
    "utf8",
  );
  assert.match(multiHtml, /let piiSeq = 0;/);
  assert.match(multiHtml, /let sentSeq = 0;/);
  assert.match(multiHtml, /let piiBusy = false;/);
  assert.match(multiHtml, /let sentBusy = false;/);
  assert.match(multiHtml, /Promise\.allSettled\(/);
  assert.match(multiHtml, /function formatWinConfidencePct\(/);
  assert.match(multiHtml, /\$\{row\.rawLabel\} \(\$\{row\.rawWinPct\}%\)/);
  assert.match(multiHtml, /\$\{row\.scrubbedLabel\} \(\$\{row\.scrubbedWinPct\}%\)/);
  assert.doesNotMatch(multiHtml, /\$\{row\.rawLabel\} \(\$\{row\.rawPosPct\}%\)/);
  assert.match(multiHtml, /strategy:\s*stage1Snap\.strategy/);
  assert.match(multiHtml, /threshold:\s*stage1Snap\.threshold/);
  assert.doesNotMatch(multiHtml, /strategy:\s*currentStrategy\(\)/);
  assert.match(multiHtml, /Benchmark stopped after \$\{completedInBench\}\/\$\{PRIVACY_SENTIMENT_PRESETS\.length\}/);
  assert.match(multiHtml, /\$\{preservedInBench\}\/\$\{PRIVACY_SENTIMENT_PRESETS\.length\} preserved exact/);
  assert.match(multiHtml, /Xenova\/distilbert-base-uncased-finetuned-sst-2-english/);
  assert.match(multiHtml, /sentiment-classifier\/worker\.js/);
  assert.match(multiHtml, /revokePendingDownloads\(\)/);

  // Wild rung regression guard: clearing scratchpad mid-scan must reset busy = false before returning
  const wildHtml = fs.readFileSync(
    path.join(ROOT, "models/pii-detection-redaction/wild/index.html"),
    "utf8",
  );
  assert.match(
    wildHtml,
    /if \(!snapText\.trim\(\)\) \{\s*busy = false;/,
    "wild/ must reset busy = false when clearing scratchpad mid-scan",
  );

  // Basics rung regression guard: passes isCancelled to detectChunked and clears lastResult when switching presets pre-ready
  assert.match(basicsHtml, /engine\.detectChunked\(snapText,\s*\{\s*isCancelled:\s*\(\)\s*=>\s*mySeq !== runSeq \|\| !ready/);
  assert.match(basicsHtml, /else\s*\{\s*lastResult = null;\s*renderFromSnapshot\(\);/);

  // Practical rung regression guard: queuedScrub handling + no unused renderRedacted import
  const practicalHtml = fs.readFileSync(
    path.join(ROOT, "models/pii-detection-redaction/practical/index.html"),
    "utf8",
  );
  assert.match(practicalHtml, /let queuedScrub = false;/);
  assert.match(practicalHtml, /if \(queuedScrub && ready\)/);
  assert.doesNotMatch(practicalHtml, /\brenderRedacted\b/);
  assert.match(practicalHtml, /revokePendingDownloads\(\)/);

  // Critique regression guard: honest 50.5% NEG (49.5% POS) probability and accurate crumbs description
  const critiqueJson = fs.readFileSync(
    path.join(ROOT, "models/pii-detection-redaction/_questions.json"),
    "utf8",
  );
  assert.doesNotMatch(critiqueJson, /49\.5% NEG/);
  assert.match(critiqueJson, /50\.5% NEG \(49\.5% POS\)/);
  assert.match(critiqueJson, /<p class='crumbs'> preserved on Overview/);

  // Zero bundled audio or raster files anywhere under models/pii-detection-redaction/
  const walk = (dir) => {
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) walk(full);
      else {
        assert.doesNotMatch(
          ent.name,
          /\.(wav|mp3|ogg|webm|flac|m4a|aac|opus|mp4|mkv|mov|png|jpe?g|webp|avif|gif)$/i,
          `no bundled media allowed under models/pii-detection-redaction: ${full}`,
        );
      }
    }
  };
  walk(path.join(ROOT, "models/pii-detection-redaction"));
});
