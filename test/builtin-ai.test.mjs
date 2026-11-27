import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

import {
  AVAILABILITY_STATES,
  BUILTIN_AI_APIS,
  collectAllFallbackSlugs,
  COMPARISON_ROWS,
  createManagedSession,
  destroySession,
  detectApiGlobal,
  getApiSpec,
  isAbortError,
  normalizeAvailability,
  probeAllApis,
  probeApi,
  readSessionDiagnostics,
  resolveLanguageModelSampling,
  runApiSession,
} from "../builtin-ai/apis.mjs";

const ROOT = new URL("..", import.meta.url).pathname;

function makeClock(stepMs = 10) {
  let t = 0;
  return () => {
    t += stepMs;
    return t;
  };
}

function makeFakeMonitorTarget() {
  const listeners = new Map();
  return {
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    emit(type, event) {
      for (const fn of listeners.get(type) || []) fn(event);
    },
  };
}

test("BUILTIN_AI_APIS defines all 6 standard Chrome Built-in AI global constructors", () => {
  assert.equal(BUILTIN_AI_APIS.length, 6);
  const globals = BUILTIN_AI_APIS.map((a) => a.globalName);
  assert.deepEqual(globals, [
    "LanguageModel",
    "Summarizer",
    "Translator",
    "LanguageDetector",
    "Writer",
    "Rewriter",
  ]);
  for (const api of BUILTIN_AI_APIS) {
    assert.ok(api.chromeFlag.startsWith("chrome://flags/#"), `${api.id} missing chrome://flags`);
    assert.ok(api.docsUrl.startsWith("https://developer.chrome.com/"), `${api.id} missing docsUrl`);
    assert.ok(
      api.snippet.includes(api.globalName),
      `${api.id} snippet should use ${api.globalName}`,
    );
    assert.ok(
      !api.snippet.includes("window.ai."),
      `${api.id} snippet must not rely on obsolete window.ai.*`,
    );
    assert.ok(api.fallbacks.length >= 2, `${api.id} should provide >=2 cross-browser fallbacks`);
    assert.ok(api.sampleInputs.length >= 2, `${api.id} should provide >=2 sample inputs`);
  }
});

test("COMPARISON_ROWS covers key architectural dimensions", () => {
  assert.ok(COMPARISON_ROWS.length >= 5);
  const dims = COMPARISON_ROWS.map((r) => r.dimension.toLowerCase()).join(" | ");
  for (const keyword of ["download", "cold start", "cross-browser", "control", "privacy"]) {
    assert.ok(dims.includes(keyword), `comparison table missing dimension keyword: ${keyword}`);
  }
});

test("normalizeAvailability handles current spec states and legacy aliases honestly", () => {
  for (const s of AVAILABILITY_STATES) {
    assert.equal(normalizeAvailability(s), s);
  }
  assert.equal(normalizeAvailability("readily"), "available");
  assert.equal(normalizeAvailability("after-download"), "downloadable");
  assert.equal(normalizeAvailability("no"), "unavailable");
  assert.equal(normalizeAvailability(null), "unavailable");
  assert.equal(normalizeAvailability("unexpected-token"), "unavailable");
});

test("detectApiGlobal detects missing globals, legacy window.ai, and modern globals across all 6 APIs", () => {
  for (const api of BUILTIN_AI_APIS) {
    const empty = detectApiGlobal(api.id, {});
    assert.equal(empty.present, false);
    assert.equal(empty.legacyPresent, false);
    assert.equal(empty.hasAvailability, false);
    assert.equal(empty.hasCreate, false);

    const legacyOnly = detectApiGlobal(api.id, { ai: { [api.legacyKey]: {} } });
    assert.equal(
      legacyOnly.present,
      false,
      "legacy window.ai must not pretend modern global exists",
    );
    assert.equal(legacyOnly.legacyPresent, true);

    const modern = detectApiGlobal(api.id, {
      [api.globalName]: {
        availability: async () => "available",
        create: async () => ({}),
        params: api.id === "prompt" ? async () => ({}) : undefined,
      },
    });
    assert.equal(modern.present, true);
    assert.equal(modern.hasAvailability, true);
    assert.equal(modern.hasCreate, true);
    assert.equal(modern.hasParams, api.id === "prompt");
  }
});

test("probeApi and probeAllApis cover available, downloadable, downloading, unavailable, missing, and error states", async () => {
  let translatorProbeArgs = null;
  const fakeEnv = {
    LanguageModel: {
      availability: async () => "available",
      create: async () => ({}),
      params: async () => ({
        defaultTopK: 3,
        maxTopK: 128,
        defaultTemperature: 1,
        maxTemperature: 2,
      }),
    },
    Summarizer: {
      availability: async () => "downloadable",
      create: async () => ({}),
    },
    Translator: {
      availability: async (opts) => {
        translatorProbeArgs = opts;
        return "downloading";
      },
      create: async () => ({}),
    },
    LanguageDetector: {
      availability: async () => "unavailable",
      create: async () => ({}),
    },
    // Writer intentionally missing from fakeEnv
    Rewriter: {
      availability: async () => {
        throw new Error("Hardware check failed");
      },
      create: async () => ({}),
    },
  };

  const { results, summary } = await probeAllApis({
    env: fakeEnv,
    translatorPair: { sourceLanguage: "en", targetLanguage: "ja" },
    now: makeClock(5),
  });

  assert.equal(results.length, 6);
  assert.deepEqual(translatorProbeArgs, { sourceLanguage: "en", targetLanguage: "ja" });
  assert.deepEqual(summary, {
    total: 6,
    available: 1,
    downloadable: 1,
    downloading: 1,
    unavailable: 1,
    missing: 1,
    error: 1,
  });

  const byId = new Map(results.map((r) => [r.id, r]));
  assert.equal(byId.get("prompt").canCreate, true);
  assert.equal(byId.get("prompt").needsUserActivation, false);
  assert.deepEqual(byId.get("prompt").params, {
    defaultTopK: 3,
    maxTopK: 128,
    defaultTemperature: 1,
    maxTemperature: 2,
  });

  assert.equal(byId.get("summarizer").canCreate, true);
  assert.equal(byId.get("summarizer").needsUserActivation, true);

  assert.equal(byId.get("translator").canCreate, true);
  assert.equal(byId.get("language-detector").canCreate, false);
  assert.equal(byId.get("writer").availability, "missing");
  assert.equal(byId.get("writer").canCreate, false);
  assert.equal(byId.get("rewriter").availability, "error");
  assert.match(byId.get("rewriter").error, /Hardware check failed/);
});

test("probeApi preserves availability when optional LanguageModel.params() rejects", async () => {
  const fakeEnv = {
    LanguageModel: {
      availability: async () => "available",
      create: async () => ({}),
      params: async () => {
        throw new Error("params blocked");
      },
    },
  };
  const res = await probeApi("prompt", { env: fakeEnv, now: makeClock(2) });
  assert.equal(res.availability, "available");
  assert.equal(res.canCreate, true);
  assert.equal(res.params, null);
});

test("createManagedSession tracks monitor downloadprogress events and extracts session diagnostics", async () => {
  const monitorTarget = makeFakeMonitorTarget();
  const seen = [];
  let receivedSignal = null;

  const fakeSession = {
    inputUsage: 120,
    inputQuota: 4096,
    topK: 3,
    temperature: 0.8,
    destroy() {},
  };

  const fakeEnv = {
    LanguageModel: {
      availability: async () => "downloadable",
      create: async (opts) => {
        receivedSignal = opts.signal;
        opts.monitor(monitorTarget);
        monitorTarget.emit("downloadprogress", { loaded: 0.25, total: 1 });
        monitorTarget.emit("downloadprogress", { loaded: 1, total: 1 });
        return fakeSession;
      },
    },
  };

  const ac = new AbortController();
  const managed = await createManagedSession("prompt", {
    env: fakeEnv,
    createOptions: { temperature: 0.8, topK: 3 },
    signal: ac.signal,
    onDownloadProgress: (rec) => seen.push(rec),
    now: makeClock(10),
  });

  assert.equal(receivedSignal, ac.signal);
  assert.equal(managed.session, fakeSession);
  assert.equal(managed.downloadEvents.length, 2);
  assert.equal(seen.length, 2);
  assert.equal(seen[0].percent, 25);
  assert.equal(seen[1].percent, 100);
  assert.equal(managed.diagnostics.inputUsage, 120);
  assert.equal(managed.diagnostics.inputQuota, 4096);
  assert.ok(Math.abs(managed.diagnostics.usageRatio - 120 / 4096) < 1e-6);
});

test("readSessionDiagnostics supports newer contextUsage/contextWindow property names", () => {
  const diag = readSessionDiagnostics({
    contextUsage: 512,
    contextWindow: 2048,
    sourceLanguage: "en",
    targetLanguage: "es",
    destroy() {},
  });
  assert.equal(diag.inputUsage, 512);
  assert.equal(diag.inputQuota, 2048);
  assert.equal(diag.usageRatio, 0.25);
  assert.equal(diag.sourceLanguage, "en");
  assert.equal(diag.targetLanguage, "es");
  assert.equal(diag.hasDestroy, true);
});

test("runApiSession streams incremental delta chunks, records chunk timing, and computes rates", async () => {
  const chunksSeen = [];
  const fakeSession = {
    inputUsage: 42,
    inputQuota: 1024,
    async *promptStreaming(input) {
      assert.equal(input, "Hello");
      yield "On-device ";
      yield "AI ";
      yield "works!";
    },
  };

  const result = await runApiSession("prompt", fakeSession, {
    input: "Hello",
    onChunk: (ev) => chunksSeen.push(ev),
    now: makeClock(25),
    yieldFrame: async () => {},
  });

  assert.equal(result.kind, "text");
  assert.equal(result.streamed, true);
  assert.equal(result.text, "On-device AI works!");
  assert.equal(result.chunkCount, 3);
  assert.equal(chunksSeen.length, 3);
  assert.equal(chunksSeen[0].text, "On-device ");
  assert.equal(chunksSeen[2].text, "On-device AI works!");
  assert.equal(result.chunkTimings.length, 3);
  assert.ok(result.firstChunkMs > 0);
  assert.ok(result.elapsedMs >= result.firstChunkMs);
  assert.ok(result.charsPerSec > 0);
  assert.ok(result.estTokensPerSec > 0);
  assert.equal(result.diagnostics.inputUsage, 42);
});

test("runApiSession falls back to single-shot method when streaming method is absent", async () => {
  const fakeSession = {
    async translate(text) {
      return `Hola: ${text}`;
    },
  };
  const result = await runApiSession("translator", fakeSession, {
    input: "world",
    now: makeClock(15),
  });
  assert.equal(result.kind, "text");
  assert.equal(result.streamed, false);
  assert.equal(result.text, "Hola: world");
  assert.equal(result.chunkCount, 1);
});

test("runApiSession handles LanguageDetector detect() results cleanly", async () => {
  const fakeSession = {
    async detect(text) {
      assert.equal(text, "Bonjour");
      return [
        { detectedLanguage: "fr", confidence: 0.985 },
        { detectedLanguage: "en", confidence: 0.01 },
      ];
    },
  };
  const result = await runApiSession("language-detector", fakeSession, {
    input: "Bonjour",
    now: makeClock(10),
  });
  assert.equal(result.kind, "detections");
  assert.equal(result.detections.length, 2);
  assert.equal(result.detections[0].detectedLanguage, "fr");
  assert.equal(result.detections[0].confidence, 0.985);
});

test("runApiSession aborts cleanly mid-stream when AbortSignal fires", async () => {
  const ac = new AbortController();
  const fakeSession = {
    async *summarizeStreaming() {
      yield "Point 1\n";
      ac.abort();
      yield "Point 2\n";
    },
  };
  await assert.rejects(
    () =>
      runApiSession("summarizer", fakeSession, {
        input: "Long text",
        signal: ac.signal,
        now: makeClock(10),
      }),
    (err) => isAbortError(err),
  );
});

test("destroySession calls session.destroy() and handles missing or throwing destroy safely", () => {
  let called = 0;
  assert.deepEqual(
    destroySession({
      destroy() {
        called += 1;
      },
    }),
    { destroyed: true, error: null },
  );
  assert.equal(called, 1);

  assert.deepEqual(destroySession(null), { destroyed: false, error: null });

  const fail = destroySession({
    destroy() {
      throw new Error("already closed");
    },
  });
  assert.equal(fail.destroyed, false);
  assert.match(fail.error, /already closed/);
});

test("every fallback slug in builtin-ai/apis.mjs exists as a built model in models.json and on disk", () => {
  const raw = JSON.parse(readFileSync(join(ROOT, "models.json"), "utf8"));
  const models = Array.isArray(raw) ? raw : raw.models || [];
  const bySlug = new Map(models.map((m) => [m.slug, m]));

  const slugs = collectAllFallbackSlugs();
  assert.ok(slugs.length >= 10, "expected a diverse set of verified cross-browser fallback slugs");

  for (const api of BUILTIN_AI_APIS) {
    for (const fb of api.fallbacks) {
      const entry = bySlug.get(fb.slug);
      assert.ok(entry, `Fallback slug "${fb.slug}" (${api.id}) does not exist in models.json`);
      assert.equal(
        entry.status,
        "built",
        `Fallback slug "${fb.slug}" (${api.id}) is not status="built" (got ${entry.status})`,
      );
      assert.equal(
        entry.backend,
        fb.backend,
        `Fallback "${fb.slug}" backend mismatch: apis.mjs=${fb.backend}, models.json=${entry.backend}`,
      );
      assert.equal(
        entry.sizeMB,
        fb.sizeMB,
        `Fallback "${fb.slug}" sizeMB mismatch: apis.mjs=${fb.sizeMB}, models.json=${entry.sizeMB}`,
      );
      assert.ok(
        existsSync(join(ROOT, "models", fb.slug, "index.html")),
        `Fallback route models/${fb.slug}/index.html is missing on disk`,
      );
    }
  }
});

test("createManagedSession destroys session and throws AbortError if signal aborts during create()", async () => {
  let destroyed = 0;
  const ac = new AbortController();
  const fakeEnv = {
    LanguageModel: {
      availability: async () => "available",
      create: async () => {
        ac.abort();
        return {
          destroy() {
            destroyed += 1;
          },
        };
      },
    },
  };

  await assert.rejects(
    () =>
      createManagedSession("prompt", {
        env: fakeEnv,
        signal: ac.signal,
        now: makeClock(10),
      }),
    (err) => isAbortError(err),
  );
  assert.equal(destroyed, 1, "created session must be destroyed if signal aborted mid-create");
});

test("resolveLanguageModelSampling pairs temperature and topK when only one is supplied", () => {
  const params = { defaultTemperature: 0.9, maxTemperature: 2, defaultTopK: 8, maxTopK: 128 };

  assert.deepEqual(resolveLanguageModelSampling({ temperature: "", topK: "", params }), {});
  assert.deepEqual(
    resolveLanguageModelSampling({ temperature: "0.4", topK: "", params }),
    { temperature: 0.4, topK: 8 },
  );
  assert.deepEqual(
    resolveLanguageModelSampling({ temperature: "", topK: "12", params }),
    { temperature: 0.9, topK: 12 },
  );
  assert.deepEqual(
    resolveLanguageModelSampling({ temperature: "0.7", topK: "5", params }),
    { temperature: 0.7, topK: 5 },
  );
  assert.deepEqual(
    resolveLanguageModelSampling({ temperature: "0.5", topK: "", params: null }),
    { temperature: 0.5, topK: 3 },
  );
  assert.deepEqual(
    resolveLanguageModelSampling({ temperature: "", topK: "10", params: null }),
    { temperature: 1, topK: 10 },
  );
});

test("builtin-ai/index.html adheres to design-system, relative stylesheet, and accessibility landmarks", () => {
  const html = readFileSync(join(ROOT, "builtin-ai/index.html"), "utf8");
  assert.match(html, /href="\.\.\/public\/styles\.css"/, "must link ../public/styles.css");
  assert.match(html, /<header>/, "must include <header> landmark");
  assert.match(html, /<main id="content" tabindex="-1">/, "must include focusable <main> landmark");
  assert.match(html, /<footer class="byline">/, "must include byline <footer> landmark");
  assert.match(html, /role="tablist"/, "must include accessible tablist");
  assert.match(html, /role="tabpanel"/, "must include accessible tabpanel");

  const styleMatch = html.match(/<style>([\s\S]*?)<\/style>/);
  assert.ok(styleMatch, "expected page-local <style> block");
  const css = styleMatch[1];
  assert.equal(
    /#[0-9a-fA-F]{3,8}\b/.test(css),
    false,
    "page-local CSS must not hardcode raw hex colors — use public/styles.css variables",
  );
  assert.match(
    css,
    /\.summary-actions button\s*\{[^}]*min-block-size:\s*2\.75rem/,
    "#reprobe-btn must meet 44px touch target minimum",
  );
  assert.equal(
    /\.state-pill\[data-state="[^"]+"\][^{]*\{[^}]*(?<![a-z-])color:\s*var\(--(?:warn|good|bad)\)/
      .test(
        css,
      ),
    false,
    ".state-pill text must stay var(--color) for WCAG AA contrast",
  );
  assert.ok(getApiSpec("prompt"), "getApiSpec resolves canonical id");
  assert.equal(getApiSpec("nonexistent"), null);
});
