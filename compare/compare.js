// Live Side-by-Side Model Arena — pure comparison helpers + dual-worker browser controller.
// Pure helpers and matchup configs are exported so unit tests can verify them without a browser.

export const ARENA_MATCHUPS = [
  {
    id: "embeddings",
    name: "Sentence Embeddings & Cosine Similarity",
    shortName: "Embeddings",
    mode: "embeddings",
    tagline: "Mean-pooled all-MiniLM-L6-v2 (~25 MB) vs CLS-pooled bge-small-en-v1.5 (~34 MB)",
    description:
      "Both models map text into 384-dimensional unit vectors on CPU (WASM q8), but they pool tokens differently and calibrate cosine similarity differently. Enter a query and three passages to watch rankings, score spreads, and latency side by side.",
    models: [
      {
        side: "A",
        slug: "minilm-embeddings",
        name: "all-MiniLM-L6-v2",
        modelId: "Xenova/all-MiniLM-L6-v2",
        task: "feature-extraction",
        runtime: "transformers.js",
        backend: "wasm",
        dtype: "q8",
        sizeMB: 25,
        pooling: "mean",
        paramsLabel: "22.7M · 384-d · mean pooling",
        href: "../models/minilm-embeddings/",
      },
      {
        side: "B",
        slug: "bge-sentence-similarity",
        name: "bge-small-en-v1.5",
        modelId: "Xenova/bge-small-en-v1.5",
        task: "feature-extraction",
        runtime: "transformers.js",
        backend: "wasm",
        dtype: "q8",
        sizeMB: 34,
        pooling: "cls",
        paramsLabel: "33.4M · 384-d · [CLS] pooling",
        href: "../models/bge-sentence-similarity/",
      },
    ],
    presets: [
      {
        label: "Browser AI retrieval",
        query: "How can I run a neural network offline with no API key?",
        candidates: [
          "WebAssembly and WebGPU let browsers execute quantized ONNX models directly on the user's device.",
          "Configure an environment variable with your bearer token before calling the REST inference endpoint.",
          "Sourdough fermentation relies on wild yeast and lactic acid bacteria working over several hours.",
        ],
      },
      {
        label: "Paraphrase vs lexical overlap",
        query: "My laptop battery drains in under two hours",
        candidates: [
          "The notebook loses its charge very quickly whenever unplugged.",
          "Battery manufacturing plants expanded lithium capacity across two continents.",
          "Two laptops sat on the desk next to a power strip.",
        ],
      },
      {
        label: "Support routing",
        query: "I was billed twice for my monthly subscription",
        candidates: [
          "Duplicate invoice charges can be refunded from the billing portal within 48 hours.",
          "Reset your account password using the two-factor recovery link sent to your email.",
          "Export your monthly usage metrics as CSV or Parquet from the analytics tab.",
        ],
      },
    ],
  },
  {
    id: "sentiment",
    name: "Sentiment Analysis: General vs Financial",
    shortName: "Sentiment",
    mode: "sentiment",
    tagline: "DistilBERT SST-2 (~65 MB, 2-class) vs FinBERT (~111 MB, 3-class)",
    description:
      "Compare a general movie-review sentiment classifier against a financial-domain BERT fine-tune on the exact same sentence. Watch how domain jargon and neutral factual statements split their verdicts.",
    models: [
      {
        side: "A",
        slug: "sentiment-classifier",
        name: "DistilBERT SST-2",
        modelId: "Xenova/distilbert-base-uncased-finetuned-sst-2-english",
        task: "text-classification",
        runtime: "transformers.js",
        backend: "wasm",
        dtype: "q8",
        sizeMB: 65,
        paramsLabel: "66M · 2-class (POSITIVE / NEGATIVE)",
        href: "../models/sentiment-classifier/",
      },
      {
        side: "B",
        slug: "finbert-sentiment",
        name: "FinBERT",
        modelId: "Xenova/finbert",
        task: "text-classification",
        runtime: "transformers.js",
        backend: "wasm",
        dtype: "q8",
        sizeMB: 111,
        paramsLabel: "110M · 3-class (positive / neutral / negative)",
        href: "../models/finbert-sentiment/",
      },
    ],
    presets: [
      {
        label: "Guidance cut",
        text: "The company lowered its full-year revenue forecast by 12% due to softer enterprise demand.",
      },
      {
        label: "Neutral earnings",
        text: "Quarterly revenue matched consensus estimates and management maintained its annual guidance.",
      },
      {
        label: "Margin expansion",
        text: "Operating margins expanded 180 basis points as recurring cloud subscriptions accelerated.",
      },
      {
        label: "Mixed review",
        text: "The pacing dragged in the middle, yet the cinematography and score were genuinely unforgettable.",
      },
    ],
  },
  {
    id: "zero-shot",
    name: "Zero-Shot Topic Classification",
    shortName: "Zero-Shot",
    mode: "zero-shot",
    tagline: "MobileBERT MNLI (~25 MB) vs DeBERTa-v3-xsmall (~70 MB)",
    description:
      "Invent your own categories at runtime with no fine-tuning. Both models reframe classification as Natural Language Inference (NLI), testing whether your text entails each custom label.",
    models: [
      {
        side: "A",
        slug: "mobilebert-nli",
        name: "MobileBERT MNLI",
        modelId: "Xenova/mobilebert-uncased-mnli",
        task: "zero-shot-classification",
        runtime: "transformers.js",
        backend: "wasm",
        dtype: "int8",
        sizeMB: 25,
        paramsLabel: "25M · bottleneck BERT · MNLI",
        href: "../models/mobilebert-nli/",
      },
      {
        side: "B",
        slug: "zero-shot-text",
        name: "DeBERTa-v3-xsmall NLI",
        modelId: "Xenova/nli-deberta-v3-xsmall",
        task: "zero-shot-classification",
        runtime: "transformers.js",
        backend: "wasm",
        dtype: "q8",
        sizeMB: 70,
        paramsLabel: "70M · disentangled attention · MNLI+ANLI",
        href: "../models/zero-shot-text/",
      },
    ],
    presets: [
      {
        label: "Support triage",
        text: "The mobile app crashes every time I try to export a PDF invoice after updating to iOS 18.",
        labels: "bug report, billing issue, feature request, security incident",
        multiLabel: false,
      },
      {
        label: "News desk",
        text: "Central banks held interest rates steady while signaling caution over energy supply chains.",
        labels: "economics, technology, sports, climate policy",
        multiLabel: false,
      },
      {
        label: "Product feedback",
        text: "Love the new offline mode, though syncing large attachments still feels sluggish on cellular.",
        labels: "praise, performance issue, offline capability, pricing complaint",
        multiLabel: true,
      },
    ],
  },
];

export function cosineSimilarity(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length || a.length === 0) {
    return 0;
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom ? dot / denom : 0;
}

export function parseLabels(raw = "") {
  const seen = new Set();
  const labels = [];
  for (const part of String(raw).split(/[\n,]+/)) {
    const clean = part.trim();
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    labels.push(clean);
  }
  return labels;
}

export function normalizeSentimentVerdict(label = "") {
  const l = String(label).trim().toLowerCase();
  if (l.includes("pos")) return "positive";
  if (l.includes("neg")) return "negative";
  if (l.includes("neu")) return "neutral";
  return l;
}

export function formatSpeedSummary(nameA, msA, nameB, msB) {
  const a = Math.max(1, Math.round(Number(msA) || 0));
  const b = Math.max(1, Math.round(Number(msB) || 0));
  if (a === b) return `Tied latency (${a} ms each)`;
  if (a < b) {
    const ratio = (b / a).toFixed(1);
    return `${nameA} was ${ratio}× faster (${a} ms vs ${b} ms)`;
  }
  const ratio = (a / b).toFixed(1);
  return `${nameB} was ${ratio}× faster (${b} ms vs ${a} ms)`;
}

export function resolveCurrentDiffPair(resA, resB) {
  if (!resA || !resB) return null;
  return { resA, resB };
}

export function summarizeComparison(matchup, resultA, resultB) {
  const [modelA, modelB] = matchup.models;
  const speedSummary = formatSpeedSummary(modelA.name, resultA.ms, modelB.name, resultB.ms);

  if (matchup.mode === "embeddings") {
    const topA = resultA.scores?.[0];
    const topB = resultB.scores?.[0];
    const agreement = Boolean(topA && topB && topA.index === topB.index);
    const mapA = new Map((resultA.byIndex || resultA.scores || []).map((r) => [r.index, r]));
    const mapB = new Map((resultB.byIndex || resultB.scores || []).map((r) => [r.index, r]));
    const indices = [...new Set([...mapA.keys(), ...mapB.keys()])].sort((x, y) => x - y);
    const rows = indices.map((idx) => {
      const a = mapA.get(idx);
      const b = mapB.get(idx);
      const scoreA = a?.score ?? 0;
      const scoreB = b?.score ?? 0;
      const rankA = (resultA.scores || []).findIndex((r) => r.index === idx) + 1;
      const rankB = (resultB.scores || []).findIndex((r) => r.index === idx) + 1;
      return {
        label: a?.label || b?.label || `Passage ${idx + 1}`,
        scoreA,
        scoreB,
        delta: scoreB - scoreA,
        rankA,
        rankB,
        format: "cosine",
      };
    });
    const verdict = agreement
      ? `Both models agree: ${topA.label} is the closest match (#1).`
      : `Ranking divergence: ${modelA.name} picks ${topA?.label || "—"} while ${modelB.name} picks ${topB?.label || "—"}.`;
    return { agreement, verdict, speedSummary, rows };
  }

  if (matchup.mode === "sentiment") {
    const normA = normalizeSentimentVerdict(resultA.topLabel);
    const normB = normalizeSentimentVerdict(resultB.topLabel);
    const agreement = normA === normB;
    const labels = ["positive", "negative", "neutral"];
    const findScore = (res, target) => {
      const hit = (res.scores || []).find((s) => normalizeSentimentVerdict(s.label) === target);
      return hit ? hit.score : null;
    };
    const rows = labels.map((lbl) => {
      const scoreA = findScore(resultA, lbl);
      const scoreB = findScore(resultB, lbl);
      return {
        label: lbl,
        scoreA,
        scoreB,
        delta: scoreA != null && scoreB != null ? scoreB - scoreA : null,
        format: "percent",
      };
    });
    const verdict = agreement
      ? `Both models agree on "${normA}" sentiment.`
      : `Verdict split: ${modelA.name} calls "${normA}" (${(resultA.topScore * 100).toFixed(1)}%) while ${modelB.name} calls "${normB}" (${(resultB.topScore * 100).toFixed(1)}%).`;
    return { agreement, verdict, speedSummary, rows };
  }

  // zero-shot
  const topA = resultA.scores?.[0];
  const topB = resultB.scores?.[0];
  const agreement = Boolean(topA && topB && topA.label === topB.label);
  const mapA = new Map((resultA.scores || []).map((r) => [r.label, r.score]));
  const mapB = new Map((resultB.scores || []).map((r) => [r.label, r.score]));
  const allLabels = [...new Set([...mapA.keys(), ...mapB.keys()])];
  const rows = allLabels.map((label) => {
    const scoreA = mapA.get(label) ?? 0;
    const scoreB = mapB.get(label) ?? 0;
    return {
      label,
      scoreA,
      scoreB,
      delta: scoreB - scoreA,
      format: "percent",
    };
  });
  const verdict = agreement
    ? `Both models agree on "${topA.label}" as the top topic.`
    : `Topic split: ${modelA.name} picks "${topA?.label || "—"}" while ${modelB.name} picks "${topB?.label || "—"}".`;
  return { agreement, verdict, speedSummary, rows };
}

// ─── Browser controller ───────────────────────────────────────────────────────────────────────────

function createWorkerHandle() {
  const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  let nextId = 1;
  let progressCb = null;
  const pending = new Map();

  worker.addEventListener("message", (e) => {
    const msg = e.data || {};
    if (msg.type === "progress") {
      progressCb?.(msg.p);
      return;
    }
    const req = pending.get(msg.id);
    if (!req) return;
    pending.delete(msg.id);
    if (msg.type === "error") {
      req.reject(new Error(msg.message || "Worker error"));
    } else {
      req.resolve(msg);
    }
  });

  worker.addEventListener("error", (e) => {
    const err = new Error(e.message || "Web Worker crashed");
    for (const req of pending.values()) req.reject(err);
    pending.clear();
  });

  function call(type, body) {
    const id = nextId++;
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      worker.postMessage({ type, id, ...body });
    });
  }

  return {
    async load(config, onProgress) {
      progressCb = onProgress;
      try {
        return await call("load", { config });
      } finally {
        progressCb = null;
      }
    },
    run(mode, payload) {
      return call("run", { mode, payload });
    },
    async dispose() {
      try {
        await Promise.race([
          call("dispose", {}),
          new Promise((r) => setTimeout(r, 800)),
        ]);
      } catch { /* ignore */ }
      for (const req of pending.values()) req.reject(new Error("Worker terminated"));
      pending.clear();
      worker.terminate();
    },
    terminate() {
      for (const req of pending.values()) req.reject(new Error("Worker terminated"));
      pending.clear();
      worker.terminate();
    },
  };
}

function formatScoreValue(val, format) {
  if (val == null || !Number.isFinite(val)) return "—";
  if (format === "cosine") return val.toFixed(3);
  return `${(val * 100).toFixed(1)}%`;
}

function formatDeltaValue(delta, format) {
  if (delta == null || !Number.isFinite(delta)) return "—";
  const sign = delta > 0 ? "+" : "";
  if (format === "cosine") return `${sign}${delta.toFixed(3)}`;
  return `${sign}${(delta * 100).toFixed(1)} pp`;
}

function renderSideResult(container, model, result) {
  container.textContent = "";
  if (!result) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "Not run yet. Download this model above, then click Run comparison.";
    container.append(p);
    return;
  }

  const meta = document.createElement("div");
  meta.className = "arena-meta";
  const bits = [
    `Latency: ${result.ms} ms`,
    `Backend: ${result.device}`,
    `Quant: ${model.dtype}`,
  ];
  if (result.dim) bits.push(`${result.dim}-d (${result.pooling} pool)`);
  if (result.queryNorm != null) bits.push(`‖q‖=${result.queryNorm.toFixed(2)}`);
  for (const b of bits) {
    const span = document.createElement("span");
    span.className = "tag";
    span.textContent = b;
    meta.append(span);
  }
  container.append(meta);

  const list = document.createElement("div");
  list.className = "score-bars";
  const isCosine = result.mode === "embeddings";

  for (let i = 0; i < (result.scores || []).length; i++) {
    const row = result.scores[i];
    const item = document.createElement("div");
    item.className = i === 0 ? "score-row score-row-top" : "score-row";

    const head = document.createElement("div");
    head.className = "score-row-head";

    const name = document.createElement("span");
    name.className = "score-label";
    name.textContent = isCosine ? `#${i + 1} · ${row.label}` : row.label;

    const num = document.createElement("strong");
    num.className = "score-value";
    num.textContent = formatScoreValue(row.score, isCosine ? "cosine" : "percent");

    head.append(name, num);
    item.append(head);

    if (row.text) {
      const snippet = document.createElement("p");
      snippet.className = "score-snippet muted";
      snippet.textContent = row.text;
      item.append(snippet);
    }

    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = i === 0 ? "bar-fill bar-fill-top" : "bar-fill";
    const pct = Math.max(0, Math.min(100, row.score * 100));
    fill.style.width = `${pct.toFixed(1)}%`;
    track.append(fill);
    item.append(track);

    list.append(item);
  }
  container.append(list);
}

function renderDiffPanel(diffSection, matchup, resultA, resultB) {
  diffSection.textContent = "";
  if (!resultA || !resultB) {
    diffSection.hidden = true;
    return;
  }
  diffSection.hidden = false;

  const summary = summarizeComparison(matchup, resultA, resultB);
  const [modelA, modelB] = matchup.models;

  const h2 = document.createElement("h2");
  h2.textContent = "Side-by-side diff";

  const banner = document.createElement("p");
  banner.className = summary.agreement ? "diff-banner diff-agree" : "diff-banner diff-split";
  banner.textContent = summary.verdict;

  const speed = document.createElement("p");
  speed.className = "status";
  speed.textContent = `Speed: ${summary.speedSummary}`;

  const tableWrap = document.createElement("div");
  tableWrap.className = "table-wrap";
  const table = document.createElement("table");
  table.className = "diff-table";

  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const heading of ["Item", modelA.name, modelB.name, "Delta (B − A)"]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = heading;
    headRow.append(th);
  }
  thead.append(headRow);

  const tbody = document.createElement("tbody");
  for (const row of summary.rows) {
    const tr = document.createElement("tr");
    const tdLabel = document.createElement("th");
    tdLabel.scope = "row";
    tdLabel.textContent =
      row.rankA && row.rankB ? `${row.label} (A:#${row.rankA} / B:#${row.rankB})` : row.label;

    const tdA = document.createElement("td");
    tdA.textContent = formatScoreValue(row.scoreA, row.format);

    const tdB = document.createElement("td");
    tdB.textContent = formatScoreValue(row.scoreB, row.format);

    const tdDelta = document.createElement("td");
    tdDelta.textContent = formatDeltaValue(row.delta, row.format);

    tr.append(tdLabel, tdA, tdB, tdDelta);
    tbody.append(tr);
  }
  table.append(thead, tbody);
  tableWrap.append(table);

  diffSection.append(h2, banner, speed, tableWrap);
}

async function initArena() {
  const { createModelLoader } = await import("../lib/model-loader.js");

  const matchupBar = document.getElementById("matchup-tabs");
  const matchupTitle = document.getElementById("matchup-title");
  const matchupDesc = document.getElementById("matchup-desc");
  const presetRow = document.getElementById("preset-row");
  const inputsContainer = document.getElementById("arena-inputs");
  const runBtn = document.getElementById("run-arena");
  const runStatus = document.getElementById("run-status");
  const runError = document.getElementById("run-error");
  const diffSection = document.getElementById("arena-diff");

  const sideEls = {
    A: {
      title: document.getElementById("side-a-title"),
      meta: document.getElementById("side-a-meta"),
      link: document.getElementById("side-a-link"),
      loader: document.getElementById("loader-a"),
      result: document.getElementById("result-a"),
      error: document.getElementById("error-a"),
    },
    B: {
      title: document.getElementById("side-b-title"),
      meta: document.getElementById("side-b-meta"),
      link: document.getElementById("side-b-link"),
      loader: document.getElementById("loader-b"),
      result: document.getElementById("result-b"),
      error: document.getElementById("error-b"),
    },
  };

  let activeMatchup = ARENA_MATCHUPS[0];
  let handles = { A: null, B: null };
  let inFlightHandles = { A: null, B: null };
  let lastResults = { A: null, B: null };
  let isRunning = false;
  let mountGeneration = 0;

  function updateRunButton({ keepStatus = false } = {}) {
    const readyA = Boolean(handles.A);
    const readyB = Boolean(handles.B);
    runBtn.disabled = isRunning || (!readyA && !readyB);

    if (isRunning) {
      runBtn.textContent = "Running in Web Workers…";
      return;
    }
    if (readyA && readyB) {
      runBtn.textContent = "Run both models side-by-side";
      if (!keepStatus) {
        runStatus.textContent = "Both models are ready on your device.";
        runStatus.className = "status ok";
      }
    } else if (readyA || readyB) {
      const readyName = readyA ? activeMatchup.models[0].name : activeMatchup.models[1].name;
      const missingName = readyA ? activeMatchup.models[1].name : activeMatchup.models[0].name;
      runBtn.textContent = `Run ${readyName} (download ${missingName} for diff)`;
      if (!keepStatus) {
        runStatus.textContent = `${readyName} is ready. Download ${missingName} above for a full head-to-head comparison.`;
        runStatus.className = "status";
      }
    } else {
      runBtn.textContent = "Run both models side-by-side";
      if (!keepStatus) {
        runStatus.textContent = "Download both models above (cached models initialise automatically).";
        runStatus.className = "status";
      }
    }
  }

  function clearErrors() {
    runError.hidden = true;
    runError.textContent = "";
    sideEls.A.error.hidden = true;
    sideEls.A.error.textContent = "";
    sideEls.B.error.hidden = true;
    sideEls.B.error.textContent = "";
  }

  function renderInputs(matchup, preset) {
    inputsContainer.textContent = "";
    if (matchup.mode === "embeddings") {
      const qLabel = document.createElement("label");
      qLabel.className = "arena-field";
      qLabel.htmlFor = "input-query";
      qLabel.textContent = "Query sentence";
      const qInput = document.createElement("input");
      qInput.type = "text";
      qInput.id = "input-query";
      qInput.value = preset.query;
      qLabel.append(qInput);
      inputsContainer.append(qLabel);

      const candGrid = document.createElement("div");
      candGrid.className = "cand-grid";
      preset.candidates.forEach((text, idx) => {
        const cLabel = document.createElement("label");
        cLabel.className = "arena-field";
        cLabel.htmlFor = `input-cand-${idx}`;
        cLabel.textContent = `Passage ${idx + 1}`;
        const ta = document.createElement("textarea");
        ta.id = `input-cand-${idx}`;
        ta.rows = 3;
        ta.value = text;
        cLabel.append(ta);
        candGrid.append(cLabel);
      });
      inputsContainer.append(candGrid);
    } else if (matchup.mode === "sentiment") {
      const tLabel = document.createElement("label");
      tLabel.className = "arena-field";
      tLabel.htmlFor = "input-text";
      tLabel.textContent = "Text to classify";
      const ta = document.createElement("textarea");
      ta.id = "input-text";
      ta.rows = 3;
      ta.value = preset.text;
      tLabel.append(ta);
      inputsContainer.append(tLabel);
    } else {
      const tLabel = document.createElement("label");
      tLabel.className = "arena-field";
      tLabel.htmlFor = "input-text";
      tLabel.textContent = "Text to classify";
      const ta = document.createElement("textarea");
      ta.id = "input-text";
      ta.rows = 3;
      ta.value = preset.text;
      tLabel.append(ta);

      const lLabel = document.createElement("label");
      lLabel.className = "arena-field";
      lLabel.htmlFor = "input-labels";
      lLabel.textContent = "Candidate labels (comma-separated)";
      const lInput = document.createElement("input");
      lInput.type = "text";
      lInput.id = "input-labels";
      lInput.value = preset.labels;
      lLabel.append(lInput);

      const mLabel = document.createElement("label");
      mLabel.className = "arena-checkbox";
      const mBox = document.createElement("input");
      mBox.type = "checkbox";
      mBox.id = "input-multilabel";
      mBox.checked = Boolean(preset.multiLabel);
      mLabel.append(mBox, document.createTextNode(" Multi-label mode (independent scores per label)"));

      inputsContainer.append(tLabel, lLabel, mLabel);
    }
  }

  function readPayload(matchup) {
    if (matchup.mode === "embeddings") {
      const query = document.getElementById("input-query")?.value.trim() || "";
      const candidates = [0, 1, 2]
        .map((i) => document.getElementById(`input-cand-${i}`)?.value.trim() || "")
        .filter(Boolean);
      if (!query) throw new Error("Enter a query sentence before running.");
      if (candidates.length === 0) throw new Error("Enter at least one candidate passage.");
      return { query, candidates };
    }
    if (matchup.mode === "sentiment") {
      const text = document.getElementById("input-text")?.value.trim() || "";
      if (!text) throw new Error("Enter a sentence to analyse.");
      return { text };
    }
    const text = document.getElementById("input-text")?.value.trim() || "";
    const labels = parseLabels(document.getElementById("input-labels")?.value || "");
    const multiLabel = Boolean(document.getElementById("input-multilabel")?.checked);
    if (!text) throw new Error("Enter text to classify.");
    if (labels.length < 2) throw new Error("Provide at least two comma-separated candidate labels.");
    return { text, labels, multiLabel };
  }

  async function mountSide(sideKey, model, generation) {
    const el = sideEls[sideKey];
    el.title.textContent = `Model ${sideKey}: ${model.name}`;
    el.meta.textContent = `${model.modelId} · ${model.paramsLabel} · ~${model.sizeMB} MB`;
    el.link.href = model.href;
    el.link.textContent = `Open ${model.name} full demo →`;
    el.loader.textContent = "";
    renderSideResult(el.result, model, null);

    createModelLoader({
      mount: el.loader,
      model: {
        modelId: model.modelId,
        runtime: model.runtime,
        dtype: model.dtype,
        sizeMB: model.sizeMB,
        requiresWebGPU: model.backend === "webgpu",
      },
      load: async (onProgress) => {
        const handle = createWorkerHandle();
        inFlightHandles[sideKey] = handle;
        try {
          await handle.load(
            {
              task: model.task,
              model: model.modelId,
              backend: model.backend,
              dtype: model.dtype,
            },
            onProgress,
          );
          if (generation !== mountGeneration) {
            handle.terminate();
            throw new Error("Arena matchup changed during load.");
          }
          if (inFlightHandles[sideKey] === handle) inFlightHandles[sideKey] = null;
          return handle;
        } catch (err) {
          if (inFlightHandles[sideKey] === handle) inFlightHandles[sideKey] = null;
          handle.terminate();
          throw err;
        }
      },
      onReady: (handle) => {
        if (generation !== mountGeneration) {
          handle.terminate();
          return;
        }
        handles[sideKey] = handle;
        el.error.hidden = true;
        updateRunButton();
      },
      onError: (err) => {
        if (generation !== mountGeneration) return;
        handles[sideKey] = null;
        el.error.hidden = false;
        el.error.textContent = `Model ${sideKey} failed to load: ${err?.message || err}`;
        updateRunButton();
      },
      dispose: async (handle) => {
        await handle.dispose();
      },
      onDispose: () => {
        if (generation !== mountGeneration) return;
        handles[sideKey] = null;
        lastResults[sideKey] = null;
        renderSideResult(el.result, model, null);
        renderDiffPanel(diffSection, activeMatchup, lastResults.A, lastResults.B);
        updateRunButton();
      },
    });
  }

  async function selectMatchup(matchupId) {
    const next = ARENA_MATCHUPS.find((m) => m.id === matchupId) || ARENA_MATCHUPS[0];
    const generation = ++mountGeneration;

    // Cleanly tear down previous matchup's ready AND in-flight workers so RAM/network stay clean
    for (const key of ["A", "B"]) {
      for (const pool of [inFlightHandles, handles]) {
        if (pool[key]) {
          try {
            pool[key].terminate();
          } catch { /* ignore */ }
          pool[key] = null;
        }
      }
    }
    lastResults = { A: null, B: null };
    activeMatchup = next;
    clearErrors();
    diffSection.hidden = true;
    diffSection.textContent = "";

    for (const btn of matchupBar.querySelectorAll("button[data-matchup]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.matchup === next.id));
    }

    matchupTitle.textContent = next.name;
    matchupDesc.textContent = next.description;

    presetRow.textContent = "";
    next.presets.forEach((preset, idx) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "pill";
      chip.textContent = preset.label;
      chip.addEventListener("click", () => {
        renderInputs(next, preset);
        clearErrors();
      });
      presetRow.append(chip);
      if (idx === 0) renderInputs(next, preset);
    });

    const params = new URLSearchParams(location.search);
    params.set("arena", next.id);
    history.replaceState(null, "", `${location.pathname}?${params.toString()}`);

    updateRunButton();
    await Promise.all([
      mountSide("A", next.models[0], generation),
      mountSide("B", next.models[1], generation),
    ]);
  }

  async function runComparison() {
    clearErrors();
    let payload;
    try {
      payload = readPayload(activeMatchup);
    } catch (err) {
      runError.hidden = false;
      runError.textContent = err.message;
      return;
    }

    // Clear prior results and diff panel so a partial failure never compares stale cross-input outputs.
    lastResults = { A: null, B: null };
    diffSection.hidden = true;
    diffSection.textContent = "";
    isRunning = true;
    updateRunButton();
    runStatus.textContent = "Running inference in dedicated Web Workers…";
    runStatus.className = "status";

    const runSide = async (sideKey, model) => {
      const handle = handles[sideKey];
      if (!handle) {
        renderSideResult(sideEls[sideKey].result, model, null);
        return null;
      }
      const sidePayload =
        activeMatchup.mode === "embeddings"
          ? { ...payload, pooling: model.pooling || "mean" }
          : payload;
      try {
        const res = await handle.run(activeMatchup.mode, sidePayload);
        lastResults[sideKey] = res;
        renderSideResult(sideEls[sideKey].result, model, res);
        return res;
      } catch (err) {
        lastResults[sideKey] = null;
        sideEls[sideKey].result.textContent = "";
        sideEls[sideKey].error.hidden = false;
        sideEls[sideKey].error.textContent = `Inference error on ${model.name}: ${err?.message || err}`;
        return null;
      }
    };

    try {
      const [resA, resB] = await Promise.all([
        runSide("A", activeMatchup.models[0]),
        runSide("B", activeMatchup.models[1]),
      ]);
      const pair = resolveCurrentDiffPair(resA, resB);
      renderDiffPanel(diffSection, activeMatchup, pair?.resA || null, pair?.resB || null);
      if (pair) {
        runStatus.textContent = `Done — ${activeMatchup.models[0].name} (${pair.resA.ms} ms) vs ${activeMatchup.models[1].name} (${pair.resB.ms} ms).`;
        runStatus.className = "status ok";
      } else if (resA || resB) {
        runStatus.textContent = "Completed on the ready model. Download the second model above to view the diff.";
        runStatus.className = "status";
      } else {
        runError.hidden = false;
        runError.textContent = "Neither model produced a result. Check the errors shown on each card.";
      }
    } finally {
      isRunning = false;
      updateRunButton({ keepStatus: true });
    }
  }

  // Build matchup switcher pills
  matchupBar.textContent = "";
  for (const m of ARENA_MATCHUPS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "pill";
    btn.dataset.matchup = m.id;
    btn.setAttribute("aria-pressed", "false");
    btn.textContent = m.shortName;
    btn.addEventListener("click", () => selectMatchup(m.id));
    matchupBar.append(btn);
  }

  runBtn.addEventListener("click", runComparison);

  const initialId = new URLSearchParams(location.search).get("arena") || ARENA_MATCHUPS[0].id;
  await selectMatchup(initialId);
}

if (typeof document !== "undefined") {
  initArena();
}
