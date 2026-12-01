// Pocket Architecture Arena — Pure Core Logic (zero DOM dependencies, Node 22 testable)
// Grounded 4-architecture catalog (Mamba-2 Hybrid, 1-Bit q1 1.7B, 80-Layer Deep Llama,
// Compact Edge Qwen3), 4 architecture-stress presets, strict JSON/schema & task evaluators,
// parameter-per-byte efficiency math, word-level LCS diff, and OWASP-safe .md/.csv/.json exporters.

export const ARENA_SCHEMA_VERSION = "webai.arch-arena-run.v1";
export const MAX_PROMPT_CHARS = 8000;
export const MAX_UPLOAD_BYTES = 512 * 1024;

export const DEFAULT_TEMPERATURE = 0.0;
export const DEFAULT_MAX_TOKENS = 144;
export const MIN_TEMPERATURE = 0.0;
export const MAX_TEMPERATURE = 1.0;
export const MIN_MAX_TOKENS = 48;
export const MAX_MAX_TOKENS = 256;

export const GRANITE_SIZE_MB = 264.8;
export const BONSAI_SIZE_MB = 300.2;
export const BAGUETTOTRON_SIZE_MB_WEBGPU = 239.2;
export const BAGUETTOTRON_SIZE_MB_WASM = 328.6;
export const MNN_POCKET_SIZE_MB_WASM = 368.5;
export const WEBGPU_TRIO_SIZE_MB = Number(
  (GRANITE_SIZE_MB + BONSAI_SIZE_MB + BAGUETTOTRON_SIZE_MB_WEBGPU).toFixed(1),
);
export const CPU_DUO_SIZE_MB = Number(
  (BAGUETTOTRON_SIZE_MB_WASM + MNN_POCKET_SIZE_MB_WASM).toFixed(1),
);

export const CONTENDERS = Object.freeze([
  Object.freeze({
    id: "granite",
    slotGroup: "pack",
    name: "IBM Granite 4.0-H 350M",
    shortName: "Granite 4.0-H",
    archTag: "Hybrid Mamba-2 SSM",
    archSummary: "32L (28 Mamba-2 + 4 Attn) · 768d · 32k ctx",
    modelType: "granitemoehybrid",
    hfRepo: "onnx-community/granite-4.0-h-350m-ONNX",
    revision: "06653818ebf090337d196df49a805d83ec0d211b",
    license: "Apache-2.0",
    runtimeLabel: "Transformers.js 4.3.2 (WebGPU)",
    paramsMillions: 340,
    requiresWebGPU: true,
    webgpuDtype: "q4",
    webgpuSizeMB: GRANITE_SIZE_MB,
    webgpuWeightBytes: 260709616,
    wasmSupported: false,
    wasmBlockReason:
      "ORT Web WASM lacks a CPU kernel for com.microsoft.GatherBlockQuantized(1) on /model/embed_tokens/Gather_Quant.",
    wasmDtype: null,
    wasmSizeMB: null,
    wasmWeightBytes: null,
    colorToken: "accent",
  }),
  Object.freeze({
    id: "bonsai",
    slotGroup: "pack",
    name: "PrismML Bonsai 1.7B (1-Bit)",
    shortName: "Bonsai 1.7B q1",
    archTag: "1-Bit q1 Qwen3",
    archSummary: "1.7B params packed in 291 MB · 28L × 2048d",
    modelType: "qwen3",
    hfRepo: "onnx-community/Bonsai-1.7B-ONNX",
    revision: "89d9efdafdad2249a8c8f1568ecf2f1707866d31",
    license: "Apache-2.0",
    runtimeLabel: "Transformers.js 4.3.2 (WebGPU q1)",
    paramsMillions: 1700,
    requiresWebGPU: true,
    webgpuDtype: "q1",
    webgpuSizeMB: BONSAI_SIZE_MB,
    webgpuWeightBytes: 291056445,
    wasmSupported: false,
    wasmBlockReason:
      "ORT Web WASM lacks a CPU kernel for com.microsoft.GatherBlockQuantized(1) on /model/embed_tokens/Gather_Quant.",
    wasmDtype: null,
    wasmSizeMB: null,
    wasmWeightBytes: null,
    colorToken: "good",
  }),
  Object.freeze({
    id: "baguettotron",
    slotGroup: "pack",
    name: "PleIAs Baguettotron 321M",
    shortName: "Baguettotron",
    archTag: "80-Layer Deep Llama",
    archSummary: "80L × 576d · GQA 9:3 · 4k ctx · SYNTH",
    modelType: "llama",
    hfRepo: "onnx-community/Baguettotron-ONNX",
    revision: "ef6eeade398963f79c777855678b5e6abdca43c4",
    license: "Apache-2.0",
    runtimeLabel: "Transformers.js 4.3.2 (WebGPU + CPU WASM)",
    paramsMillions: 321,
    requiresWebGPU: false,
    webgpuDtype: "q4f16",
    webgpuSizeMB: BAGUETTOTRON_SIZE_MB_WEBGPU,
    webgpuWeightBytes: 236196438,
    wasmSupported: true,
    wasmBlockReason: null,
    wasmDtype: "q8",
    wasmSizeMB: BAGUETTOTRON_SIZE_MB_WASM,
    wasmWeightBytes: 325621463,
    colorToken: "warn",
  }),
  Object.freeze({
    id: "mnn-pocket",
    slotGroup: "optional",
    name: "Alibaba MNN-Pocket 0.3B",
    shortName: "MNN-Pocket 0.3B",
    archTag: "Compact Qwen3 Edge",
    archSummary: "28L × 896d · GQA 14:2 · 40k ctx · CPU int8",
    modelType: "qwen3",
    hfRepo: "onnx-community/MNN-Pocket-0.3B-ONNX",
    revision: "e16a91daf9a044ed57a28692837d20cd2a75a08f",
    license: "Apache-2.0",
    runtimeLabel: "Transformers.js 3.7.5 (CPU WASM int8)",
    paramsMillions: 300,
    requiresWebGPU: false,
    webgpuDtype: "int8",
    webgpuSizeMB: MNN_POCKET_SIZE_MB_WASM,
    webgpuWeightBytes: 363746041,
    wasmSupported: true,
    wasmBlockReason: null,
    wasmDtype: "int8",
    wasmSizeMB: MNN_POCKET_SIZE_MB_WASM,
    wasmWeightBytes: 363746041,
    colorToken: "accent",
  }),
]);

export const DEFAULT_WEBGPU_LANES = Object.freeze(["granite", "bonsai", "baguettotron"]);
export const DEFAULT_CPU_LANES = Object.freeze(["baguettotron", "mnn-pocket", "granite"]);

export const STRESS_PRESETS = Object.freeze([
  Object.freeze({
    id: "strict-json",
    label: "Strict JSON Extraction",
    badge: "Schema",
    evaluatorKind: "json-schema",
    systemPrompt:
      "You are a strict JSON extraction engine. Output ONLY a single valid JSON object with keys name, role, city, year, and stack (array of strings). Do not add markdown fences or commentary.",
    prompt:
      'Extract name, role, city, year, and stack (array of strings) as strict JSON from this dispatch:\n"In 2026, Elena Vance led the WebGPU compiler team in Bristol, shipping browser kernels in WGSL, Rust, and WebAssembly."',
    requiredKeys: Object.freeze(["name", "role", "city", "year", "stack"]),
    expectedFacts: Object.freeze({ name: "elena", city: "bristol", year: "2026" }),
  }),
  Object.freeze({
    id: "code-bugfix",
    label: "Code Bug Fix",
    badge: "JS",
    evaluatorKind: "code-bugfix",
    systemPrompt:
      "You are a concise JavaScript engineer. State the bug in one short sentence, then write the corrected average(nums) function cleanly.",
    prompt:
      "Fix the bug in this JavaScript function so it returns the arithmetic mean of non-empty numeric arrays and 0 for an empty array:\n\nfunction average(nums) {\n  let sum = 0;\n  for (let i = 1; i <= nums.length; i++) {\n    sum += nums[i];\n  }\n  return sum / nums.length;\n}",
    requiredKeys: Object.freeze([]),
    expectedFacts: Object.freeze({}),
  }),
  Object.freeze({
    id: "logic-puzzle",
    label: "Logic Puzzle",
    badge: "Deduction",
    evaluatorKind: "logic-puzzle",
    systemPrompt:
      "Solve the deduction puzzle concisely. On the final line, clearly match each engineer to their exact runtime.",
    prompt:
      "Three engineers (Amara, Ben, Chen) each debug a distinct runtime (WebGPU, WASM, WebNN):\n1. Amara does not use WebGPU.\n2. Ben works exclusively on WebNN.\n3. Chen is not on WASM.\nMatch each engineer to their runtime.",
    requiredKeys: Object.freeze([]),
    expectedFacts: Object.freeze({ amara: "wasm", ben: "webnn", chen: "webgpu" }),
  }),
  Object.freeze({
    id: "structured-summary",
    label: "Structured Summary",
    badge: "3 Bullets",
    evaluatorKind: "structured-summary",
    systemPrompt:
      "Summarize the memo in exactly 3 concise bullet points starting with '- ', followed by one final line starting with 'Risk:'.",
    prompt:
      'Summarize this engineering memo into 3 short bullets and 1 Risk line:\n"Moving client inference from fp32 to 4-bit block quantization shrank model downloads from 1.3 GB to 260 MB and lifted WebGPU decode speed from 18 tok/s to 64 tok/s. Peak tab memory fell 76%, letting three models coexist cleanly. However, CPU-only laptops without WebGPU must fall back to int8 WASM kernels that run slower and omit shader-f16 speedups."',
    requiredKeys: Object.freeze([]),
    expectedFacts: Object.freeze({}),
  }),
]);

export function getContender(id) {
  return CONTENDERS.find((c) => c.id === id) || CONTENDERS[0];
}

export function getStressPreset(id) {
  return STRESS_PRESETS.find((p) => p.id === id) || STRESS_PRESETS[0];
}

export function clampTemperature(val) {
  const n = Number(val);
  if (!Number.isFinite(n)) return DEFAULT_TEMPERATURE;
  return Number(Math.max(MIN_TEMPERATURE, Math.min(MAX_TEMPERATURE, n)).toFixed(2));
}

export function clampMaxTokens(val) {
  const n = Math.round(Number(val));
  if (!Number.isFinite(n)) return DEFAULT_MAX_TOKENS;
  return Math.max(MIN_MAX_TOKENS, Math.min(MAX_MAX_TOKENS, n));
}

export function getEffectiveWeightSpec(contender, device = "webgpu") {
  const c = typeof contender === "string" ? getContender(contender) : contender;
  if (device === "wasm" && c.wasmSupported) {
    return {
      device: "wasm",
      dtype: c.wasmDtype,
      sizeMB: c.wasmSizeMB,
      weightBytes: c.wasmWeightBytes,
    };
  }
  return {
    device: c.id === "mnn-pocket" ? "wasm" : "webgpu",
    dtype: c.webgpuDtype,
    sizeMB: c.webgpuSizeMB,
    weightBytes: c.webgpuWeightBytes,
  };
}

// ── Strip Reasoning Traces (<think>...</think>) While Preserving Trace ───────

export function splitReasoningTrace(rawText) {
  const text = String(rawText || "");
  const closeIdx = text.indexOf("</think>");
  if (closeIdx !== -1) {
    const thinking = text.slice(0, closeIdx).replace(/^[\s\S]*?<think>\s*/i, "").trim();
    const answer = text.slice(closeIdx + "</think>".length).trim();
    return { thinking, answer: answer || text.trim() };
  }
  if (/^\s*<think>/i.test(text)) {
    return { thinking: text.replace(/^\s*<think>\s*/i, "").trim(), answer: "" };
  }
  return { thinking: "", answer: text.trim() };
}

// ── Strict JSON + Schema & Task Evaluators ───────────────────────────────────

export function extractJsonCandidate(text) {
  const trimmed = String(text || "").trim();
  if (!trimmed) return { candidate: "", strictRaw: false };

  if (trimmed.startsWith("{") && trimmed.endsWith("}")) {
    return { candidate: trimmed, strictRaw: true };
  }

  const fence = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fence && fence[1]) {
    return { candidate: fence[1].trim(), strictRaw: false };
  }

  const first = trimmed.indexOf("{");
  const last = trimmed.lastIndexOf("}");
  if (first !== -1 && last > first) {
    return { candidate: trimmed.slice(first, last + 1).trim(), strictRaw: false };
  }
  return { candidate: "", strictRaw: false };
}

export function evaluateJsonSchema(rawText, requiredKeys = ["name", "role", "city", "year", "stack"]) {
  const { answer } = splitReasoningTrace(rawText);
  const { candidate, strictRaw } = extractJsonCandidate(answer);
  if (!candidate) {
    return {
      jsonValid: false,
      strictRawJson: false,
      schemaPass: false,
      taskPass: false,
      scoreLabel: "Invalid JSON",
      details: "No JSON object found in output.",
      parsedJson: null,
      extractedKeys: [],
    };
  }

  let parsed = null;
  try {
    parsed = JSON.parse(candidate);
  } catch (err) {
    return {
      jsonValid: false,
      strictRawJson: false,
      schemaPass: false,
      taskPass: false,
      scoreLabel: "Parse Error",
      details: `JSON.parse failed: ${String(err?.message || err)}`,
      parsedJson: null,
      extractedKeys: [],
    };
  }

  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return {
      jsonValid: true,
      strictRawJson: strictRaw,
      schemaPass: false,
      taskPass: false,
      scoreLabel: "Not Object",
      details: "Parsed JSON is not a plain object.",
      parsedJson: parsed,
      extractedKeys: [],
    };
  }

  const keys = Object.keys(parsed);
  const lowerMap = new Map(keys.map((k) => [k.toLowerCase(), parsed[k]]));
  const missing = requiredKeys.filter((k) => !lowerMap.has(k.toLowerCase()));
  const stackVal = lowerMap.get("stack");
  const stackOk = !requiredKeys.includes("stack") || (Array.isArray(stackVal) && stackVal.length >= 2);
  const yearVal = lowerMap.get("year");
  const yearOk =
    !requiredKeys.includes("year") ||
    typeof yearVal === "number" ||
    /^\d{4}$/.test(String(yearVal ?? "").trim());

  const schemaPass = missing.length === 0 && stackOk && yearOk;
  const factsText = JSON.stringify(parsed).toLowerCase();
  const factsHit =
    requiredKeys.length === 0 ||
    (factsText.includes("elena") && factsText.includes("bristol") && factsText.includes("2026"));

  return {
    jsonValid: true,
    strictRawJson: strictRaw,
    schemaPass,
    taskPass: schemaPass && factsHit,
    scoreLabel: schemaPass
      ? strictRaw
        ? "JSON + Schema Pass"
        : "Schema Pass (Wrapped)"
      : missing.length > 0
        ? `JSON OK · Missing ${missing.length}`
        : "JSON OK · Type Mismatch",
    details: schemaPass
      ? `${keys.length} keys validated${strictRaw ? " (strict raw JSON)" : " (extracted from prose/fence)"}.`
      : `Missing/invalid fields: ${[...missing, ...(!stackOk ? ["stack[]"] : []), ...(!yearOk ? ["year"] : [])].join(", ")}.`,
    parsedJson: parsed,
    extractedKeys: keys,
  };
}

export function evaluateCodeBugFix(rawText) {
  const { answer } = splitReasoningTrace(rawText);
  const src = answer || String(rawText || "");
  const hasZeroStart =
    /\b(?:let|var|const)\s+i\s*=\s*0\b/.test(src) ||
    /\.reduce\s*\(/.test(src) ||
    /\bfor\s*\(\s*(?:const|let|var)\s+\w+\s+of\b/.test(src);
  const hasStrictLt =
    /\bi\s*<\s*nums\.length\b/.test(src) ||
    /\.reduce\s*\(/.test(src) ||
    /\bfor\s*\(\s*(?:const|let|var)\s+\w+\s+of\b/.test(src);
  const hasEmptyGuard =
    /nums\.length\s*===?\s*0|!nums\.length|nums\.length\s*<=?\s*0|nums\.length\s*\?/.test(src);
  const noOldBug = !/i\s*=\s*1\s*;\s*i\s*<=\s*nums\.length/.test(src);

  const checksPassed = [hasZeroStart, hasStrictLt, hasEmptyGuard, noOldBug].filter(Boolean).length;
  const taskPass = hasZeroStart && hasStrictLt && hasEmptyGuard;

  return {
    jsonValid: null,
    strictRawJson: false,
    schemaPass: taskPass,
    taskPass,
    scoreLabel: taskPass ? "Bug Fix Pass (4/4)" : `Partial Fix (${checksPassed}/4)`,
    details: `0-indexed=${hasZeroStart ? "yes" : "no"}, bounds=${hasStrictLt ? "yes" : "no"}, empty-guard=${hasEmptyGuard ? "yes" : "no"}.`,
    parsedJson: null,
    extractedKeys: [],
  };
}

export function evaluateLogicPuzzle(rawText) {
  const { answer } = splitReasoningTrace(rawText);
  const text = (answer || String(rawText || "")).toLowerCase();
  const assignRe = (person, runtime) =>
    new RegExp(
      `(?:^|[\\n,;•\\-*])\\s*\\*{0,2}${person}\\*{0,2}\\s*(?::|=|→|->|\\buses\\b|\\bis\\s+on\\b|\\bworks(?:\\s+exclusively)?\\s+on\\b|\\bdebugs\\b)\\s*\\*{0,2}${runtime}\\*{0,2}\\b`,
      "i",
    );
  const benWebnn = assignRe("ben", "webnn").test(text);
  const amaraWasm = assignRe("amara", "wasm").test(text);
  const chenWebgpu = assignRe("chen", "webgpu").test(text);
  const hits = [amaraWasm, benWebnn, chenWebgpu].filter(Boolean).length;
  const taskPass = hits === 3;

  return {
    jsonValid: null,
    strictRawJson: false,
    schemaPass: taskPass,
    taskPass,
    scoreLabel: taskPass ? "Deduction 3/3 Pass" : `Deduction ${hits}/3`,
    details: `Amara=WASM (${amaraWasm ? "ok" : "miss"}), Ben=WebNN (${benWebnn ? "ok" : "miss"}), Chen=WebGPU (${chenWebgpu ? "ok" : "miss"}).`,
    parsedJson: null,
    extractedKeys: [],
  };
}

export function evaluateStructuredSummary(rawText) {
  const { answer } = splitReasoningTrace(rawText);
  const lines = (answer || String(rawText || ""))
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  const bullets = lines.filter((l) => /^(?:[-*•]|\d+\.)\s+/.test(l));
  const hasRisk = lines.some((l) => /^risk\s*:/i.test(l) || /\*\*risk\*\*\s*:/i.test(l));
  const taskPass = bullets.length === 3 && hasRisk;

  return {
    jsonValid: null,
    strictRawJson: false,
    schemaPass: taskPass,
    taskPass,
    scoreLabel: taskPass ? "Format Pass (3 + Risk)" : `${bullets.length} Bullets · Risk ${hasRisk ? "Yes" : "No"}`,
    details: `Detected ${bullets.length} bullet item(s) and ${hasRisk ? "1 Risk line" : "no Risk line"}.`,
    parsedJson: null,
    extractedKeys: [],
  };
}

export function evaluateModelOutput(presetId, rawText) {
  const preset = STRESS_PRESETS.find((p) => p.id === presetId);
  if (preset?.evaluatorKind === "json-schema") {
    return evaluateJsonSchema(rawText, preset.requiredKeys);
  }
  if (preset?.evaluatorKind === "code-bugfix") return evaluateCodeBugFix(rawText);
  if (preset?.evaluatorKind === "logic-puzzle") return evaluateLogicPuzzle(rawText);
  if (preset?.evaluatorKind === "structured-summary") return evaluateStructuredSummary(rawText);

  const trimmed = String(rawText || "").trim();
  if (trimmed.startsWith("{") || trimmed.includes("```json")) {
    return evaluateJsonSchema(rawText, []);
  }
  return {
    jsonValid: null,
    strictRawJson: false,
    schemaPass: trimmed.length > 0,
    taskPass: trimmed.length > 0,
    scoreLabel: trimmed.length > 0 ? "Completed" : "Empty",
    details: `${trimmed.length} chars generated.`,
    parsedJson: null,
    extractedKeys: [],
  };
}

// ── Parameter-per-Byte Efficiency Telemetry ──────────────────────────────────

export function computeEfficiencyMetrics({
  paramsMillions = 0,
  weightBytes = 0,
  decodeTokPerSec = 0,
  ttftMs = 0,
}) {
  const safeBytes = Math.max(1, Number(weightBytes) || 0);
  const safeParams = Math.max(0, Number(paramsMillions) || 0) * 1e6;
  const paramsPerByte = Number((safeParams / safeBytes).toFixed(2));
  const bitsPerParam = safeParams > 0 ? Number(((safeBytes * 8) / safeParams).toFixed(2)) : 0;
  const sizeGB = safeBytes / 1e9;
  const tokPerSecPerGB = sizeGB > 0 ? Number(((Number(decodeTokPerSec) || 0) / sizeGB).toFixed(1)) : 0;
  return {
    paramsPerByte,
    bitsPerParam,
    tokPerSecPerGB,
    ttftMs: Math.max(0, Math.round(Number(ttftMs) || 0)),
  };
}

// ── Deterministic Word-Level LCS Diff Engine (safe DOM construction only) ────

export function tokenizeForDiff(text) {
  return String(text || "")
    .trim()
    .split(/(\s+)/)
    .filter((tok) => tok.length > 0);
}

export function computeWordDiff(baseText, targetText) {
  const a = tokenizeForDiff(baseText);
  const b = tokenizeForDiff(targetText);
  if (!a.length && !b.length) {
    return { ops: [], similarityPct: 100, equalWords: 0, addedWords: 0, removedWords: 0 };
  }

  const MAX_TOK = 220;
  const sa = a.slice(0, MAX_TOK);
  const sb = b.slice(0, MAX_TOK);
  const m = sa.length;
  const n = sb.length;
  const dp = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));

  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      if (sa[i] === sb[j]) dp[i][j] = dp[i + 1][j + 1] + 1;
      else dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
    }
  }

  const rawOps = [];
  let i = 0;
  let j = 0;
  while (i < m && j < n) {
    if (sa[i] === sb[j]) {
      rawOps.push({ kind: "equal", text: sa[i] });
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      rawOps.push({ kind: "del", text: sa[i] });
      i++;
    } else {
      rawOps.push({ kind: "ins", text: sb[j] });
      j++;
    }
  }
  while (i < m) rawOps.push({ kind: "del", text: sa[i++] });
  while (j < n) rawOps.push({ kind: "ins", text: sb[j++] });

  const ops = [];
  let equalWords = 0;
  let addedWords = 0;
  let removedWords = 0;
  for (const op of rawOps) {
    const isWord = /\S/.test(op.text);
    if (isWord) {
      if (op.kind === "equal") equalWords++;
      else if (op.kind === "ins") addedWords++;
      else removedWords++;
    }
    const prev = ops[ops.length - 1];
    if (prev && prev.kind === op.kind) {
      prev.text += op.text;
    } else {
      ops.push({ kind: op.kind, text: op.text });
    }
  }

  const denom = Math.max(1, equalWords + Math.max(addedWords, removedWords));
  const similarityPct = Math.round((equalWords / denom) * 100);
  return { ops, similarityPct, equalWords, addedWords, removedWords };
}

// ── OWASP Formula-Neutralized .csv / .md / .json Benchmark Dossier Exporters ─

export function sanitizeReportText(value) {
  const cleaned = String(value ?? "").replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, " ");
  if (/^[\s]*[=+\-@\t\r]/.test(cleaned)) {
    return `'${cleaned}`;
  }
  return cleaned;
}

export function escapeCsvCell(value) {
  const safe = sanitizeReportText(String(value ?? "").replace(/\r?\n/g, " "));
  if (/[",\n\r]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function buildCsvBenchmark({ presetLabel = "", raceMode = "sequential", results = [] }) {
  const headers = [
    "model_id",
    "model_name",
    "architecture",
    "hf_repo",
    "backend",
    "dtype",
    "size_mb",
    "params_m",
    "params_per_byte",
    "bits_per_param",
    "ttft_ms",
    "decode_tok_s",
    "total_ms",
    "input_tokens",
    "generated_tokens",
    "json_valid",
    "schema_pass",
    "score_label",
    "race_mode",
    "preset",
    "output_excerpt",
  ];
  const rows = [headers.join(",")];
  for (const r of results) {
    const cells = [
      r.id || "",
      r.name || "",
      r.archTag || "",
      r.hfRepo || "",
      r.device || "",
      r.dtype || "",
      r.sizeMB ?? "",
      r.paramsMillions ?? "",
      r.efficiency?.paramsPerByte ?? "",
      r.efficiency?.bitsPerParam ?? "",
      r.ttftMs ?? "",
      r.decodeTokPerSec ?? "",
      r.genMs ?? "",
      r.inputTokens ?? "",
      r.generatedTokens ?? "",
      r.evaluation?.jsonValid === null || r.evaluation?.jsonValid === undefined
        ? "n/a"
        : String(Boolean(r.evaluation.jsonValid)),
      String(Boolean(r.evaluation?.schemaPass)),
      r.evaluation?.scoreLabel || "",
      raceMode,
      presetLabel,
      String(r.answer || r.output || "").slice(0, 240),
    ];
    rows.push(cells.map(escapeCsvCell).join(","));
  }
  return rows.join("\n") + "\n";
}

export function buildMarkdownDossier({
  presetLabel = "Custom Prompt",
  prompt = "",
  temperature = 0,
  maxTokens = DEFAULT_MAX_TOKENS,
  raceMode = "sequential",
  deviceSummary = "",
  results = [],
}) {
  const lines = [
    "# Pocket Architecture Arena — Benchmark Dossier",
    "",
    `- **Stress Test:** ${presetLabel}`,
    `- **Race Mode:** ${raceMode} · **Temperature:** ${temperature} · **Max Tokens:** ${maxTokens}`,
    `- **Detected Hardware:** ${deviceSummary || "Local browser runtime"}`,
    "",
    "## Prompt",
    "",
    "```text",
    String(prompt || "").trim(),
    "```",
    "",
    "## Architecture Telemetry Comparison",
    "",
    "| Model | Architecture | Backend / Dtype | TTFT (ms) | Decode (tok/s) | Tokens | Params/Byte | Check |",
    "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
  ];

  for (const r of results) {
    lines.push(
      `| ${r.name} | ${r.archTag} | ${r.device || "n/a"} / ${r.dtype || "n/a"} | ${r.ttftMs ?? "—"} | ${r.decodeTokPerSec ?? "—"} | ${r.generatedTokens ?? "—"} | ${r.efficiency?.paramsPerByte ?? "—"} | ${r.evaluation?.scoreLabel || r.status || "—"} |`,
    );
  }

  lines.push("", "## Verbatim Model Outputs", "");
  for (const r of results) {
    lines.push(`### ${r.name} (\`${r.hfRepo}\`)`, "");
    lines.push(
      `- **Metrics:** TTFT ${r.ttftMs ?? "—"} ms · ${r.decodeTokPerSec ?? "—"} tok/s · ${r.generatedTokens ?? 0} tokens · ${r.evaluation?.scoreLabel || "—"}`,
      "",
      "```text",
      String(r.answer || r.output || "(no output)").trim(),
      "```",
      "",
    );
  }
  return lines.join("\n");
}

export function buildJsonBenchmark({
  presetId = "custom",
  presetLabel = "Custom Prompt",
  prompt = "",
  temperature = 0,
  maxTokens = DEFAULT_MAX_TOKENS,
  raceMode = "sequential",
  deviceSummary = "",
  results = [],
}) {
  return JSON.stringify(
    {
      schema: ARENA_SCHEMA_VERSION,
      generatedAt: new Date().toISOString(),
      benchmark: {
        presetId: sanitizeReportText(presetId),
        presetLabel: sanitizeReportText(presetLabel),
        prompt: sanitizeReportText(prompt),
        temperature: clampTemperature(temperature),
        maxTokens: clampMaxTokens(maxTokens),
        raceMode: sanitizeReportText(raceMode),
        deviceSummary: sanitizeReportText(deviceSummary),
      },
      results: results.map((r) => ({
        id: r.id,
        name: sanitizeReportText(r.name),
        architecture: sanitizeReportText(r.archTag),
        hfRepo: r.hfRepo,
        license: r.license,
        device: r.device || null,
        dtype: r.dtype || null,
        sizeMB: r.sizeMB ?? null,
        paramsMillions: r.paramsMillions ?? null,
        efficiency: r.efficiency || null,
        ttftMs: r.ttftMs ?? null,
        decodeTokPerSec: r.decodeTokPerSec ?? null,
        genMs: r.genMs ?? null,
        inputTokens: r.inputTokens ?? null,
        generatedTokens: r.generatedTokens ?? null,
        evaluation: r.evaluation
          ? {
              jsonValid: r.evaluation.jsonValid,
              strictRawJson: r.evaluation.strictRawJson,
              schemaPass: r.evaluation.schemaPass,
              taskPass: r.evaluation.taskPass,
              scoreLabel: sanitizeReportText(r.evaluation.scoreLabel),
              details: sanitizeReportText(r.evaluation.details),
            }
          : null,
        output: sanitizeReportText(r.answer || r.output || ""),
        nanCount: Number(r.nanCount || 0),
      })),
    },
    null,
    2,
  );
}
