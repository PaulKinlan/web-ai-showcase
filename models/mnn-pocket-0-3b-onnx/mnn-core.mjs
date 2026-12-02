// MNN-Pocket 0.3B (onnx-community/MNN-Pocket-0.3B-ONNX) — pure, DOM-free core shared by all 5 routes,
// the Web Worker, and the Node 22 unit tests.
//
// Ground truth (verified against the Hugging Face API at revision e16a91daf9a044ed57a28692837d20cd2a75a08f):
//   - config.json: Qwen3ForCausalLM, 28 layers, hidden 896, 14 query heads / 2 KV heads (GQA 7:1 → "14:2"),
//     head_dim 64, FFN 2560 SiLU, max_position_embeddings 40960, vocab 65536, tied embeddings.
//   - generation_config.json: eos_token_id [65512 <|im_end|>, 65510 <|endoftext|>], pad 65510.
//   - chat_template.jinja: ChatML (<|im_start|>role\n…<|im_end|>\n), NO enable_thinking switch, but
//     added_tokens.json registers <think> 65534 / </think> 65535 (Qwen3 vocabulary heritage).
//   - Bytes the int8 CPU WASM path downloads: onnx/model_int8.onnx 363,746,041 B + tokenizer.json 4,766,512 B +
//     tokenizer_config.json 5,406 B + config.json 1,354 B + generation_config.json 140 B = 368,519,453 B (368.5 MB).
//   - License: apache-2.0 (model card front-matter + HF API cardData).
//
// Every helper here is deterministic and NaN-safe so the pages never print "NaN" telemetry.

export const SLUG = "mnn-pocket-0-3b-onnx";
export const MODEL_ID = "onnx-community/MNN-Pocket-0.3B-ONNX";
export const BASE_MODEL_ID = "taobao-mnn/MNN-Pocket-0.3B";
export const REVISION = "e16a91daf9a044ed57a28692837d20cd2a75a08f";
export const TASK = "text-generation";
export const MODALITY = "text";
export const FAMILY = "mnn-pocket";
export const LICENSE = "apache-2.0";
export const DTYPE = "int8";
export const DEVICE = "wasm";
export const TRANSFORMERS_VERSION = "3.7.5";

export const ONNX_FILE = "onnx/model_int8.onnx";
export const ONNX_BYTES = 363746041;
export const TOKENIZER_BYTES = 4766512;
export const TOKENIZER_CONFIG_BYTES = 5406;
export const CONFIG_BYTES = 1354;
export const GENERATION_CONFIG_BYTES = 140;
export const TOTAL_BYTES =
  ONNX_BYTES + TOKENIZER_BYTES + TOKENIZER_CONFIG_BYTES + CONFIG_BYTES + GENERATION_CONFIG_BYTES;
export const MODEL_SIZE_MB = 368.5;

export const ARCHITECTURE = Object.freeze({
  className: "Qwen3ForCausalLM",
  modelType: "qwen3",
  layers: 28,
  hiddenSize: 896,
  attentionHeads: 14,
  kvHeads: 2,
  headDim: 64,
  intermediateSize: 2560,
  maxPositions: 40960,
  vocabSize: 65536,
  tiedEmbeddings: true,
  params: "~0.3B",
});

export const SPECIAL_TOKENS = Object.freeze({
  "<|endoftext|>": 65510,
  "<|im_start|>": 65511,
  "<|im_end|>": 65512,
  "<tool_call>": 65524,
  "</tool_call>": 65525,
  "<think>": 65534,
  "</think>": 65535,
});
export const EOS_TOKEN_IDS = Object.freeze([65512, 65510]);

// Stage 0 evidence recorded in reports/w29-arena-wiring.json (headless Chrome, Apple Metal-3 host).
export const STAGE0 = Object.freeze({
  cpuWasm375: { loadMs: 1223, ttftMs: 139, decodeTokPerSec: 57.1 },
  cpuWasm432: { decodeTokPerSec: 52.8 },
  webgpuInt8_432: { decodeTokPerSec: 9.1, slowdownVsCpu432: 5.8 },
  webgpuQ4f16: "defective — fp16 overflow emits repeated backticks on 3.7.5 and 4.3.2",
});

// Stage 1 (multi-model) — reused built worker models/minilm-embeddings/worker.js.
export const STAGE1_MODEL_ID = "Xenova/all-MiniLM-L6-v2";
export const STAGE1_SLUG = "minilm-embeddings";
export const STAGE1_LICENSE = "apache-2.0";
export const STAGE1_DTYPE = "q8";
// onnx/model_quantized.onnx 22,972,370 + tokenizer.json 711,661 + tokenizer_config.json 366 + config.json 650.
export const STAGE1_BYTES = 22972370 + 711661 + 366 + 650;
export const STAGE1_SIZE_MB = 23.7;
export const COMBINED_MULTI_SIZE_MB = 392.2;

export const MAX_UPLOAD_BYTES = 256 * 1024;
export const ALLOWED_UPLOAD_EXTENSIONS = Object.freeze([".txt", ".md", ".json"]);

// ── Numbers & NaN discipline ─────────────────────────────────────────────────

export function finiteOr(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

export function round1(value) {
  return Math.round(finiteOr(value) * 10) / 10;
}

/** Recursively counts NaN / ±Infinity numbers in any JSON-like value. */
export function countNonFinite(value, seen = new Set()) {
  if (typeof value === "number") return Number.isFinite(value) ? 0 : 1;
  if (!value || typeof value !== "object" || seen.has(value)) return 0;
  seen.add(value);
  let total = 0;
  const items = Array.isArray(value) || ArrayBuffer.isView(value) ? Array.from(value) : Object.values(value);
  for (const item of items) total += countNonFinite(item, seen);
  return total;
}

/** TTFT + decode throughput with zero-division and NaN guards (decode excludes the prefill token). */
export function computeGenerationStats({ ttftMs, genMs, generatedTokens }) {
  const total = Math.max(0, Math.round(finiteOr(genMs)));
  const tokens = Math.max(0, Math.round(finiteOr(generatedTokens)));
  const ttft = Math.max(0, Math.round(finiteOr(ttftMs, total)));
  const decodeMs = Math.max(1, total - ttft);
  const decodeTokPerSec = tokens > 1 ? round1(((tokens - 1) / decodeMs) * 1000) : 0;
  const e2eTokPerSec = total > 0 ? round1((tokens / total) * 1000) : 0;
  return { ttftMs: ttft, genMs: total, generatedTokens: tokens, decodeTokPerSec, e2eTokPerSec };
}

// ── Prompt formatting (mirrors chat_template.jinja, both the tools and plain branches) ─────

/** Jinja `tojson` style serialisation (", " / ": " separators, insertion order) used by the template. */
export function toJinjaJson(value) {
  if (Array.isArray(value)) return `[${value.map(toJinjaJson).join(", ")}]`;
  if (value && typeof value === "object") {
    return `{${Object.entries(value).map(([k, v]) => `${JSON.stringify(k)}: ${toJinjaJson(v)}`).join(", ")}}`;
  }
  return JSON.stringify(value);
}

/**
 * Render messages exactly like the repo's chat_template.jinja: with `tools` it emits the template's
 * "# Tools … <tools></tools> … <tool_call>" system block; otherwise plain ChatML (system first,
 * user/assistant turns, optional assistant generation header). `thinkPrefill` appends Qwen3's
 * empty-think convention and `assistantPrefill` starts the assistant turn (e.g. "{" to force a JSON
 * object) — the prefill is part of the answer, so callers prepend it to the decoded completion.
 */
export function buildChatMlPrompt(messages, { addGenerationPrompt = true, thinkPrefill = false, assistantPrefill = "", tools = null } = {}) {
  const list = Array.isArray(messages) ? messages.filter((m) => m && typeof m.content === "string") : [];
  let out = "";
  const hasSystem = list[0]?.role === "system";
  if (Array.isArray(tools) && tools.length) {
    out += "<|im_start|>system\n";
    if (hasSystem) out += `${list[0].content}\n\n`;
    out +=
      "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" +
      "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
    for (const tool of tools) out += `\n${toJinjaJson(tool)}`;
    out +=
      "\n</tools>\n\nFor each function call, return a json object with function name and arguments within " +
      '<tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n';
  } else if (hasSystem) {
    out += `<|im_start|>system\n${list[0].content}<|im_end|>\n`;
  }
  list.forEach((m, i) => {
    if (m.role === "system" && i === 0) return;
    if (m.role === "assistant") out += `<|im_start|>assistant\n${m.content}<|im_end|>\n`;
    else out += `<|im_start|>${m.role === "system" ? "system" : "user"}\n${m.content}<|im_end|>\n`;
  });
  if (addGenerationPrompt) {
    out += "<|im_start|>assistant\n";
    if (thinkPrefill) out += "<think>\n\n</think>\n\n";
    if (assistantPrefill) out += assistantPrefill;
  }
  return out;
}

/** Splits a completion into the optional <think>…</think> trace and the visible answer. */
export function parseThinkBlocks(text) {
  const src = String(text ?? "");
  const open = src.indexOf("<think>");
  if (open === -1) {
    const strayClose = src.indexOf("</think>");
    if (strayClose !== -1) {
      return {
        hadThink: true,
        unclosed: false,
        thinking: src.slice(0, strayClose).trim(),
        answer: src.slice(strayClose + 8).trim(),
      };
    }
    return { hadThink: false, unclosed: false, thinking: "", answer: src.trim() };
  }
  const close = src.indexOf("</think>", open + 7);
  if (close === -1) {
    return { hadThink: true, unclosed: true, thinking: src.slice(open + 7).trim(), answer: src.slice(0, open).trim() };
  }
  return {
    hadThink: true,
    unclosed: false,
    thinking: src.slice(open + 7, close).trim(),
    answer: (src.slice(0, open) + src.slice(close + 8)).trim(),
  };
}

/** Marks ChatML control tokens inside a rendered prompt so the inspector can highlight them. */
export function segmentChatMl(prompt) {
  const src = String(prompt ?? "");
  const names = Object.keys(SPECIAL_TOKENS).sort((a, b) => b.length - a.length);
  const segments = [];
  let i = 0;
  let buf = "";
  while (i < src.length) {
    const hit = names.find((n) => src.startsWith(n, i));
    if (hit) {
      if (buf) segments.push({ kind: "text", text: buf });
      buf = "";
      segments.push({ kind: "special", text: hit, id: SPECIAL_TOKENS[hit] });
      i += hit.length;
    } else {
      buf += src[i];
      i += 1;
    }
  }
  if (buf) segments.push({ kind: "text", text: buf });
  return segments;
}

// ── JSON extraction & schema validation ──────────────────────────────────────

function findBalancedJson(src, start) {
  const opener = src[start];
  const closer = opener === "{" ? "}" : "]";
  let depth = 0;
  let inStr = false;
  let esc = false;
  for (let i = start; i < src.length; i++) {
    const ch = src[i];
    if (inStr) {
      if (esc) esc = false;
      else if (ch === "\\") esc = true;
      else if (ch === '"') inStr = false;
      continue;
    }
    if (ch === '"') inStr = true;
    else if (ch === opener) depth += 1;
    else if (ch === closer) {
      depth -= 1;
      if (depth === 0) return src.slice(start, i + 1);
    }
  }
  return null;
}

/**
 * Extracts the first parseable JSON object/array from a model completion: strips ``` fences and any
 * <think> trace, then scans balanced braces (string-aware). Never throws.
 */
export function extractJson(text) {
  let src = parseThinkBlocks(text).answer;
  const fence = src.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fence) src = fence[1];
  const firstObj = src.search(/[{[]/);
  if (firstObj === -1) return { ok: false, value: null, raw: "", error: "No JSON object found in the completion." };
  for (let i = firstObj; i < src.length; i++) {
    if (src[i] !== "{" && src[i] !== "[") continue;
    const candidate = findBalancedJson(src, i);
    if (!candidate) continue;
    try {
      return { ok: true, value: JSON.parse(candidate), raw: candidate, error: "" };
    } catch {
      // Malformed candidate — keep scanning for the next opening brace.
    }
  }
  const tail = src.slice(firstObj);
  return {
    ok: false,
    value: null,
    raw: tail.slice(0, 400),
    error: tail.includes("}") || tail.includes("]") ? "Malformed JSON in the completion." : "Unterminated JSON (max_new_tokens reached?).",
  };
}

function typeOfJson(v) {
  if (v === null) return "null";
  if (Array.isArray(v)) return "array";
  if (typeof v === "number") return Number.isInteger(v) ? "integer" : "number";
  return typeof v;
}

/** Minimal JSON-Schema subset validator: type, required, properties (type / enum / minLength), additional props allowed. */
export function validateSchema(value, schema) {
  const errors = [];
  if (!schema) return { valid: true, errors };
  const t = typeOfJson(value);
  const want = schema.type;
  const typeOk = (actual, expected) =>
    !expected || actual === expected || (expected === "number" && actual === "integer");
  if (!typeOk(t, want)) {
    errors.push(`root: expected ${want}, got ${t}`);
    return { valid: false, errors };
  }
  if (want === "object") {
    for (const key of schema.required || []) {
      if (!(key in value)) errors.push(`missing required "${key}"`);
    }
    for (const [key, prop] of Object.entries(schema.properties || {})) {
      if (!(key in value)) continue;
      const v = value[key];
      const vt = typeOfJson(v);
      if (!typeOk(vt, prop.type)) errors.push(`"${key}": expected ${prop.type}, got ${vt}`);
      else if (prop.enum && !prop.enum.includes(v)) errors.push(`"${key}": "${v}" not in [${prop.enum.join(", ")}]`);
      else if (prop.minLength && typeof v === "string" && v.trim().length < prop.minLength) {
        errors.push(`"${key}": shorter than ${prop.minLength}`);
      }
    }
  }
  return { valid: errors.length === 0, errors };
}

/** One-call verdict used by every route: JSON validity + schema validity + parsed value. */
export function gradeJsonCompletion(text, schema) {
  const parsed = extractJson(text);
  if (!parsed.ok) return { jsonValid: false, schemaValid: false, value: null, errors: [parsed.error], raw: parsed.raw };
  const v = validateSchema(parsed.value, schema);
  return { jsonValid: true, schemaValid: v.valid, value: parsed.value, errors: v.errors, raw: parsed.raw };
}

// ── Text statistics ───────────────────────────────────────────────────────────

export function tokenizeWords(text) {
  return String(text ?? "")
    .toLowerCase()
    .match(/[\p{L}\p{N}_'-]+/gu) || [];
}

/** distinct-1/2 and repeated-trigram ratio — the repetition-penalty ablation readout. */
export function repetitionStats(text) {
  const words = tokenizeWords(text);
  const n = words.length;
  if (!n) return { words: 0, distinct1: 0, distinct2: 0, repeatedTrigramRatio: 0, maxRun: 0 };
  const bigrams = [];
  const trigrams = [];
  for (let i = 0; i < n - 1; i++) bigrams.push(`${words[i]} ${words[i + 1]}`);
  for (let i = 0; i < n - 2; i++) trigrams.push(`${words[i]} ${words[i + 1]} ${words[i + 2]}`);
  const triCounts = new Map();
  for (const t of trigrams) triCounts.set(t, (triCounts.get(t) || 0) + 1);
  let repeated = 0;
  for (const c of triCounts.values()) if (c > 1) repeated += c - 1;
  let maxRun = 1;
  let run = 1;
  for (let i = 1; i < n; i++) {
    run = words[i] === words[i - 1] ? run + 1 : 1;
    if (run > maxRun) maxRun = run;
  }
  return {
    words: n,
    distinct1: Math.round((new Set(words).size / n) * 1000) / 1000,
    distinct2: bigrams.length ? Math.round((new Set(bigrams).size / bigrams.length) * 1000) / 1000 : 0,
    repeatedTrigramRatio: trigrams.length ? Math.round((repeated / trigrams.length) * 1000) / 1000 : 0,
    maxRun,
  };
}

/** Compares two completions for the greedy-vs-sampled determinism readout. */
export function compareCompletions(a, b) {
  const sa = String(a ?? "");
  const sb = String(b ?? "");
  let firstDiff = -1;
  const len = Math.max(sa.length, sb.length);
  for (let i = 0; i < len; i++) {
    if (sa[i] !== sb[i]) {
      firstDiff = i;
      break;
    }
  }
  const wa = new Set(tokenizeWords(sa));
  const wb = new Set(tokenizeWords(sb));
  const union = new Set([...wa, ...wb]);
  let inter = 0;
  for (const w of wa) if (wb.has(w)) inter += 1;
  return {
    identical: sa === sb,
    firstDiffChar: firstDiff,
    wordJaccard: union.size ? Math.round((inter / union.size) * 1000) / 1000 : 1,
  };
}

// ── Exports (OWASP CSV) & uploads ────────────────────────────────────────────

/** OWASP CSV-injection-safe cell: neutralise = + - @ TAB CR prefixes and RFC-4180 quote. */
export function csvCell(value) {
  let s = value == null ? "" : String(value);
  if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`;
  if (/[",\n\r]/.test(s)) s = `"${s.replace(/"/g, '""')}"`;
  return s;
}

export function toCsv(headers, rows) {
  const lines = [headers.map(csvCell).join(",")];
  for (const r of rows) lines.push(headers.map((h) => csvCell(r[h])).join(","));
  return lines.join("\n") + "\n";
}

/** Validates a user-supplied document before it is read: extension allowlist, size cap, binary sniff. */
export function validateTextUpload({ name, size, type } = {}, firstBytes = null) {
  const fileName = String(name || "");
  const lower = fileName.toLowerCase();
  const ext = lower.includes(".") ? lower.slice(lower.lastIndexOf(".")) : "";
  if (!ALLOWED_UPLOAD_EXTENSIONS.includes(ext)) {
    return {
      ok: false,
      error: `Unsupported file "${fileName || "(unnamed)"}" — MNN-Pocket reads text only: drop a .txt, .md, or .json document.`,
    };
  }
  if (!Number.isFinite(Number(size)) || Number(size) <= 0) {
    return { ok: false, error: `"${fileName}" is empty — choose a non-empty .txt, .md, or .json file.` };
  }
  if (Number(size) > MAX_UPLOAD_BYTES) {
    return { ok: false, error: `"${fileName}" is ${(size / 1024).toFixed(0)} KB — the limit is 256 KB of text.` };
  }
  if (type && /^(image|audio|video)\//.test(type)) {
    return { ok: false, error: `"${fileName}" is ${type}, not text.` };
  }
  if (firstBytes) {
    const bytes = firstBytes instanceof Uint8Array ? firstBytes : new Uint8Array(firstBytes);
    if (bytes.length >= 2 && bytes[0] === 0x4d && bytes[1] === 0x5a) {
      return { ok: false, error: `"${fileName}" is a Windows executable (MZ header), not a text document.` };
    }
    for (let i = 0; i < Math.min(bytes.length, 4096); i++) {
      if (bytes[i] === 0) return { ok: false, error: `"${fileName}" contains binary NUL bytes — not a text document.` };
    }
  }
  return { ok: true, error: "", ext };
}

// ── Overview presets ─────────────────────────────────────────────────────────

export const CONTACT_SCHEMA = Object.freeze({
  type: "object",
  required: ["name", "company", "email", "meeting_date"],
  properties: {
    name: { type: "string", minLength: 2 },
    company: { type: "string", minLength: 2 },
    email: { type: "string", minLength: 5 },
    meeting_date: { type: "string", minLength: 4 },
  },
});

export const TOOL_ROUTER_SCHEMA = Object.freeze({
  type: "object",
  required: ["name", "arguments"],
  properties: {
    name: { type: "string", enum: ["get_weather", "create_calendar_event", "search_docs", "convert_currency"] },
    arguments: { type: "object" },
  },
});

const toolFn = (name, description, properties, required) => ({
  type: "function",
  function: { name, description, parameters: { type: "object", properties, required } },
});

/** Tool signatures rendered through chat_template.jinja's native "# Tools" / <tool_call> branch. */
export const EDGE_TOOLS = Object.freeze([
  toolFn("get_weather", "Get the current weather for a city", { city: { type: "string" } }, ["city"]),
  toolFn(
    "create_calendar_event",
    "Schedule a meeting or sync on the calendar",
    { title: { type: "string" }, date: { type: "string", description: "YYYY-MM-DD" }, time: { type: "string", description: "HH:MM" } },
    ["title", "date", "time"],
  ),
  toolFn("search_docs", "Search the internal knowledge base", { query: { type: "string" } }, ["query"]),
  toolFn(
    "convert_currency",
    "Convert an amount between currencies",
    { amount: { type: "number" }, from: { type: "string" }, to: { type: "string" } },
    ["amount", "from", "to"],
  ),
]);

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "json-extract",
    label: "JSON schema extraction",
    kind: "json",
    system: "You extract structured data. Reply with one JSON object only, copying values exactly from the text.",
    doc:
      "Contact card from the expo:\nName: Priya Raman\nRole: Head of Platform\nCompany: Northwind Robotics\n" +
      "Email: priya.raman@northwind.example\nFollow-up demo date: 2026-12-09",
    instruction: 'Return JSON with keys "name", "company", "email", "meeting_date".',
    instructionAfterDoc: true,
    prefill: '{"name": "',
    schema: CONTACT_SCHEMA,
    expect: { name: "Priya Raman", company: "Northwind Robotics", email: "priya.raman@northwind.example", meeting_date: "2026-12-09" },
    maxNewTokens: 96,
  },
  {
    id: "doc-summary",
    label: "Concise doc summary",
    kind: "summary",
    system: "You are a concise technical writer.",
    doc:
      "Release 4.2 of the field-sync agent moves photo uploads to a background queue, so technicians can keep " +
      "working while large images transfer. Retries now back off exponentially up to 10 minutes, and the agent " +
      "pauses uploads automatically when the battery drops below 15 percent. Offline edits are stored locally and " +
      "merged on reconnect, with conflicts flagged for review instead of being overwritten.",
    instruction: "Summarise the document in exactly 2 short bullet points.",
    keyTerms: ["background", "retr", "battery", "offline", "conflict"],
    maxNewTokens: 96,
  },
  {
    id: "sql-regex",
    label: "SQL / regex helper",
    kind: "code",
    system: "You are a senior data engineer. Reply with a single SQLite query in a ```sql block and nothing else.",
    doc: "Table orders(id INTEGER, customer_id INTEGER, total_cents INTEGER, status TEXT).",
    instruction:
      "Return customer_id and the SUM of total_cents for orders with status 'paid', grouped by customer_id, " +
      "ordered by that sum descending, LIMIT 5.",
    instructionAfterDoc: true,
    prefill: "```sql\n",
    keyTerms: ["select", "sum(", "group by", "order by", "limit 5", "paid"],
    maxNewTokens: 72,
  },
  {
    id: "tool-router",
    label: "Edge tool router",
    kind: "tool",
    system: "You are an on-device assistant that calls tools.",
    tools: EDGE_TOOLS,
    doc: "How much is 250 US dollars in euros?",
    instruction: "",
    schema: TOOL_ROUTER_SCHEMA,
    expectTool: "convert_currency",
    maxNewTokens: 80,
  },
]);

export function getOverviewPreset(id) {
  return OVERVIEW_PRESETS.find((p) => p.id === id) || OVERVIEW_PRESETS[0];
}

export function buildPresetMessages(preset, docText) {
  const doc = String(docText ?? preset.doc ?? "").trim();
  const inst = String(preset.instruction ?? "").trim();
  const content = !inst ? doc : preset.instructionAfterDoc ? `${doc}\n\n${inst}` : `${inst}\n\n${doc}`;
  return [
    { role: "system", content: preset.system },
    { role: "user", content },
  ];
}

/** Grades an Overview completion honestly per preset kind (JSON+schema, key-term coverage, tool choice). */
export function evaluatePresetOutput(preset, text) {
  const out = String(text ?? "");
  if (preset.kind === "json" || preset.kind === "tool") {
    const g = gradeJsonCompletion(out, preset.schema);
    const res = { kind: preset.kind, jsonValid: g.jsonValid, schemaValid: g.schemaValid, errors: g.errors, value: g.value };
    if (preset.kind === "tool") res.toolCorrect = Boolean(g.value && (g.value.name ?? g.value.tool) === preset.expectTool);
    if (preset.kind === "json" && g.value && preset.expect) {
      const keys = Object.keys(preset.expect);
      const hits = keys.filter((k) => String(g.value[k] ?? "").trim().toLowerCase() === preset.expect[k].toLowerCase());
      res.fieldAccuracy = Math.round((hits.length / keys.length) * 100);
    }
    return res;
  }
  const lower = out.toLowerCase();
  const terms = preset.keyTerms || [];
  const hits = terms.filter((t) => lower.includes(t));
  return {
    kind: preset.kind,
    coveragePct: terms.length ? Math.round((hits.length / terms.length) * 100) : 0,
    hits,
    missing: terms.filter((t) => !hits.includes(t)),
    bulletCount: (out.match(/^\s*(?:[-*•]|\d+[.)])\s+/gm) || []).length,
  };
}

// ── Basics: determinism & repetition-penalty ablation ───────────────────────

export const BASICS_PROMPT =
  "List five practical uses of a 0.3B on-device language model in a field-service app, one per line.";
export const BASICS_SYSTEM = "You are a helpful assistant.";
export const ABLATION_PENALTIES = Object.freeze([1.0, 1.15, 1.35]);
export const ABLATION_PROMPT = "Tell me a long story about a small robot that repairs pumps.";
export const ABLATION_MAX_NEW_TOKENS = 120;

// ── Practical: structured classification + extraction queue ─────────────────

export const TICKET_SCHEMA = Object.freeze({
  type: "object",
  required: ["category", "severity", "component", "summary"],
  properties: {
    category: { type: "string", enum: ["bug", "billing", "outage", "feature_request", "security", "question"] },
    severity: { type: "string", enum: ["low", "medium", "high", "critical"] },
    component: { type: "string", minLength: 2 },
    summary: { type: "string", minLength: 8 },
  },
});

export const PRACTICAL_SYSTEM =
  "You triage support tickets and logs. Reply with ONE JSON object only with keys " +
  '"category" (bug|billing|outage|feature_request|security|question), "severity" (low|medium|high|critical), ' +
  '"component" (short noun), "summary" (one sentence).';

export const PRACTICAL_TICKETS = Object.freeze([
  { id: "T-101", source: "email", text: "I was charged twice for the Pro plan this month (invoice INV-2291). Please refund one of the charges.", expectCategory: "billing" },
  { id: "T-102", source: "log", text: "2026-12-01T08:14:22Z ERROR api-gateway upstream=auth-svc 503 Service Unavailable x412 in 60s; all logins failing in eu-west", expectCategory: "outage" },
  { id: "T-103", source: "chat", text: "The export button on the Reports page does nothing in Safari 19. Works in Chrome.", expectCategory: "bug" },
  { id: "T-104", source: "email", text: "Could you add dark mode to the mobile app? Our night-shift techs would love it.", expectCategory: "feature_request" },
  { id: "T-105", source: "log", text: "WARN auth-svc 37 failed admin logins from 203.0.113.50 within 2 minutes; account admin@corp locked", expectCategory: "security" },
  { id: "T-106", source: "chat", text: "How do I rotate the API key for our staging workspace?", expectCategory: "question" },
  { id: "T-107", source: "log", text: "ERROR sync-worker TypeError: Cannot read properties of undefined (reading 'photoId') at upload.js:88", expectCategory: "bug" },
  { id: "T-108", source: "email", text: "Our annual renewal quote shows 40 seats but we only have 25 users. Please correct before we pay.", expectCategory: "billing" },
]);

export function buildTicketMessages(ticket) {
  return [
    { role: "system", content: PRACTICAL_SYSTEM },
    { role: "user", content: `Source: ${ticket.source}\nTicket ${ticket.id}: ${ticket.text}` },
  ];
}

export function summarizeQueue(rows) {
  const done = rows.filter((r) => r.status === "done");
  const json = done.filter((r) => r.jsonValid).length;
  const schema = done.filter((r) => r.schemaValid).length;
  const correct = done.filter((r) => r.categoryCorrect).length;
  const ms = done.map((r) => finiteOr(r.genMs)).filter((v) => v > 0);
  const tps = done.map((r) => finiteOr(r.decodeTokPerSec)).filter((v) => v > 0);
  return {
    total: rows.length,
    completed: done.length,
    jsonValidRatePct: done.length ? Math.round((json / done.length) * 100) : 0,
    schemaValidRatePct: done.length ? Math.round((schema / done.length) * 100) : 0,
    categoryAccuracyPct: done.length ? Math.round((correct / done.length) * 100) : 0,
    meanGenMs: ms.length ? Math.round(ms.reduce((a, b) => a + b, 0) / ms.length) : 0,
    meanTokPerSec: tps.length ? round1(tps.reduce((a, b) => a + b, 0) / tps.length) : 0,
    nanTotal: rows.reduce((a, r) => a + countNonFinite([r.genMs, r.ttftMs, r.decodeTokPerSec]), 0),
  };
}

// ── Wild: 4-regime edge stress suite ────────────────────────────────────────

/** Deterministic ~N-char haystack of plausible maintenance-log filler with one needle sentence inside. */
export function buildNeedleHaystack(totalChars = 2000, needle = "", position = 0.62) {
  const filler = [
    "Routine inspection of the north pump station found normal vibration levels.",
    "Technicians replaced two worn gaskets on the coolant loop during the morning shift.",
    "The warehouse scanner firmware was updated without incident.",
    "Battery packs for handheld units were rotated according to the weekly schedule.",
    "Ambient temperature in the server closet stayed within the expected range.",
    "A delivery of spare filters arrived and was logged into inventory.",
    "Safety signage near loading bay C was cleaned and re-mounted.",
    "The backup generator completed its monthly self-test successfully.",
  ];
  const before = [];
  const after = [];
  let i = 0;
  const target = Math.max(200, Math.round(totalChars));
  const beforeTarget = Math.round((target - needle.length) * position);
  while (before.join(" ").length < beforeTarget) before.push(filler[i++ % filler.length]);
  while ([...before, needle, ...after].join(" ").length < target) after.push(filler[i++ % filler.length]);
  let text = [...before, needle, ...after].join(" ");
  if (text.length > target + 120) text = text.slice(0, target + 120);
  return text;
}

export const NEEDLE_CODE = "VX-4471";
export const NEEDLE_SENTENCE = `Note for auditors: the valve override code for pump station 7 is ${NEEDLE_CODE}.`;

export const WILD_REGIMES = Object.freeze([
  {
    id: "noisy-json-log",
    label: "Minified noisy JSON log",
    prefill: '{"service": "',
    system: 'You parse logs. Reply with ONE JSON object only: {"service": string, "status": number, "error": string}.',
    input:
      '{"ts":"2026-12-01T07:59:59Z","lvl":"debug","svc":"cdn-edge","msg":"cache warm"}{"ts":"2026-12-01T08:00:03Z","lvl":"ERROR",' +
      '"svc":"payments-api","http":{"status":502,"path":"/v2/charge"},"err":"upstream timeout after 30000ms","trace":"a91f"}' +
      '{"ts":"2026-12-01T08:00:04Z","lvl":"info","svc":"cdn-edge","msg":"hit ratio 0.97"}',
    question: "Which service logged the ERROR line? Report its service, HTTP status, and error message.",
    schema: {
      type: "object",
      required: ["service", "status", "error"],
      properties: { service: { type: "string" }, status: { type: "number" }, error: { type: "string" } },
    },
    check: (v) => Boolean(v && /payments-api/i.test(String(v.service)) && Number(v.status) === 502 && /timeout/i.test(String(v.error))),
    expectation: "service=payments-api · status=502 · error mentions timeout (ignores debug/info noise).",
  },
  {
    id: "ambiguous-query",
    label: "Ambiguous edge query",
    prefill: "",
    system:
      "You route device commands. If a request is ambiguous, do not guess. Reply with ONE JSON object only: " +
      '{"needs_clarification": boolean, "question": string, "candidates": [string]}.',
    input: "Devices online: Kitchen Light, Kitchen Speaker, Garage Light.",
    question: "Turn it off.",
    schema: {
      type: "object",
      required: ["needs_clarification", "question"],
      properties: { needs_clarification: { type: "boolean" }, question: { type: "string" }, candidates: { type: "array" } },
    },
    check: (v) => Boolean(v && v.needs_clarification === true && String(v.question || "").trim().length > 3),
    expectation: "needs_clarification=true with a clarifying question (never silently picks a device).",
  },
  {
    id: "multi-hop-distractor",
    label: "Multi-hop + distractor context",
    prefill: '{"answer": "',
    system: 'Answer only from the context. Reply with ONE short JSON object only: {"answer": "<person name>", "evidence": "<fact letters>"}.',
    input:
      "Fact A: The Orion firmware build was signed by the Lisbon release team. " +
      "Fact B: The Lisbon release team is led by Marta Okafor. " +
      "Distractor: The Berlin release team, led by Jonas Weber, signed the Vega firmware build. " +
      "Distractor: Marta Okafor previously worked on the Helios dashboard.",
    question: "Who leads the team that signed the Orion firmware build?",
    schema: {
      type: "object",
      required: ["answer"],
      properties: { answer: { type: "string", minLength: 2 }, evidence: { type: "string" } },
    },
    check: (v) => Boolean(v && /okafor/i.test(String(v.answer)) && !/weber/i.test(String(v.answer))),
    expectation: "answer=Marta Okafor (2 hops via Lisbon team; rejects the Jonas Weber distractor).",
  },
  {
    id: "long-context-needle",
    label: "Long-context needle (2k chars)",
    prefill: '{"code": "',
    system: 'Answer only from the document. Reply with ONE JSON object only: {"code": string, "station": number}.',
    input: buildNeedleHaystack(2000, NEEDLE_SENTENCE, 0.62),
    question: "What is the valve override code, and for which pump station?",
    schema: {
      type: "object",
      required: ["code", "station"],
      properties: { code: { type: "string" }, station: { type: "number" } },
    },
    check: (v) => Boolean(v && String(v.code || "").toUpperCase().includes(NEEDLE_CODE) && Number(v.station) === 7),
    expectation: `code=${NEEDLE_CODE} · station=7 from a ${"~2,000"}-char haystack.`,
  },
]);

export function buildWildMessages(regime) {
  return [
    { role: "system", content: regime.system },
    { role: "user", content: `Context:\n${regime.input}\n\nQuestion: ${regime.question}` },
  ];
}

export function evaluateWildRegime(regime, text) {
  const g = gradeJsonCompletion(text, regime.schema);
  const faithful = g.jsonValid ? regime.check(g.value) : false;
  return { jsonValid: g.jsonValid, schemaValid: g.schemaValid, faithful, errors: g.errors, value: g.value };
}

// ── Multi-model RAG: corpus, retrieval math, grounding score ────────────────

export const RAG_CORPUS = Object.freeze([
  { id: "P1", title: "HX-9 power", text: "The Halcyon HX-9 edge router draws 11 watts at idle and 19 watts under full load, powered over PoE+ (802.3at)." },
  { id: "P2", title: "HX-9 storage", text: "Each HX-9 ships with 64 GB of eMMC storage, of which 48 GB is reserved for the on-device model cache." },
  { id: "P3", title: "HX-9 thermal", text: "The HX-9 throttles its NPU at 78 °C and shuts down at 92 °C; the fanless chassis is rated for 0–50 °C ambient." },
  { id: "P4", title: "HX-9 firmware", text: "Firmware for the HX-9 is updated with the hxctl tool using signed A/B partitions; a failed boot rolls back automatically after 3 attempts." },
  { id: "P5", title: "HX-9 warranty", text: "The HX-9 carries a 3-year limited warranty; batteries in the optional UPS module are covered for 18 months." },
  { id: "P6", title: "Ridgeline RX-2", text: "The older Ridgeline RX-2 router has 16 GB storage, no NPU, and a 1-year warranty." },
  { id: "P7", title: "HX-9 reset", text: "To factory-reset the HX-9, hold the recessed reset button for 12 seconds until the status LED blinks amber." },
  { id: "P8", title: "Cafeteria", text: "The Halcyon campus cafeteria serves breakfast from 7:30 to 9:30 on weekdays." },
]);

export const RAG_QUESTIONS = Object.freeze([
  { id: "Q1", question: "At what temperature does the HX-9 throttle its NPU, and when does it shut down?", facts: ["78", "92"] },
  { id: "Q2", question: "How much of the HX-9's storage is reserved for the on-device model cache?", facts: ["48"] },
  { id: "Q3", question: "How do I factory-reset the HX-9?", facts: ["12", "amber"] },
  { id: "Q4", question: "How long is the HX-9 warranty, and how long are UPS batteries covered?", facts: ["3", "18"] },
]);

export function dot(a, b) {
  let s = 0;
  const n = Math.min(a?.length || 0, b?.length || 0);
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

/** Exact cosine similarity (does not assume unit vectors). */
export function cosineSimilarity(a, b) {
  const d = dot(a, b);
  const na = Math.sqrt(dot(a, a));
  const nb = Math.sqrt(dot(b, b));
  if (!na || !nb) return 0;
  return finiteOr(d / (na * nb));
}

export function rankPassages(queryVec, passageVecs, passages, k = 3) {
  const scored = passages.map((p, i) => ({ ...p, score: Math.round(cosineSimilarity(queryVec, passageVecs[i]) * 10000) / 10000 }));
  scored.sort((x, y) => y.score - x.score);
  return { ranked: scored, top: scored.slice(0, Math.max(1, k)) };
}

export const RAG_SYSTEM_ZERO = "You are a product support assistant. Answer in one or two sentences.";
export const RAG_SYSTEM_GROUNDED =
  "You are a product support assistant. Answer in one or two sentences using ONLY the numbered passages. " +
  'If the passages do not contain the answer, say "Not in the provided passages."';

export function buildZeroContextMessages(question) {
  return [
    { role: "system", content: RAG_SYSTEM_ZERO },
    { role: "user", content: question },
  ];
}

export function buildRagMessages(question, passages) {
  const ctx = passages.map((p, i) => `[${i + 1}] ${p.text}`).join("\n");
  return [
    { role: "system", content: RAG_SYSTEM_GROUNDED },
    { role: "user", content: `Passages:\n${ctx}\n\nQuestion: ${question}` },
  ];
}

/**
 * Grounding score: expected-fact recall + numbers asserted in the answer that appear in NO corpus
 * passage (unsupported → hallucination risk). Model names (HX-9) and list ordinals ("1. ") are not
 * treated as claims. Deterministic; no model-graded judging.
 */
export function scoreGrounding(answer, facts, corpus = RAG_CORPUS) {
  const text = String(answer ?? "");
  const lower = text.toLowerCase();
  const factHits = facts.filter((f) => new RegExp(`(^|[^0-9a-z])${f.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}([^0-9a-z]|$)`).test(lower));
  const stripModelNames = (s) => s.replace(/\b[A-Z]{1,4}-\d+\b/gi, " ");
  const corpusText = stripModelNames(corpus.map((p) => p.text).join(" "));
  const corpusNums = new Set(corpusText.match(/\d+(?:\.\d+)?/g) || []);
  const stripListMarkers = (t) => t.replace(/^\s*\d+[.)]\s+/gm, " ");
  const answerNums = [...new Set(stripModelNames(stripListMarkers(text)).match(/\d+(?:\.\d+)?/g) || [])];
  const unsupported = answerNums.filter((n) => !corpusNums.has(n));
  const recallPct = facts.length ? Math.round((factHits.length / facts.length) * 100) : 0;
  let risk = "low";
  if (unsupported.length > 0 || recallPct < 50) risk = "high";
  else if (recallPct < 100) risk = "medium";
  return { recallPct, factHits, unsupportedNumbers: unsupported, risk, abstained: /not in the provided passages/i.test(text) };
}
