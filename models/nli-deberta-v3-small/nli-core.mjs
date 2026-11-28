// Pure, deterministic domain logic and curated datasets for DeBERTa-v3-Small Zero-Shot NLI.
// Upstream model: cross-encoder/nli-deberta-v3-small (Apache-2.0)
// Browser ONNX:   Xenova/nli-deberta-v3-small (onnx/model_quantized.onnx, 172.44 MB q8 WASM)
//
// Zero DOM / browser / worker dependencies — unit-tested directly in Node.

export const UPSTREAM_MODEL_ID = "cross-encoder/nli-deberta-v3-small";
export const ONNX_MODEL_ID = "Xenova/nli-deberta-v3-small";
export const MODEL_LICENSE = "Apache-2.0";
export const MODEL_ONNX_FILE = "onnx/model_quantized.onnx";
export const MODEL_ONNX_BYTES = 172440643;
export const MODEL_SIZE_MB = 172.4;
export const DEFAULT_HYPOTHESIS_TEMPLATE = "This text is about {}.";

export const HYPOTHESIS_TEMPLATES = Object.freeze([
  {
    id: "topic",
    label: "Topic — “This text is about {}.”",
    template: "This text is about {}.",
  },
  {
    id: "sentiment",
    label: "Review sentiment — “The sentiment of this review is {}.”",
    template: "The sentiment of this review is {}.",
  },
  {
    id: "intent",
    label: "Customer intent — “The customer intent is {}.”",
    template: "The customer intent is {}.",
  },
  {
    id: "stance",
    label: "Author stance — “The author argues for {}.”",
    template: "The author argues for {}.",
  },
  {
    id: "document",
    label: "Document class — “This document belongs to {}.”",
    template: "This document belongs to {}.",
  },
]);

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "news-desk",
    title: "News Desk Dispatch",
    subtitle: "ECB rate hike · single-label topic",
    text:
      "The European Central Bank raised its benchmark deposit rate by 25 basis points to curb persistent core inflation, prompting euro-area bond yields to climb across two-year and ten-year maturities.",
    labels: ["finance", "cooking", "sports", "technology", "politics"],
    multiLabel: false,
    hypothesisTemplate: "This text is about {}.",
  },
  {
    id: "support-routing",
    title: "Support Ticket Routing",
    subtitle: "SaaS SSO + duplicate invoice · intent",
    text:
      "After our SAML certificate rotated this morning, none of our 40 engineers can sign in through Okta SSO, and our corporate card was also billed twice on invoice INV-4821.",
    labels: [
      "security and authentication",
      "billing and refunds",
      "feature request",
      "account cancellation",
      "shipping delay",
    ],
    multiLabel: true,
    hypothesisTemplate: "The customer intent is {}.",
  },
  {
    id: "policy-compliance",
    title: "Policy Compliance Clause",
    subtitle: "GDPR retention & erasure · document",
    text:
      "Personal telemetry records collected from EU residents must be pseudonymized within 24 hours and permanently purged within 30 days of a verified data-subject erasure request.",
    labels: [
      "data privacy and GDPR",
      "financial audit",
      "HR and employment",
      "intellectual property",
      "workplace safety",
    ],
    multiLabel: false,
    hypothesisTemplate: "This document belongs to {}.",
  },
  {
    id: "review-aspects",
    title: "Product Review Aspects",
    subtitle: "Headphones multi-label aspect tagger",
    text:
      "Active noise cancellation silences cabin hum remarkably well and the 38-hour battery lasted two transatlantic flights, though the clamping force feels tight after three hours.",
    labels: [
      "audio quality",
      "battery life",
      "comfort and ergonomics",
      "shipping speed",
      "warranty support",
    ],
    multiLabel: true,
    hypothesisTemplate: "This text is about {}.",
  },
]);

export const BASICS_PRESETS = Object.freeze([
  {
    id: "multi-topic-ev",
    title: "EV Battery Plant & Trade Policy",
    subtitle: "Multi-topic article (softmax vs sigmoid)",
    text:
      "A coalition of European automakers announced a 2.4 billion euro solid-state battery factory powered by offshore wind, while lawmakers debated tariff rules on imported lithium cathodes.",
    labels: [
      "automotive engineering",
      "renewable energy",
      "trade policy",
      "professional sports",
      "culinary arts",
    ],
    templates: [
      "This text is about {}.",
      "The author argues for {}.",
      "This document belongs to {}.",
    ],
  },
  {
    id: "clinical-ai",
    title: "Hospital Triage AI Audit",
    subtitle: "Medical + privacy + software overlap",
    text:
      "Radiology teams deployed an on-premise triage classifier that flags suspected pulmonary embolisms in under four seconds while keeping DICOM scans strictly inside the hospital intranet.",
    labels: [
      "healthcare diagnostics",
      "data privacy",
      "machine learning",
      "retail marketing",
      "travel hospitality",
    ],
    templates: [
      "This text is about {}.",
      "The author argues for {}.",
      "This document belongs to {}.",
    ],
  },
  {
    id: "mixed-review",
    title: "Mixed SaaS Migration Postmortem",
    subtitle: "Praise + warning (template sensitivity)",
    text:
      "Migrating our billing ledger to Postgres cut p99 checkout latency by 62 percent, yet the rollout lacked automated rollback scripts and delayed merchant payouts by four hours.",
    labels: [
      "engineering success",
      "operational risk",
      "database performance",
      "customer churn",
      "marketing campaign",
    ],
    templates: [
      "This text is about {}.",
      "The author argues for {}.",
      "This document belongs to {}.",
    ],
  },
]);

export const QUEUE_PRESETS = Object.freeze([
  {
    id: "support-queue",
    title: "SaaS Support Ticket Queue (10 rows)",
    subtitle: "Includes ground-truth tags + 1 ambiguous edge case",
    taxonomy: [
      "billing and refunds",
      "authentication and SSO",
      "service outage",
      "feature request",
      "data privacy and compliance",
    ],
    hypothesisTemplate: "The customer intent is {}.",
    defaultThreshold: 0.55,
    csv: [
      "ticket_id,text,expected_tag",
      "T-101,\"We were charged twice on invoice 9042 after downgrading from Enterprise to Pro. Please refund the duplicate charge.\",billing and refunds",
      "T-102,\"Okta SAML login returns an invalid audience URI error for every developer in our London office.\",authentication and SSO",
      "T-103,\"All webhook deliveries in eu-west-1 have been returning HTTP 503 timeouts for the past twenty minutes.\",service outage",
      "T-104,\"Could you add keyboard shortcuts and dark-mode PDF export to the quarterly analytics dashboard?\",feature request",
      "T-105,\"Under GDPR Article 17 we need written confirmation that customer record 88412 was erased from backups.\",data privacy and compliance",
      "T-106,\"Our VAT tax ID needs to appear on last month's receipt before finance can close the books.\",billing and refunds",
      "T-107,\"Hardware passkey enrollment fails in Safari 18 with a WebAuthn attestation error after password reset.\",authentication and SSO",
      "T-108,\"Production API latency spiked to 14 seconds and database read replicas stopped responding across two regions.\",service outage",
      "T-109,\"Please support scheduled Slack digests grouped by workspace owner and custom tag filter.\",feature request",
      "T-110,\"Hello there, just checking in on our earlier conversation from Tuesday about next steps.\",",
    ].join("\n"),
  },
  {
    id: "newsroom-wires",
    title: "Newsroom Wire Desk (8 rows)",
    subtitle: "Multi-beat headlines with expected desk labels",
    taxonomy: [
      "finance and markets",
      "science and space",
      "sports",
      "technology and AI",
      "climate and energy",
    ],
    hypothesisTemplate: "This text is about {}.",
    defaultThreshold: 0.55,
    csv: [
      "wire_id,text,expected_tag",
      "W-01,\"Central bank policymakers held interest rates steady as treasury yields eased after softer payroll numbers.\",finance and markets",
      "W-02,\"Astronomers confirmed water vapor signatures in the atmosphere of a temperate exoplanet orbiting a red dwarf.\",science and space",
      "W-03,\"The goalkeeper saved two stoppage-time penalties to send the underdog club into the championship final.\",sports",
      "W-04,\"Researchers released a quantized transformer model capable of running zero-shot inference inside WebAssembly.\",technology and AI",
      "W-05,\"Grid operators connected 1.8 gigawatts of utility-scale lithium-iron-phosphate batteries to curb evening peak gas burn.\",climate and energy",
      "W-06,\"Quarterly semiconductor revenue climbed 19 percent on strong datacenter accelerator demand and tighter inventory.\",finance and markets",
      "W-07,\"A reusable orbital booster completed its eighteenth landing on an autonomous ocean recovery barge.\",science and space",
      "W-08,\"Local council members scheduled a brief procedural meeting for Thursday afternoon with no agenda attached.\",",
    ].join("\n"),
  },
]);

export const NLI_DUEL_PAIRS = Object.freeze([
  {
    id: "neg-1",
    category: "Negation Flips",
    title: "Clinical Trial Negation Flip",
    expected: "contradiction",
    premise:
      "The phase-3 clinical trial found no statistically significant difference in recovery time between the new antiviral and the placebo group.",
    hypothesis:
      "The phase-3 trial proved that the new antiviral significantly shortened patient recovery time.",
    note: "Tests whether the cross-encoder tracks explicit negation ('no statistically significant difference') rather than bag-of-words overlap.",
  },
  {
    id: "neg-2",
    category: "Negation Flips",
    title: "Policy Exception Double-Check",
    expected: "entailment",
    premise:
      "Passengers carrying only a single personal backpack under 7 kilograms are never charged a cabin baggage fee.",
    hypothesis:
      "A traveler with one 5-kilogram backpack does not pay a cabin baggage fee.",
    note: "Verifies polarity preservation when negation ('never charged') aligns with a negative hypothesis ('does not pay').",
  },
  {
    id: "num-1",
    category: "Numerical Contradictions",
    title: "Budget Figure Mismatch",
    expected: "contradiction",
    premise:
      "The municipal transit authority approved 14 electric articulated buses for the northern corridor at a total cost of 18 million dollars.",
    hypothesis:
      "The transit authority purchased 40 electric buses for the northern corridor.",
    note: "Probes sensitivity to quantitative distortion (14 vs 40) when every surrounding content word matches.",
  },
  {
    id: "num-2",
    category: "Numerical Contradictions",
    title: "Consistent Arithmetic Bound",
    expected: "entailment",
    premise:
      "Three regional warehouses each hold 200 spare power inverters ready for overnight dispatch.",
    hypothesis:
      "More than 500 spare power inverters are currently stocked across the regional warehouses.",
    note: "Checks whether the model recognizes 3 x 200 = 600 entails 'more than 500'.",
  },
  {
    id: "para-1",
    category: "Paraphrases",
    title: "Lexical Paraphrase (Low Overlap)",
    expected: "entailment",
    premise:
      "Heavy freezing rain coated overhead catenary wires overnight, forcing commuter rail operators to suspend morning departures.",
    hypothesis:
      "Morning train services were halted because ice built up on the power lines.",
    note: "High semantic equivalence despite swapped vocabulary (catenary wires -> power lines, suspend -> halted).",
  },
  {
    id: "para-2",
    category: "Paraphrases",
    title: "Passive-to-Active Reformulation",
    expected: "entailment",
    premise:
      "The open-source cryptography library was audited by three independent security researchers before the v2.0 release.",
    hypothesis:
      "Independent security researchers reviewed the cryptography library ahead of its v2.0 launch.",
    note: "Confirms invariance to voice restructuring (passive -> active).",
  },
  {
    id: "swap-1",
    category: "Subtle Swaps & Neutral",
    title: "Subject-Object Acquisition Swap",
    expected: "contradiction",
    premise:
      "Nordic Wind Systems acquired Atlas Grid Analytics in an all-cash transaction valued at 410 million euros.",
    hypothesis:
      "Atlas Grid Analytics acquired Nordic Wind Systems for 410 million euros.",
    note: "Classic cross-encoder acid test: identical tokens, inverted buyer/seller roles -> must predict contradiction.",
  },
  {
    id: "neut-1",
    category: "Subtle Swaps & Neutral",
    title: "Unstated Motive (Neutral Extrapolation)",
    expected: "neutral",
    premise:
      "The lead violinist left the symphony orchestra at the end of the autumn concert season after twelve years.",
    hypothesis:
      "The violinist resigned because of a salary dispute with the orchestra board.",
    note: "The premise neither confirms nor denies a salary dispute — an honest NLI model must stay neutral instead of hallucinating contradiction or entailment.",
  },
]);

export const LARGE_TAXONOMY_24 = Object.freeze([
  { id: "monetary-policy", label: "central bank monetary policy", group: "Finance" },
  { id: "inflation-macro", label: "macroeconomic inflation reports", group: "Finance" },
  { id: "mortgage-housing", label: "real estate mortgage rates", group: "Finance" },
  { id: "saas-billing", label: "enterprise SaaS billing disputes", group: "Business" },
  { id: "labor-unions", label: "labor union negotiations", group: "Business" },
  { id: "retail-returns", label: "retail e-commerce returns", group: "Business" },
  { id: "semiconductors", label: "semiconductor supply chains", group: "Tech" },
  { id: "kubernetes-cloud", label: "cloud Kubernetes infrastructure", group: "Tech" },
  { id: "cyber-zeroday", label: "cybersecurity zero-day advisories", group: "Tech" },
  { id: "oss-licensing", label: "open-source software licensing", group: "Tech" },
  { id: "smartphones", label: "consumer smartphone hardware", group: "Tech" },
  { id: "gdpr-privacy", label: "privacy and GDPR compliance", group: "Legal" },
  { id: "clinical-trials", label: "clinical drug trials", group: "Science" },
  { id: "spaceflight", label: "spaceflight and orbital launch", group: "Science" },
  { id: "wildlife-bio", label: "wildlife conservation biology", group: "Science" },
  { id: "grid-storage", label: "renewable grid energy storage", group: "Energy" },
  { id: "ev-recalls", label: "automotive EV battery recalls", group: "Mobility" },
  { id: "aviation-atc", label: "aviation and air traffic control", group: "Mobility" },
  { id: "maritime-freight", label: "maritime container logistics", group: "Mobility" },
  { id: "municipal-rail", label: "municipal transit and rail", group: "Mobility" },
  { id: "crop-drought", label: "agricultural drought and crop yield", group: "Climate" },
  { id: "sports-transfers", label: "sports transfer market", group: "Culture" },
  { id: "culinary-baking", label: "culinary fermentation and baking", group: "Culture" },
  { id: "film-streaming", label: "streaming media and film box office", group: "Culture" },
]);

export const MULTI_MODEL_CASES = Object.freeze([
  {
    id: "ecb-rates",
    label: "ECB Deposit Rate & Bond Yields",
    text:
      "The European Central Bank raised its benchmark deposit rate by 25 basis points to curb core inflation, pushing sovereign bond yields higher across euro-area desks.",
  },
  {
    id: "ev-recall",
    label: "EV Pack Thermal Recall Notice",
    text:
      "Safety regulators ordered an urgent software update and module replacement for 18,500 electric SUVs after defective cathode separators caused battery pack overheating.",
  },
  {
    id: "k8s-zeroday",
    label: "Ingress Controller CVE Advisory",
    text:
      "Security maintainers patched a critical remote code execution zero-day vulnerability in the cluster ingress controller that allowed unauthenticated attackers to dump secrets.",
  },
  {
    id: "sourdough-ferment",
    label: "Wild Yeast Sourdough Crumb",
    text:
      "Extending cold bulk fermentation to 18 hours at four degrees Celsius develops complex lactic acidity and an open blistered crust in high-hydration country loaves.",
  },
  {
    id: "drought-wheat",
    label: "Plains Winter Wheat Yield Drop",
    text:
      "Prolonged soil moisture deficits and three weeks of unseasonable heat across the central plains cut winter wheat harvest projections by 22 percent.",
  },
]);

/**
 * Numerically stable softmax over finite numbers.
 * Counts non-finite entries so callers can verify nanCount === 0.
 */
export function softmaxWithNanCount(rawLogits) {
  const arr = Array.from(rawLogits || [], Number);
  let nanCount = 0;
  for (const v of arr) {
    if (!Number.isFinite(v)) nanCount++;
  }
  if (!arr.length || nanCount > 0) {
    return {
      probs: arr.map(() => 0),
      nanCount,
    };
  }
  const max = Math.max(...arr);
  const exps = arr.map((x) => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return {
    probs: exps.map((e) => e / sum),
    nanCount: 0,
  };
}

/**
 * Dynamically normalize `config.json` `id2label` into an index-ordered array of lowercase names.
 * Never hardcodes label order (DeBERTa-v3-small uses 0:contradiction, 1:entailment, 2:neutral).
 */
export function normalizeNliClassNames(id2label) {
  if (Array.isArray(id2label) && id2label.length > 0) {
    return id2label.map((v) => String(v).trim().toLowerCase());
  }
  if (id2label && typeof id2label === "object") {
    const keys = Object.keys(id2label)
      .filter((k) => Number.isFinite(Number(k)))
      .sort((a, b) => Number(a) - Number(b));
    if (keys.length > 0) {
      return keys.map((k) => String(id2label[k]).trim().toLowerCase());
    }
  }
  return ["contradiction", "entailment", "neutral"];
}

/**
 * Compute Shannon entropy in bits for a probability distribution.
 */
export function shannonEntropyBits(probs) {
  let h = 0;
  for (const p of probs || []) {
    if (Number.isFinite(p) && p > 1e-12) {
      h -= p * Math.log2(p);
    }
  }
  return h;
}

/**
 * Dynamically map raw 3-way NLI logits using runtime `classNames` from config.json `id2label`.
 * Returns named probabilities (`entailment`, `contradiction`, `neutral`), verdict, margin, entropy, nanCount.
 */
export function extractNliTriple(logits, classNames) {
  const names = normalizeNliClassNames(classNames);
  const arr = Array.from(logits || [], Number);
  const { probs, nanCount } = softmaxWithNanCount(arr);

  const byLabel = {
    entailment: 0,
    contradiction: 0,
    neutral: 0,
  };
  const logitsByLabel = {
    entailment: 0,
    contradiction: 0,
    neutral: 0,
  };

  for (let i = 0; i < names.length; i++) {
    const key = names[i];
    const p = probs[i] ?? 0;
    const lg = arr[i] ?? 0;
    if (key.includes("entail")) {
      byLabel.entailment = p;
      logitsByLabel.entailment = lg;
    } else if (key.includes("contra")) {
      byLabel.contradiction = p;
      logitsByLabel.contradiction = lg;
    } else if (key.includes("neut")) {
      byLabel.neutral = p;
      logitsByLabel.neutral = lg;
    }
  }

  const ranked = [
    { label: "entailment", score: byLabel.entailment },
    { label: "neutral", score: byLabel.neutral },
    { label: "contradiction", score: byLabel.contradiction },
  ].sort((a, b) => b.score - a.score);

  const verdict = ranked[0].label;
  const confidence = ranked[0].score;
  const margin = ranked[0].score - ranked[1].score;
  const entropy = shannonEntropyBits(probs);

  return {
    classNames: names,
    logits: arr,
    probs,
    entailment: byLabel.entailment,
    contradiction: byLabel.contradiction,
    neutral: byLabel.neutral,
    logitsByLabel,
    verdict,
    confidence,
    margin,
    entropy,
    nanCount,
  };
}

/**
 * Parse comma- or newline-separated candidate labels, trimming whitespace and deduplicating
 * case-insensitively while preserving user display casing.
 */
export function parseCandidateLabels(raw) {
  if (Array.isArray(raw)) {
    raw = raw.join("\n");
  }
  const seen = new Set();
  const out = [];
  for (const part of String(raw ?? "").split(/[\n,]+/)) {
    const cleaned = part.trim().replace(/\s+/g, " ");
    if (!cleaned) continue;
    const key = cleaned.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(cleaned);
  }
  return out;
}

/**
 * Validate a zero-shot hypothesis template. Must include `{}` placeholder.
 */
export function validateHypothesisTemplate(template) {
  const trimmed = String(template ?? "").trim();
  if (!trimmed) {
    return {
      ok: true,
      template: DEFAULT_HYPOTHESIS_TEMPLATE,
      error: null,
    };
  }
  if (!trimmed.includes("{}")) {
    return {
      ok: false,
      template: trimmed,
      error: "Hypothesis template must contain '{}' where each candidate label is inserted.",
    };
  }
  return {
    ok: true,
    template: trimmed,
    error: null,
  };
}

/**
 * Format a hypothesis from template + candidate label.
 * Uses a callback replacement so `$&` / `$$` inside candidate labels are preserved literally.
 */
export function formatHypothesis(template, label) {
  const tpl = String(template || DEFAULT_HYPOTHESIS_TEMPLATE);
  const strLabel = String(label);
  return tpl.includes("{}") ? tpl.replace("{}", () => strLabel) : `${tpl} ${strLabel}`;
}

/**
 * Formula-injection-safe RFC 4180 CSV cell escaper.
 * Prefixes leading `=`, `+`, `-`, `@`, tab, or CR (even after leading spaces) with `'`.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\s]*[=+\-\x40\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/**
 * Parse RFC 4180 CSV, TSV, or plain line-delimited `.txt` into structured queue rows.
 * Detects delimiter automatically; if a file has no tabular header (plain `.txt`), treats
 * each non-empty line as `{ id, text, expectedTag }`.
 */
export function parseQueueInput(rawText) {
  const cleaned = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!cleaned) {
    return { rows: [], hasExpectedTag: false, format: "empty", columns: [] };
  }

  const firstLine = cleaned.split(/\r?\n/)[0] || "";
  const tabCount = (firstLine.match(/\t/g) || []).length;
  const commaCount = (firstLine.match(/,/g) || []).length;
  const isDelimited = tabCount > 0 || commaCount > 0;

  if (!isDelimited) {
    const lines = cleaned
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);
    const rows = lines.map((text, idx) => ({
      id: `R-${String(idx + 1).padStart(2, "0")}`,
      text,
      expectedTag: "",
    }));
    return { rows, hasExpectedTag: false, format: "txt", columns: ["text"] };
  }

  const delim = tabCount > commaCount ? "\t" : ",";
  const records = parseDelimitedRecords(cleaned, delim);
  if (!records.length) {
    return { rows: [], hasExpectedTag: false, format: "empty", columns: [] };
  }

  const maxCols = Math.max(1, ...records.map((r) => r.length));
  const firstRowLower = records[0].map((c) => c.trim().toLowerCase());
  const looksLikeHeader = firstRowLower.some((h) =>
    ["text", "message", "ticket", "body", "content", "headline", "input", "query", "description"].includes(h),
  ) || firstRowLower.some((h) => ["id", "ticket_id", "wire_id", "label", "expected_tag", "category"].includes(h));

  let headers;
  let dataRows;
  if (looksLikeHeader && records.length > 1) {
    headers = Array.from({ length: maxCols }, (_, idx) => (records[0][idx] || "").trim() || `col_${idx + 1}`);
    dataRows = records.slice(1);
  } else {
    headers = Array.from({ length: maxCols }, (_, idx) => `col_${idx + 1}`);
    dataRows = records;
  }

  const lowerHeaders = headers.map((h) => h.toLowerCase());
  let textCol = lowerHeaders.findIndex((h) =>
    ["text", "message", "ticket", "body", "content", "headline", "input", "query", "description"].includes(h),
  );
  if (textCol < 0) {
    // Pick the column with the longest average cell length.
    let bestCol = 0;
    let bestLen = -1;
    for (let c = 0; c < headers.length; c++) {
      const avg = dataRows.reduce((acc, r) => acc + String(r[c] ?? "").length, 0) / Math.max(1, dataRows.length);
      if (avg > bestLen) {
        bestLen = avg;
        bestCol = c;
      }
    }
    textCol = bestCol;
  }

  const idCol = lowerHeaders.findIndex((h) =>
    ["id", "ticket_id", "wire_id", "row_id", "key", "ref"].includes(h),
  );
  const expectedCol = lowerHeaders.findIndex((h) =>
    ["expected_tag", "expected", "label", "tag", "category", "ground_truth", "truth"].includes(h),
  );

  const rows = [];
  for (let i = 0; i < dataRows.length; i++) {
    const rec = dataRows[i];
    const text = String(rec[textCol] ?? "").trim();
    if (!text) continue;
    const id = idCol >= 0 && String(rec[idCol] ?? "").trim()
      ? String(rec[idCol]).trim()
      : `R-${String(rows.length + 1).padStart(2, "0")}`;
    const expectedTag = expectedCol >= 0 ? String(rec[expectedCol] ?? "").trim() : "";
    rows.push({ id, text, expectedTag });
  }

  return {
    rows,
    hasExpectedTag: rows.some((r) => Boolean(r.expectedTag)),
    format: delim === "\t" ? "tsv" : "csv",
    columns: headers,
  };
}

/**
 * Low-level RFC 4180 record parser supporting quoted fields, escaped quotes, and embedded newlines.
 */
export function parseDelimitedRecords(input, delimiter = ",") {
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    if (inQuotes) {
      if (ch === '"') {
        if (input[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"' && field.length === 0) {
      inQuotes = true;
    } else if (ch === delimiter) {
      row.push(field);
      field = "";
    } else if (ch === "\r") {
      if (input[i + 1] === "\n") i++;
      row.push(field);
      if (row.some((cell) => cell.trim() !== "")) rows.push(row);
      row = [];
      field = "";
    } else if (ch === "\n") {
      row.push(field);
      if (row.some((cell) => cell.trim() !== "")) rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  row.push(field);
  if (row.some((cell) => cell.trim() !== "")) rows.push(row);
  return rows;
}

/**
 * Route a single scored item using a confidence threshold.
 * Items below threshold route cleanly to "Needs Human Review".
 */
export function routeQueueItem(scored, threshold = 0.55) {
  const sorted = [...(scored || [])].sort((a, b) => b.score - a.score);
  const top = sorted[0] || { label: "unassigned", score: 0 };
  const runnerUp = sorted[1] || { label: "", score: 0 };
  const thr = Math.min(0.99, Math.max(0.05, Number(threshold) || 0.55));
  const needsReview = top.score < thr;
  return {
    topLabel: top.label,
    topScore: top.score,
    runnerUpLabel: runnerUp.label,
    runnerUpScore: runnerUp.score,
    margin: top.score - runnerUp.score,
    needsReview,
    routedLabel: needsReview ? "Needs Human Review" : top.label,
    threshold: thr,
  };
}

/**
 * Summarize routing distribution, human-review share, and optional ground-truth accuracy / confusion.
 */
export function summarizeRoutingDistribution(items, taxonomy, threshold = 0.55) {
  const counts = new Map();
  for (const tag of taxonomy || []) counts.set(tag, 0);
  counts.set("Needs Human Review", 0);

  let autoRouted = 0;
  let reviewCount = 0;
  let confSum = 0;
  let evaluatedTruth = 0;
  let correctTruth = 0;
  const confusion = new Map(); // `${expected}|||${predicted}` -> count

  const routedRows = (items || []).map((item) => {
    const decision = routeQueueItem(item.scored, threshold);
    counts.set(decision.routedLabel, (counts.get(decision.routedLabel) || 0) + 1);
    if (decision.needsReview) reviewCount++;
    else autoRouted++;
    confSum += decision.topScore;

    let truthMatch = null;
    if (item.expectedTag) {
      evaluatedTruth++;
      truthMatch = decision.topLabel.toLowerCase() === item.expectedTag.toLowerCase();
      if (truthMatch) correctTruth++;
      const pairKey = `${item.expectedTag}|||${decision.routedLabel}`;
      confusion.set(pairKey, (confusion.get(pairKey) || 0) + 1);
    }

    return {
      ...item,
      ...decision,
      truthMatch,
    };
  });

  const total = routedRows.length;
  const distribution = [...counts.entries()].map(([label, count]) => ({
    label,
    count,
    share: total > 0 ? count / total : 0,
    isReview: label === "Needs Human Review",
  }));

  const confusionPairs = [...confusion.entries()]
    .map(([key, count]) => {
      const [expected, routed] = key.split("|||");
      return { expected, routed, count };
    })
    .sort((a, b) => b.count - a.count);

  return {
    total,
    autoRouted,
    reviewCount,
    autoRouteRate: total > 0 ? autoRouted / total : 0,
    meanTopConfidence: total > 0 ? confSum / total : 0,
    evaluatedTruth,
    correctTruth,
    truthAccuracy: evaluatedTruth > 0 ? correctTruth / evaluatedTruth : null,
    distribution,
    confusionPairs,
    routedRows,
  };
}

/**
 * Build a formula-safe RFC 4180 CSV export from a snapshot-aligned bulk tagging run.
 */
export function buildBulkTaggerCsv(routedRows, meta = {}) {
  const headers = [
    "row_id",
    "text",
    "routed_tag",
    "needs_human_review",
    "top_label",
    "top_confidence",
    "runner_up_label",
    "runner_up_confidence",
    "expected_tag",
    "threshold",
    "hypothesis_template",
    "model_id",
  ];
  const lines = [headers.map(escapeCsvCell).join(",")];
  for (const r of routedRows || []) {
    lines.push(
      [
        r.id,
        r.text,
        r.routedLabel,
        r.needsReview ? "yes" : "no",
        r.topLabel,
        Number(r.topScore || 0).toFixed(4),
        r.runnerUpLabel || "",
        Number(r.runnerUpScore || 0).toFixed(4),
        r.expectedTag || "",
        Number(r.threshold ?? meta.threshold ?? 0.55).toFixed(2),
        meta.hypothesisTemplate || DEFAULT_HYPOTHESIS_TEMPLATE,
        meta.modelId || ONNX_MODEL_ID,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return `${lines.join("\r\n")}\r\n`;
}

/**
 * Summarize probability shifts and rank flips across multiple hypothesis templates on the same input.
 */
export function computeTemplateShiftSummary(templateRuns) {
  const runs = templateRuns || [];
  if (runs.length < 2) {
    return {
      rankFlipped: false,
      topLabels: runs.map((r) => r.scored?.[0]?.label || ""),
      maxDelta: 0,
      maxDeltaLabel: "",
      perLabelSpread: [],
    };
  }
  const labels = runs[0].scored.map((s) => s.label);
  const topLabels = runs.map((r) => r.scored?.[0]?.label || "");
  const rankFlipped = new Set(topLabels).size > 1;

  let maxDelta = 0;
  let maxDeltaLabel = "";
  const perLabelSpread = labels.map((label) => {
    const scores = runs.map((r) => {
      const hit = r.scored.find((s) => s.label === label);
      return hit ? hit.score : 0;
    });
    const min = Math.min(...scores);
    const max = Math.max(...scores);
    const delta = max - min;
    if (delta > maxDelta) {
      maxDelta = delta;
      maxDeltaLabel = label;
    }
    return { label, scores, min, max, delta };
  });

  perLabelSpread.sort((a, b) => b.delta - a.delta);

  return {
    rankFlipped,
    topLabels,
    maxDelta,
    maxDeltaLabel,
    perLabelSpread,
  };
}

/**
 * Compute robustness scorecard across NLI premise-hypothesis duel pairs.
 */
export function computeRobustnessScorecard(pairResults) {
  const items = pairResults || [];
  const byCategory = new Map();
  let passed = 0;
  let marginSum = 0;
  let totalNans = 0;

  for (const r of items) {
    const ok = String(r.verdict || "").toLowerCase() === String(r.expected || "").toLowerCase();
    if (ok) passed++;
    marginSum += Number(r.margin || 0);
    totalNans += Number(r.nanCount || 0);

    const cat = r.category || "Custom";
    if (!byCategory.has(cat)) {
      byCategory.set(cat, { category: cat, total: 0, passed: 0 });
    }
    const bucket = byCategory.get(cat);
    bucket.total++;
    if (ok) bucket.passed++;
  }

  const categories = [...byCategory.values()].map((c) => ({
    ...c,
    accuracy: c.total > 0 ? c.passed / c.total : 0,
  }));

  return {
    total: items.length,
    passed,
    accuracy: items.length > 0 ? passed / items.length : 0,
    meanMargin: items.length > 0 ? marginSum / items.length : 0,
    nanCount: totalNans,
    categories,
  };
}

/**
 * Dot-product cosine similarity for L2-normalized embedding vectors.
 */
export function dotProduct(a, b) {
  const len = Math.min(a?.length || 0, b?.length || 0);
  let sum = 0;
  for (let i = 0; i < len; i++) sum += a[i] * b[i];
  return sum;
}

/**
 * Stage 1: Rank a 24-category taxonomy by cosine similarity against a query embedding
 * and return the full ranked list + Top-K shortlist + theoretical NLI pass speedup.
 */
export function rankTaxonomyByCosine(queryEmbedding, categoryEmbeddings, taxonomy, topK = 5) {
  const k = Math.max(1, Math.min(taxonomy.length, Math.round(Number(topK) || 5)));
  const ranked = taxonomy.map((cat, idx) => ({
    ...cat,
    cosine: dotProduct(queryEmbedding, categoryEmbeddings[idx]),
  }));
  ranked.sort((a, b) => b.cosine - a.cosine);
  const withRank = ranked.map((item, idx) => ({
    ...item,
    embeddingRank: idx + 1,
    shortlisted: idx < k,
  }));
  return {
    ranked: withRank,
    shortlist: withRank.slice(0, k),
    topK: k,
    totalCategories: taxonomy.length,
    speedupFactor: taxonomy.length / k,
  };
}

/**
 * Compare Stage 1 MiniLM cosine rank against Stage 2 DeBERTa-v3 NLI entailment rank
 * on the shortlisted candidates.
 */
export function compareEmbeddingVsNliRanks(shortlist, nliScored, nliTriples = []) {
  const embMap = new Map(shortlist.map((s) => [s.label, s]));
  const tripleMap = new Map(nliTriples.map((t) => [t.label, t]));

  const rows = (nliScored || []).map((item, idx) => {
    const emb = embMap.get(item.label) || { embeddingRank: idx + 1, cosine: 0, group: "" };
    const triple = tripleMap.get(item.label) || null;
    const nliRank = idx + 1;
    // Positive rankDelta means DeBERTa-v3 promoted this category over MiniLM's rank.
    const rankDelta = emb.embeddingRank - nliRank;
    return {
      label: item.label,
      group: emb.group || "",
      cosine: emb.cosine,
      embeddingRank: emb.embeddingRank,
      nliScore: item.score,
      nliRank,
      rankDelta,
      nli: triple,
    };
  });

  const top1Agreed = rows.length > 0 && rows[0].embeddingRank === 1;
  const rerankedCount = rows.filter((r) => r.rankDelta !== 0).length;

  return {
    rows,
    top1Agreed,
    rerankedCount,
    stage1TopLabel: shortlist[0]?.label || "",
    stage2TopLabel: rows[0]?.label || "",
  };
}
