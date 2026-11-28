// Pure, browser-free core utilities for GLiNER Zero-Shot NER (/models/gliner-zero-shot-ner/).
// Zero DOM / Worker / Web API dependencies so every parser, span resolver, chunker, exporter,
// co-occurrence graph builder, and aspect-sentiment aggregator is deterministically unit-testable.

/** Word tokenizer matching GLiNER's WhitespaceTokenSplitter (words/hyphenated tokens or single symbols). */
export const WORD_RE = /\w+(?:[-_]\w+)*|\S/g;

/** Default maximum word-span width from onnx-community/gliner_small-v2.1 gliner_config.json. */
export const MAX_SPAN_WIDTH = 12;

/** Custom entity schema presets spanning 5 distinct domains for Basics & schema exploration. */
export const SCHEMA_PRESETS = [
  {
    id: "medical",
    name: "Medical / Clinical",
    description: "Extract clinical entities no fixed CoNLL NER model knows: medications, dosages, and conditions.",
    labels: ["medication", "dosage", "frequency", "condition", "symptom", "procedure"],
    suggestions: ["organ", "duration", "hospital", "doctor"],
    text:
      "The 58-year-old patient was prescribed 200mg of ibuprofen twice daily for chronic rheumatoid arthritis and 10mg of lisinopril every morning for hypertension. She reported mild dizziness after an echocardiogram at Mercy General.",
  },
  {
    id: "financial",
    name: "Financial / Earnings",
    description: "Pull companies, executives, financial metrics, monetary amounts, and growth percentages.",
    labels: ["company", "person", "metric", "money", "percentage", "date"],
    suggestions: ["product", "location", "ticker", "quarter"],
    text:
      "On October 29, 2026, Meridian Cloud reported quarterly revenue of $4.82 billion, up 18.4% year over year. Chief Executive Priya Nair attributed the operating margin expansion to enterprise subscriptions in North America.",
  },
  {
    id: "legal",
    name: "Legal / Contracts",
    description: "Identify parties, roles, governing jurisdictions, deadlines, and contractual dollar caps.",
    labels: ["organization", "role", "jurisdiction", "obligation", "date", "money"],
    suggestions: ["document", "person", "duration", "clause"],
    text:
      "Under this Master Services Agreement dated March 15, 2026, Northstar Robotics grants Licensee a non-exclusive license governed by the laws of Delaware. Total liability of the Vendor shall not exceed $250,000 unless breach of confidentiality occurs.",
  },
  {
    id: "tech",
    name: "Tech / GitHub Release",
    description: "Parse software libraries, semantic versions, platforms, contributors, and new features.",
    labels: ["library", "version", "feature", "bug", "contributor", "platform"],
    suggestions: ["programming language", "license", "api", "protocol"],
    text:
      "Release v2.4.0 of FastCanvas adds WebGPU instanced rendering and streaming SVG export on macOS and Linux. Thanks to @mchen and Elena Rostova for fixing the memory leak in the WebAssembly texture decoder.",
  },
  {
    id: "reviews",
    name: "Product Reviews",
    description: "Extract consumer products, brands, features, prices, retailers, and reported defects.",
    labels: ["product", "brand", "feature", "retailer", "price", "issue"],
    suggestions: ["color", "warranty", "accessory", "day"],
    text:
      "I picked up the Sony WH-1000XM5 headphones at Best Buy for $349 last Tuesday. The active noise cancellation and 30-hour battery life are outstanding, though the carrying case zipper snags easily.",
  },
];

/** Realistic multi-paragraph document presets for the Practical Document-to-JSON Record Extractor. */
export const DOCUMENT_PRESETS = [
  {
    id: "resume",
    name: "Engineering Resume",
    description: "Multi-paragraph CV with roles, employers, skills, universities, and dates.",
    labels: ["person", "role", "company", "skill", "university", "location", "date"],
    text: [
      "Maya Lin — Principal Systems Engineer (Seattle, Washington)",
      "Experience: From March 2022 to November 2026, Maya Lin served as Staff Machine Learning Engineer at Cascade Robotics in Seattle, leading on-device Rust and WebAssembly inference pipelines using ONNX Runtime and PyTorch.",
      "Previously, she worked as Senior Backend Developer at HarborGrid Labs in Portland from June 2018 to February 2022, where she designed distributed PostgreSQL telemetry services and TypeScript developer tooling.",
      "Education & Honors: Master of Science in Computer Science from University of Washington (2018); Bachelor of Science in Electrical Engineering from Cornell University (2016). Fluent in Python, C++, Kubernetes, and WebGPU.",
    ].join("\n\n"),
  },
  {
    id: "invoice",
    name: "Commercial Invoice",
    description: "Unstructured billing summary with vendor, client, line items, amounts, and terms.",
    labels: ["company", "person", "invoice number", "product", "money", "date", "location"],
    text: [
      "INVOICE INV-2026-0841 — Issued November 12, 2026 (Due December 12, 2026)",
      "From: Summit Precision Optics Ltd., 410 Industrial Way, Austin, Texas. Billing contact: David Morales.",
      "Bill To: Beacon Medical Imaging Inc., Attn: Dr. Hannah Okafor, 88 Harbor Street, Boston, Massachusetts.",
      "Line Items: 4x SpectraLens Pro Objective ($1,250.00 each, subtotal $5,000.00); 2x Thermal Calibration Rig ($875.00 each, subtotal $1,750.00); Express Cold-Chain Freight ($240.00). Total Amount Due: $6,990.00 payable via ACH wire transfer.",
    ].join("\n\n"),
  },
  {
    id: "clinical",
    name: "Clinical Consult Note",
    description: "De-identified outpatient note with diagnoses, medications, dosages, labs, and follow-up.",
    labels: ["medication", "dosage", "frequency", "condition", "symptom", "test", "date"],
    text: [
      "Outpatient Cardiology Follow-up — Visit Date: September 18, 2026.",
      "History: Patient presents with stable atrial fibrillation and Type 2 diabetes mellitus. Reports occasional ankle edema and mild shortness of breath when climbing stairs, with no chest pain or syncope.",
      "Current Regimen: Apixaban 5mg twice daily, Metoprolol Succinate 50mg once daily, and Metformin 500mg with evening meals. Patient tolerates Atorvastatin 20mg nightly without myalgia.",
      "Plan: Ordered comprehensive metabolic panel, HbA1c blood test, and 12-lead ECG today. Continue current anticoagulation and return for follow-up consultation on December 4, 2026.",
    ].join("\n\n"),
  },
  {
    id: "support",
    name: "Enterprise Support Ticket",
    description: "Escalated incident report with customer, product, version, error codes, and platforms.",
    labels: ["company", "person", "product", "version", "error code", "platform", "date"],
    text: [
      "Ticket #SUP-49201 — Escalated October 7, 2026 by Liam Gallagher (VP of Infrastructure at FinPulse Corp).",
      "Summary: After upgrading VaultSync Enterprise from v4.11.2 to v4.12.0 on Ubuntu 24.04 LTS, replication jobs intermittently abort with ERR_TLS_HANDSHAKE_TIMEOUT and HTTP 503 during peak batch syncs.",
      "Environment: Primary cluster runs on AWS Frankfurt with Docker Engine 27.1 and Redis 7.4. Staging nodes on macOS Sequoia did not reproduce the issue.",
      "Temporary Workaround: Engineer Sofia Alvarez rolled back the edge proxy to v4.11.2 on October 8, 2026, restoring 99.98% uptime while awaiting hotfix v4.12.1.",
    ].join("\n\n"),
  },
];

/** Multi-sentence narrative presets for the Wild Live Concept-Graph & Entity Constellation. */
export const GRAPH_PRESETS = [
  {
    id: "ai-history",
    name: "Transformer & AI Milestones",
    labels: ["person", "organization", "model", "location", "year"],
    text: [
      "In 2017, Ashish Vaswani and Noam Shazeer at Google Brain published the Transformer architecture in Mountain View.",
      "In 2018, Jacob Devlin at Google introduced BERT, while Alec Radford at OpenAI released GPT in San Francisco.",
      "By 2020, OpenAI scaled GPT-3 and Microsoft partnered with OpenAI to train larger foundation models.",
      "In 2021, Microsoft Research introduced DeBERTa, whose disentangled attention later powered GLiNER.",
      "In 2023, Urchade Zaratiana released GLiNER in Paris, proving that a compact DeBERTa encoder can match huge LLMs on zero-shot entity extraction.",
    ].join(" "),
  },
  {
    id: "space-missions",
    name: "Deep Space Exploration",
    labels: ["agency", "spacecraft", "destination", "person", "year"],
    text: [
      "In 1977, NASA launched Voyager 1 and Voyager 2 to study Jupiter and Saturn.",
      "Carl Sagan championed the Golden Record aboard Voyager 1 before the spacecraft photographed Earth from beyond Neptune.",
      "In 2004, NASA and ESA collaborated on the Cassini orbiter and Huygens lander to explore Titan around Saturn.",
      "In 2021, NASA, ESA, and CSA launched the James Webb Space Telescope to observe early galaxies from Lagrange Point L2.",
      "Today, JAXA and NASA continue planning joint robotic missions to Mars and the Moon.",
    ].join(" "),
  },
  {
    id: "climate-tech",
    name: "Clean Energy & Grid Storage",
    labels: ["company", "technology", "material", "country", "year"],
    text: [
      "In 2024, Form Energy expanded iron-air battery manufacturing in the United States using abundant iron and water.",
      "Meanwhile, CATL in China scaled sodium-ion batteries to reduce reliance on lithium and cobalt.",
      "In Germany and Denmark, Siemens Energy deployed offshore wind turbines paired with green hydrogen electrolyzers.",
      "By 2026, Northvolt and Redwood Materials accelerated battery recycling across Sweden and the United States to recover nickel and lithium.",
    ].join(" "),
  },
];

/** Contrasting multi-entity review & news presets for Multi-Model Aspect-Based Entity Sentiment. */
export const SENTIMENT_PRESETS = [
  {
    id: "tech-review",
    name: "Audio Gear Review",
    labels: ["product", "brand", "feature"],
    text: [
      "The Sony WH-1000XM5 delivers extraordinary active noise cancellation on long flights.",
      "Battery life on the Sony WH-1000XM5 easily lasted an entire week of commuting, which I loved.",
      "However, the companion Headphones Connect app feels clunky and constantly drops Bluetooth multipoint.",
      "I also tried the Bose QuietComfort Ultra, whose plush ear cushions are wonderfully comfortable.",
      "Unfortunately, the Bose QuietComfort Ultra microphone sounded muffled and disappointing on every video call.",
    ].join(" "),
  },
  {
    id: "bistro-review",
    name: "Neighborhood Bistro Review",
    labels: ["dish", "person", "amenity"],
    text: [
      "The wood-fired sourdough pizza was crispy, fragrant, and honestly the best dinner I have had all year.",
      "Chef Elena crafted a velvety tiramisu that delighted everyone at our table.",
      "Sadly, the outdoor patio was unbearably loud and cramped during peak dinner service.",
      "Even worse, the valet parking team lost our keys for twenty frustrating minutes.",
      "Still, the house espresso was rich, smooth, and worth coming back for.",
    ].join(" "),
  },
  {
    id: "earnings-news",
    name: "Quarterly Tech Briefing",
    labels: ["company", "product", "location"],
    text: [
      "Meridian Cloud celebrated record enterprise adoption across London with stellar profit margins.",
      "Its flagship NovaChip accelerator received glowing reviews from AI laboratories for unmatched efficiency.",
      "By contrast, OrbitMobile struggled with severe manufacturing delays and dismal quarterly shipments.",
      "Analysts also warned that rising freight costs in Rotterdam hurt OrbitMobile margins sharply.",
    ].join(" "),
  },
  {
    id: "travel-report",
    name: "City & Airline Trip Report",
    labels: ["airline", "hotel", "place", "service"],
    text: [
      "Our direct flight on NordicAir was punctual, calm, and remarkably pleasant from boarding to touchdown.",
      "The Harbor View Hotel offered spotless rooms, helpful staff, and a gorgeous sunrise balcony.",
      "Unfortunately, Terminal B security was chaotic, painfully slow, and terribly disorganized.",
      "The Harbor Museum cafe was wildly overpriced and served stale, tasteless sandwiches.",
    ].join(" "),
  },
];

/**
 * Parse a comma-, semicolon-, or newline-delimited string (or array) of entity labels into a clean,
 * lowercase, deduplicated array preserving first-seen order.
 */
export function parseEntityLabels(input, { maxLabels = 24 } = {}) {
  const parts = Array.isArray(input)
    ? input.flatMap((item) => String(item ?? "").split(/[,;\n]+/))
    : String(input ?? "").split(/[,;\n]+/);
  const seen = new Set();
  const out = [];
  for (const raw of parts) {
    const clean = raw.replace(/\s+/g, " ").trim().toLowerCase();
    if (!clean || seen.has(clean)) continue;
    seen.add(clean);
    out.push(clean);
    if (out.length >= maxLabels) break;
  }
  return out;
}

/** Add one or more comma-separated labels to an existing label list cleanly without duplicates. */
export function addEntityLabels(existing, rawInput, opts = {}) {
  const merged = [...(Array.isArray(existing) ? existing : parseEntityLabels(existing, opts))];
  return parseEntityLabels([...merged, ...parseEntityLabels(rawInput, opts)], opts);
}

/** Remove a label (case-insensitive) from an existing label list. */
export function removeEntityLabel(existing, label) {
  const target = String(label ?? "").replace(/\s+/g, " ").trim().toLowerCase();
  return parseEntityLabels(existing).filter((item) => item !== target);
}

/**
 * Half-open character interval overlap test for [start, end) spans.
 * Adjacent spans touching at end === start share zero characters and do NOT overlap.
 */
export function hasSpanOverlap(a, b) {
  return a.start < b.end && b.start < a.end;
}

/**
 * True when two half-open spans [s1, e1) and [s2, e2) partially cross without one containing the other.
 */
export function hasCrossingOverlap(a, b) {
  if (!hasSpanOverlap(a, b)) return false;
  const aContainsB = a.start <= b.start && b.end <= a.end;
  const bContainsA = b.start <= a.start && a.end <= b.end;
  return !aContainsB && !bContainsA;
}

/**
 * Resolve raw scored GLiNER candidate spans under a confidence threshold and Flat vs Nested NER policy.
 *
 * - Flat NER (`flatNer: true`): greedy highest-score selection dropping any overlapping span.
 * - Nested NER (`flatNer: false`): keeps strictly nested/contained spans (e.g. "California" inside
 *   "University of California") while rejecting crossing partial overlaps and duplicate bounds.
 *
 * Returns a fresh array sorted deterministically by `start` asc, `end` desc (outer spans first),
 * then `score` desc.
 */
export function resolveSpans(
  candidates,
  { threshold = 0.5, flatNer = true, allowSameSpanDifferentType = false } = {},
) {
  if (!Array.isArray(candidates) || candidates.length === 0) return [];
  const thr = Number.isFinite(threshold) ? threshold : 0.5;
  const filtered = [];
  for (const c of candidates) {
    if (!c || typeof c !== "object") continue;
    const score = Number(c.score);
    const start = Number(c.start);
    const end = Number(c.end);
    if (!Number.isFinite(score) || score < thr) continue;
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) continue;
    filtered.push({
      text: String(c.text ?? ""),
      start,
      end,
      type: String(c.type ?? ""),
      score,
    });
  }

  // Deterministic descending score sort; tie-break wider span -> earlier start -> label asc.
  filtered.sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    const lenDiff = (b.end - b.start) - (a.end - a.start);
    if (lenDiff !== 0) return lenDiff;
    if (a.start !== b.start) return a.start - b.start;
    return a.type.localeCompare(b.type);
  });

  const keep = [];
  for (const cand of filtered) {
    let conflict = false;
    for (const k of keep) {
      if (!hasSpanOverlap(cand, k)) continue;
      if (flatNer) {
        conflict = true;
        break;
      }
      const sameBounds = cand.start === k.start && cand.end === k.end;
      if (sameBounds) {
        if (!allowSameSpanDifferentType || cand.type === k.type) {
          conflict = true;
          break;
        }
      } else if (hasCrossingOverlap(cand, k)) {
        conflict = true;
        break;
      }
    }
    if (!conflict) keep.push(cand);
  }

  // Mark nested spans (strictly contained inside another kept span) for UI inspection.
  keep.sort((a, b) => {
    if (a.start !== b.start) return a.start - b.start;
    if (b.end !== a.end) return b.end - a.end;
    return b.score - a.score;
  });

  return keep.map((span, idx) => {
    let nested = false;
    if (!flatNer) {
      for (let j = 0; j < keep.length; j++) {
        if (j === idx) continue;
        const other = keep[j];
        if (
          other.start <= span.start &&
          span.end <= other.end &&
          (other.start < span.start || span.end < other.end)
        ) {
          nested = true;
          break;
        }
      }
    }
    return { ...span, nested };
  });
}

/**
 * Split long text into word-aligned overlapping chunks with exact character offsets back into the
 * original document so GLiNER stays within DeBERTa-v3's optimal context window without cutting words.
 */
export function chunkTextWithOffsets(text, { maxWords = 110, overlapWords = 15 } = {}) {
  const source = String(text ?? "");
  if (!source.trim()) return [];
  const cap = Math.max(8, Math.floor(Number(maxWords) || 110));
  const overlap = Math.max(0, Math.min(Math.floor(Number(overlapWords) || 0), Math.floor(cap / 2)));

  const words = [];
  WORD_RE.lastIndex = 0;
  let m;
  while ((m = WORD_RE.exec(source)) !== null) {
    words.push({ start: m.index, end: WORD_RE.lastIndex });
  }
  if (words.length === 0) return [];
  if (words.length <= cap) {
    return [
      {
        index: 0,
        text: source,
        charStart: 0,
        charEnd: source.length,
        wordStart: 0,
        wordEnd: words.length,
        wordCount: words.length,
      },
    ];
  }

  const step = Math.max(1, cap - overlap);
  const chunks = [];
  for (let wStart = 0; wStart < words.length; wStart += step) {
    const wEnd = Math.min(words.length, wStart + cap);
    const charStart = words[wStart].start;
    const charEnd = words[wEnd - 1].end;
    chunks.push({
      index: chunks.length,
      text: source.slice(charStart, charEnd),
      charStart,
      charEnd,
      wordStart: wStart,
      wordEnd: wEnd,
      wordCount: wEnd - wStart,
    });
    if (wEnd >= words.length) break;
  }
  return chunks;
}

/**
 * Re-align per-chunk span offsets onto the full document, deduplicate identical mentions emitted
 * across overlapping chunk windows (keeping highest score), and resolve overlaps cleanly.
 */
export function mergeChunkSpans(
  chunkResults,
  { fullText = null, threshold = 0.5, flatNer = true, allowSameSpanDifferentType = false } = {},
) {
  if (!Array.isArray(chunkResults) || chunkResults.length === 0) return [];
  const dedup = new Map();
  for (const item of chunkResults) {
    if (!item || !Array.isArray(item.spans)) continue;
    const baseOffset = Number(item.charStart) || 0;
    for (const s of item.spans) {
      const start = baseOffset + Number(s.start);
      const end = baseOffset + Number(s.end);
      if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) continue;
      const text = typeof fullText === "string" ? fullText.slice(start, end) : String(s.text ?? "");
      const type = String(s.type ?? "");
      const score = Number(s.score) || 0;
      const key = `${start}:${end}:${type}`;
      const prev = dedup.get(key);
      if (!prev || score > prev.score) {
        dedup.set(key, { text, start, end, type, score });
      }
    }
  }
  return resolveSpans([...dedup.values()], { threshold, flatNer, allowSameSpanDifferentType });
}

/** Normalize an entity surface string for canonical grouping/deduplication. */
export function normalizeEntityName(text) {
  return String(text ?? "").replace(/\s+/g, " ").trim().toLowerCase();
}

/**
 * Group extracted spans into a structured schema-keyed record suitable for JSON export or field cards.
 */
export function buildStructuredRecord(spans, labels = [], meta = {}) {
  const schema = parseEntityLabels(labels);
  const safeSpans = Array.isArray(spans) ? spans : [];
  const fields = {};
  const uniqueValues = {};
  for (const label of schema) {
    fields[label] = [];
    uniqueValues[label] = [];
  }

  // Group by label and deduplicate mentions case-insensitively while tracking count & best score.
  const buckets = new Map();
  for (const s of safeSpans) {
    const label = String(s.type ?? "").toLowerCase();
    if (!fields[label]) {
      fields[label] = [];
      uniqueValues[label] = [];
    }
    const norm = normalizeEntityName(s.text);
    if (!norm) continue;
    const key = `${label}::${norm}`;
    const existing = buckets.get(key);
    if (!existing) {
      buckets.set(key, {
        label,
        text: s.text.trim(),
        score: Number(s.score) || 0,
        start: s.start,
        end: s.end,
        count: 1,
      });
    } else {
      existing.count += 1;
      if ((Number(s.score) || 0) > existing.score) {
        existing.score = Number(s.score) || 0;
        existing.text = s.text.trim();
      }
    }
  }

  for (const item of buckets.values()) {
    fields[item.label].push({
      text: item.text,
      score: Number(item.score.toFixed(4)),
      count: item.count,
      firstOffset: [item.start, item.end],
    });
  }

  for (const label of Object.keys(fields)) {
    fields[label].sort((a, b) => b.score - a.score || b.count - a.count || a.text.localeCompare(b.text));
    uniqueValues[label] = fields[label].map((item) => item.text);
  }

  return {
    schema: schema.length ? schema : Object.keys(fields),
    meta: { ...meta, totalSpans: safeSpans.length, uniqueEntities: buckets.size },
    fields,
    uniqueValues,
    spans: safeSpans.map((s) => ({
      type: s.type,
      text: s.text,
      score: Number((Number(s.score) || 0).toFixed(4)),
      start: s.start,
      end: s.end,
    })),
  };
}

/** Serialize extracted entities / structured record to formatted JSON. */
export function formatEntitiesJson(recordOrSpans, { labels = [], meta = {}, pretty = true } = {}) {
  const payload = Array.isArray(recordOrSpans)
    ? buildStructuredRecord(recordOrSpans, labels, meta)
    : recordOrSpans;
  return JSON.stringify(payload, null, pretty ? 2 : 0);
}

/** Escape a single RFC 4180 CSV cell cleanly and neutralize spreadsheet formula injection. */
export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (/^[\t\r ]*[=+\-@]|^[\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** Serialize extracted spans to RFC 4180 CSV with columns: label,text,score,start,end. */
export function formatEntitiesCsv(spans, { includeHeader = true } = {}) {
  const rows = [];
  if (includeHeader) rows.push("label,text,score,start,end");
  for (const s of Array.isArray(spans) ? spans : []) {
    rows.push(
      [
        escapeCsvCell(s.type),
        escapeCsvCell(s.text),
        escapeCsvCell((Number(s.score) || 0).toFixed(4)),
        escapeCsvCell(s.start),
        escapeCsvCell(s.end),
      ].join(","),
    );
  }
  return rows.join("\n");
}

const ABBREV_RE = /(?:^|[\s(])(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|Inc|Ltd|Corp|Co|vs|etc|e\.g|i\.e|U\.S|U\.K|No|Attn|Fig|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.$/i;

/**
 * Split text into sentences with exact character offsets [start, end) back into the original string,
 * avoiding false splits on abbreviations (Dr., Inc., U.S.) and decimal/version numbers (v2.1, $4.82).
 */
export function splitSentencesWithOffsets(text) {
  const source = String(text ?? "");
  if (!source.trim()) return [];
  const sentences = [];
  let start = 0;

  const pushSlice = (rawStart, rawEnd) => {
    let s = rawStart;
    let e = rawEnd;
    while (s < e && /\s/.test(source[s])) s++;
    while (e > s && /\s/.test(source[e - 1])) e--;
    if (e > s) {
      sentences.push({
        index: sentences.length,
        text: source.slice(s, e),
        start: s,
        end: e,
      });
    }
  };

  for (let i = 0; i < source.length; i++) {
    const ch = source[i];
    if (ch === "\n") {
      // Paragraph or hard line break ends the current sentence segment.
      pushSlice(start, i);
      start = i + 1;
      continue;
    }
    if (ch === "." || ch === "!" || ch === "?") {
      const next = source[i + 1];
      const prev = i > 0 ? source[i - 1] : "";
      // Never split inside decimal numbers or version strings like 4.82 or v2.1.0
      if (ch === "." && /\d/.test(prev) && /\d/.test(next || "")) continue;
      // Consume repeated punctuation or closing quotes/parens (e.g. '!"' or '.)')
      let end = i + 1;
      while (end < source.length && /[.!?"'”’)\]]/.test(source[end])) {
        end++;
      }
      const after = source[end];
      const atEnd = end >= source.length;
      if (!atEnd && !/\s/.test(after)) continue;
      if (ch === "." && ABBREV_RE.test(source.slice(start, i + 1))) continue;
      pushSlice(start, end);
      start = end;
      i = end - 1;
    }
  }
  pushSlice(start, source.length);
  return sentences;
}

/**
 * Build a deterministic entity co-occurrence knowledge graph from extracted spans and sentence splits.
 * Two entities share an undirected edge when they appear in the same sentence; edge weight counts
 * shared sentences. Initial coordinates are laid out deterministically in normalized [0.14, 0.86]^2.
 */
export function buildEntityGraph(text, spans, { maxNodes = 40 } = {}) {
  const sentences = splitSentencesWithOffsets(text);
  const safeSpans = Array.isArray(spans) ? spans : [];

  const nodeMap = new Map();
  const sentenceNodeIds = sentences.map(() => new Set());

  for (const s of safeSpans) {
    const norm = normalizeEntityName(s.text);
    const type = String(s.type ?? "").toLowerCase();
    if (!norm || !type) continue;
    const id = `${type}::${norm}`;
    let node = nodeMap.get(id);
    if (!node) {
      node = {
        id,
        label: s.text.trim(),
        type,
        mentions: 0,
        bestScore: 0,
        scoreSum: 0,
        sentenceIndices: new Set(),
        spans: [],
      };
      nodeMap.set(id, node);
    }
    const score = Number(s.score) || 0;
    node.mentions += 1;
    node.scoreSum += score;
    if (score >= node.bestScore) {
      node.bestScore = score;
      node.label = s.text.trim();
    }
    node.spans.push({ start: s.start, end: s.end, score, text: s.text });

    // Match span to containing/overlapping sentences.
    for (const sent of sentences) {
      if (s.start < sent.end && sent.start < s.end) {
        node.sentenceIndices.add(sent.index);
        sentenceNodeIds[sent.index].add(id);
      }
    }
  }

  // Sort nodes deterministically by mentions desc, bestScore desc, id asc; cap at maxNodes.
  const sortedNodes = [...nodeMap.values()]
    .sort((a, b) => b.mentions - a.mentions || b.bestScore - a.bestScore || a.id.localeCompare(b.id))
    .slice(0, Math.max(1, maxNodes));

  const keptIds = new Set(sortedNodes.map((n) => n.id));
  const edgeMap = new Map();

  for (let si = 0; si < sentenceNodeIds.length; si++) {
    const present = [...sentenceNodeIds[si]].filter((id) => keptIds.has(id)).sort();
    for (let i = 0; i < present.length; i++) {
      for (let j = i + 1; j < present.length; j++) {
        const key = `${present[i]}|||${present[j]}`;
        let edge = edgeMap.get(key);
        if (!edge) {
          edge = { source: present[i], target: present[j], weight: 0, sentenceIndices: [] };
          edgeMap.set(key, edge);
        }
        edge.weight += 1;
        edge.sentenceIndices.push(si);
      }
    }
  }

  const edges = [...edgeMap.values()].sort(
    (a, b) => b.weight - a.weight || a.source.localeCompare(b.source) || a.target.localeCompare(b.target),
  );

  // Compute node degrees
  const degreeMap = new Map(sortedNodes.map((n) => [n.id, 0]));
  for (const e of edges) {
    degreeMap.set(e.source, (degreeMap.get(e.source) || 0) + 1);
    degreeMap.set(e.target, (degreeMap.get(e.target) || 0) + 1);
  }

  // Deterministic circular/type-clustered initial positions in normalized [0.15, 0.85] space.
  const types = [...new Set(sortedNodes.map((n) => n.type))].sort();
  const typeIndex = new Map(types.map((t, idx) => [t, idx]));
  const total = sortedNodes.length;
  const nodes = sortedNodes.map((n, idx) => {
    const tIdx = typeIndex.get(n.type) || 0;
    const baseAngle = (2 * Math.PI * idx) / Math.max(1, total) + tIdx * 0.37;
    const radius = total === 1 ? 0 : 0.24 + 0.12 * ((idx % 3) / 2);
    return {
      id: n.id,
      label: n.label,
      type: n.type,
      mentions: n.mentions,
      bestScore: Number(n.bestScore.toFixed(4)),
      avgScore: Number((n.scoreSum / Math.max(1, n.mentions)).toFixed(4)),
      degree: degreeMap.get(n.id) || 0,
      sentenceIndices: [...n.sentenceIndices].sort((a, b) => a - b),
      spans: n.spans,
      x: Number((0.5 + radius * Math.cos(baseAngle)).toFixed(5)),
      y: Number((0.5 + radius * Math.sin(baseAngle)).toFixed(5)),
      vx: 0,
      vy: 0,
    };
  });

  return {
    nodes,
    edges,
    sentences,
    types,
  };
}

/**
 * Single deterministic Fruchterman-Reingold-inspired force step in normalized [0.08, 0.92]^2 space.
 * Returns total kinetic displacement so callers can stop animating cleanly once settled.
 */
export function stepForceLayout(
  nodes,
  edges,
  {
    repulsion = 0.0045,
    springLength = 0.2,
    springStrength = 0.06,
    centerPull = 0.015,
    damping = 0.82,
    pinnedId = null,
  } = {},
) {
  if (!Array.isArray(nodes) || nodes.length <= 1) return 0;
  const indexById = new Map(nodes.map((n, i) => [n.id, i]));
  const fx = new Float64Array(nodes.length);
  const fy = new Float64Array(nodes.length);

  // Pairwise repulsion
  for (let i = 0; i < nodes.length; i++) {
    for (let j = i + 1; j < nodes.length; j++) {
      let dx = nodes[i].x - nodes[j].x;
      let dy = nodes[i].y - nodes[j].y;
      let distSq = dx * dx + dy * dy;
      if (distSq < 1e-4) {
        dx = ((i + 1) % 3 - 1) * 0.01 + 0.004;
        dy = ((j + 1) % 3 - 1) * 0.01 - 0.004;
        distSq = dx * dx + dy * dy;
      }
      const dist = Math.sqrt(distSq);
      const force = repulsion / distSq;
      const ux = dx / dist;
      const uy = dy / dist;
      fx[i] += ux * force;
      fy[i] += uy * force;
      fx[j] -= ux * force;
      fy[j] -= uy * force;
    }
  }

  // Co-occurrence spring attraction
  for (const e of edges || []) {
    const a = indexById.get(e.source);
    const b = indexById.get(e.target);
    if (a == null || b == null) continue;
    const dx = nodes[b].x - nodes[a].x;
    const dy = nodes[b].y - nodes[a].y;
    const dist = Math.max(0.01, Math.hypot(dx, dy));
    const targetLen = Math.max(0.11, springLength / Math.sqrt(Math.max(1, e.weight || 1)));
    const force = (dist - targetLen) * springStrength * (1 + 0.25 * Math.min(4, e.weight || 1));
    const ux = dx / dist;
    const uy = dy / dist;
    fx[a] += ux * force;
    fy[a] += uy * force;
    fx[b] -= ux * force;
    fy[b] -= uy * force;
  }

  // Gentle centering + integration + soft margin clamping
  let totalMotion = 0;
  for (let i = 0; i < nodes.length; i++) {
    const n = nodes[i];
    if (n.id === pinnedId) {
      n.vx = 0;
      n.vy = 0;
      continue;
    }
    fx[i] += (0.5 - n.x) * centerPull;
    fy[i] += (0.5 - n.y) * centerPull;
    n.vx = (n.vx + fx[i]) * damping;
    n.vy = (n.vy + fy[i]) * damping;
    const stepLen = Math.hypot(n.vx, n.vy);
    const maxStep = 0.035;
    if (stepLen > maxStep) {
      n.vx = (n.vx / stepLen) * maxStep;
      n.vy = (n.vy / stepLen) * maxStep;
    }
    n.x = Math.min(0.91, Math.max(0.09, n.x + n.vx));
    n.y = Math.min(0.91, Math.max(0.09, n.y + n.vy));
    totalMotion += Math.hypot(n.vx, n.vy);
  }
  return totalMotion;
}

/**
 * Extract deduplicated per-entity sentence contexts for Stage 2 aspect-based sentiment scoring.
 * Returns { sentences, entities, uniqueSentencesToScore } so Stage 2 scores each relevant sentence once.
 */
export function extractEntityContexts(text, spans) {
  const sentences = splitSentencesWithOffsets(text);
  const safeSpans = Array.isArray(spans) ? spans : [];
  const entityMap = new Map();
  const neededSentenceSet = new Set();

  for (const s of safeSpans) {
    const norm = normalizeEntityName(s.text);
    const type = String(s.type ?? "").toLowerCase();
    if (!norm || !type) continue;
    const id = `${type}::${norm}`;
    let ent = entityMap.get(id);
    if (!ent) {
      ent = {
        id,
        label: s.text.trim(),
        type,
        mentions: 0,
        bestScore: 0,
        sentenceIndices: new Set(),
      };
      entityMap.set(id, ent);
    }
    const score = Number(s.score) || 0;
    ent.mentions += 1;
    if (score >= ent.bestScore) {
      ent.bestScore = score;
      ent.label = s.text.trim();
    }
    for (const sent of sentences) {
      if (s.start < sent.end && sent.start < s.end) {
        ent.sentenceIndices.add(sent.index);
        neededSentenceSet.add(sent.index);
      }
    }
  }

  const entities = [...entityMap.values()]
    .map((e) => ({
      id: e.id,
      label: e.label,
      type: e.type,
      mentions: e.mentions,
      bestScore: Number(e.bestScore.toFixed(4)),
      sentenceIndices: [...e.sentenceIndices].sort((a, b) => a - b),
    }))
    .sort((a, b) => b.mentions - a.mentions || b.bestScore - a.bestScore || a.id.localeCompare(b.id));

  const uniqueSentencesToScore = [...neededSentenceSet]
    .sort((a, b) => a - b)
    .map((idx) => sentences[idx])
    .filter(Boolean);

  return { sentences, entities, uniqueSentencesToScore };
}

/**
 * Combine Stage 1 entity contexts with Stage 2 DistilBERT SST-2 sentence scores into per-entity
 * sentiment scorecards. Marks an entity MIXED whenever its mentioning sentences split across
 * POSITIVE and NEGATIVE verdicts (or mean pos probability falls inside (0.40, 0.60)).
 */
export function aggregateEntitySentiments(contexts, sentenceScoresByIndex) {
  const scoreMap = sentenceScoresByIndex instanceof Map
    ? sentenceScoresByIndex
    : new Map(
      Object.entries(sentenceScoresByIndex || {}).map(([k, v]) => [Number(k), v]),
    );
  const sentenceByIdx = new Map((contexts?.sentences || []).map((s) => [s.index, s]));

  const scorecards = [];
  let positiveEntities = 0;
  let negativeEntities = 0;
  let mixedEntities = 0;

  for (const ent of contexts?.entities || []) {
    const scoredSentences = [];
    let posSum = 0;
    let positiveCount = 0;
    let negativeCount = 0;

    for (const si of ent.sentenceIndices) {
      const sc = scoreMap.get(si);
      const sentObj = sentenceByIdx.get(si);
      if (!sc || !sentObj) continue;
      const pos = Math.min(1, Math.max(0, Number(sc.pos) || 0));
      const neg = 1 - pos;
      const label = pos >= 0.5 ? "POSITIVE" : "NEGATIVE";
      posSum += pos;
      if (label === "POSITIVE") positiveCount++;
      else negativeCount++;
      scoredSentences.push({
        index: si,
        text: sentObj.text,
        pos: Number(pos.toFixed(4)),
        neg: Number(neg.toFixed(4)),
        label,
        ms: Number(sc.ms) || 0,
      });
    }

    if (scoredSentences.length === 0) continue;
    const avgPos = posSum / scoredSentences.length;
    const avgNeg = 1 - avgPos;
    let verdict;
    if (positiveCount > 0 && negativeCount > 0) verdict = "MIXED";
    else if (avgPos >= 0.6) verdict = "POSITIVE";
    else if (avgPos <= 0.4) verdict = "NEGATIVE";
    else verdict = "MIXED";

    if (verdict === "POSITIVE") positiveEntities++;
    else if (verdict === "NEGATIVE") negativeEntities++;
    else mixedEntities++;

    scorecards.push({
      id: ent.id,
      label: ent.label,
      type: ent.type,
      mentions: ent.mentions,
      bestNerScore: ent.bestScore,
      verdict,
      avgPos: Number(avgPos.toFixed(4)),
      avgNeg: Number(avgNeg.toFixed(4)),
      positiveCount,
      negativeCount,
      sentences: scoredSentences,
    });
  }

  scorecards.sort(
    (a, b) =>
      b.mentions - a.mentions ||
      Math.abs(b.avgPos - 0.5) - Math.abs(a.avgPos - 0.5) ||
      a.label.localeCompare(b.label),
  );

  return {
    scorecards,
    summary: {
      totalEntities: scorecards.length,
      totalSentencesScored: scoreMap.size,
      positiveEntities,
      negativeEntities,
      mixedEntities,
    },
  };
}

/** Format an aspect-based entity sentiment report as clean Markdown or JSON. */
export function formatSentimentReport(report, format = "md") {
  if (format === "json") {
    return JSON.stringify(report, null, 2);
  }
  const meta = report?.meta || {};
  const summary = report?.summary || {};
  const lines = [
    "# Aspect-Based Entity Sentiment Report",
    "",
    `- **Stage 1 (Zero-shot NER):** GLiNER Small v2.1 (${meta.stage1Ms ?? "–"} ms · ${meta.labels?.join(", ") || "–"})`,
    `- **Stage 2 (Sentence Sentiment):** DistilBERT SST-2 (${meta.stage2Ms ?? "–"} ms across ${summary.totalSentencesScored ?? 0} sentence(s))`,
    `- **Entities:** ${summary.totalEntities ?? 0} total (${summary.positiveEntities ?? 0} positive, ${summary.mixedEntities ?? 0} mixed, ${summary.negativeEntities ?? 0} negative)`,
    "",
  ];
  if (!report?.scorecards?.length) {
    lines.push("_No entities extracted at the current threshold._");
    return lines.join("\n");
  }
  lines.push("| Entity | Type | Verdict | Mean Positive | Mentions |");
  lines.push("| :--- | :--- | :--- | ---: | ---: |");
  for (const card of report.scorecards) {
    const safeLabel = String(card.label).replace(/[\r\n]+/g, " ").replace(/\|/g, "\\|");
    const safeType = String(card.type).replace(/[\r\n]+/g, " ").replace(/\|/g, "\\|");
    lines.push(
      `| ${safeLabel} | \`${safeType}\` | **${card.verdict}** | ${(card.avgPos * 100).toFixed(1)}% | ${card.mentions} |`,
    );
  }
  lines.push("", "## Sentence-Level Evidence", "");
  for (const card of report.scorecards) {
    lines.push(`### ${card.label} (\`${card.type}\`) — ${card.verdict}`);
    for (const s of card.sentences) {
      lines.push(`- **${s.label} (${(Math.max(s.pos, s.neg) * 100).toFixed(1)}%)**: ${s.text}`);
    }
    lines.push("");
  }
  return lines.join("\n").trimEnd();
}
