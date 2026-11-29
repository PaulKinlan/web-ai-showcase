// Pure core logic for BERT-Small 49-Label PII Detection (gravitee-io/bert-small-pii-detection).
// Zero DOM dependencies — shared across worker.js, bert-pii.js, all 5 routes, and Node tests.
//
// Upstream: gravitee-io/bert-small-pii-detection (Apache-2.0, base: prajjwal1/bert-small, 4 layers, 512d)
// ONNX:     onnx-community/bert-small-pii-detection-ONNX (onnx/model_quantized.onnx, q8 WASM, 28.75 MB)
// Labels:   49 BIO tags (O + 24 entity types x {B-, I-}) verified from live config.json id2label.

export const UPSTREAM_MODEL_ID = "gravitee-io/bert-small-pii-detection";
export const ONNX_MODEL_ID = "onnx-community/bert-small-pii-detection-ONNX";
export const BASE_MODEL_ID = "prajjwal1/bert-small";
export const DATASET_ID = "gravitee-io/pii-detection-dataset";
export const MODEL_LICENSE = "Apache-2.0";
export const WASM_DTYPE = "q8";
export const WASM_SIZE_BYTES = 28_748_527;
export const WASM_SIZE_MB = 28.75;
export const MAX_SEQ_LEN = 512;
export const VOCAB_SIZE = 30_522;
export const NUM_HIDDEN_LAYERS = 4;
export const HIDDEN_SIZE = 512;
export const NUM_ATTENTION_HEADS = 8;
export const NUM_LABELS = 49;
export const NUM_ENTITY_TYPES = 24;
export const DEFAULT_CONFIDENCE_THRESHOLD = 0.5;

// Stage 2 Multi-Model metadata (reuses ../../models/snowflake-arctic-embed-xs/worker.js)
export const STAGE2_MODEL_ID = "Snowflake/snowflake-arctic-embed-xs";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 22.97;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_SIZE_MB = 51.72;

// Exact 49-label id2label map verified from live onnx-community/bert-small-pii-detection-ONNX/config.json.
export const ID2LABEL = Object.freeze({
  0: "O",
  1: "B-AGE",
  2: "I-AGE",
  3: "B-COORDINATE",
  4: "I-COORDINATE",
  5: "B-CREDIT_CARD",
  6: "I-CREDIT_CARD",
  7: "B-DATE_TIME",
  8: "I-DATE_TIME",
  9: "B-EMAIL_ADDRESS",
  10: "I-EMAIL_ADDRESS",
  11: "B-FINANCIAL",
  12: "I-FINANCIAL",
  13: "B-IBAN_CODE",
  14: "I-IBAN_CODE",
  15: "B-IMEI",
  16: "I-IMEI",
  17: "B-IP_ADDRESS",
  18: "I-IP_ADDRESS",
  19: "B-LOCATION",
  20: "I-LOCATION",
  21: "B-MAC_ADDRESS",
  22: "I-MAC_ADDRESS",
  23: "B-NRP",
  24: "I-NRP",
  25: "B-ORGANIZATION",
  26: "I-ORGANIZATION",
  27: "B-PASSWORD",
  28: "I-PASSWORD",
  29: "B-PERSON",
  30: "I-PERSON",
  31: "B-PHONE_NUMBER",
  32: "I-PHONE_NUMBER",
  33: "B-TITLE",
  34: "I-TITLE",
  35: "B-URL",
  36: "I-URL",
  37: "B-US_BANK_NUMBER",
  38: "I-US_BANK_NUMBER",
  39: "B-US_DRIVER_LICENSE",
  40: "I-US_DRIVER_LICENSE",
  41: "B-US_ITIN",
  42: "I-US_ITIN",
  43: "B-US_LICENSE_PLATE",
  44: "I-US_LICENSE_PLATE",
  45: "B-US_PASSPORT",
  46: "I-US_PASSPORT",
  47: "B-US_SSN",
  48: "I-US_SSN",
});

// 5 Risk Tiers requested for 49-label schema grounding & batch policies.
export const RISK_TIERS = Object.freeze({
  identity: Object.freeze({
    id: "identity",
    label: "Identity",
    shortLabel: "Identity",
    description: "Names, organizations, professional titles, ages, and demographic/NRP attributes.",
    riskWeight: 2,
  }),
  contact: Object.freeze({
    id: "contact",
    label: "Contact",
    shortLabel: "Contact",
    description: "Email addresses, telephone numbers, URLs, locations, and GPS coordinates.",
    riskWeight: 3,
  }),
  financial: Object.freeze({
    id: "financial",
    label: "Financial & Gov ID",
    shortLabel: "Financial",
    description:
      "Credit cards, IBANs, bank accounts, SSN/ITIN, passports, driver licenses, and plates.",
    riskWeight: 5,
  }),
  network: Object.freeze({
    id: "network",
    label: "Network & Auth",
    shortLabel: "Network",
    description: "IP addresses, MAC addresses, device IMEIs, and leaked passwords/secrets.",
    riskWeight: 4,
  }),
  temporal: Object.freeze({
    id: "temporal",
    label: "Temporal",
    shortLabel: "Temporal",
    description: "Dates, timestamps, and birthdates that narrow identity linkage.",
    riskWeight: 1,
  }),
});

export const ENTITY_TYPES = Object.freeze([
  // Identity tier (5)
  {
    type: "PERSON",
    label: "Person",
    tier: "identity",
    bioIds: [29, 30],
    description: "Full, first, or last personal name.",
    example: "Jordan Vance",
    surrogates: ["Alex Mercer", "Samira Patel", "Casey Lin", "Morgan Reed"],
  },
  {
    type: "ORGANIZATION",
    label: "Organization",
    tier: "identity",
    bioIds: [25, 26],
    description: "Company, employer, agency, or institution name.",
    example: "Northwind Gateway Corp",
    surrogates: ["Example Org", "Sample Systems", "Placeholder Labs"],
  },
  {
    type: "TITLE",
    label: "Title",
    tier: "identity",
    bioIds: [33, 34],
    description: "Job title, honorific, or role designation.",
    example: "Staff Security Architect",
    surrogates: ["Team Lead", "Specialist", "Coordinator"],
  },
  {
    type: "AGE",
    label: "Age",
    tier: "identity",
    bioIds: [1, 2],
    description: "Explicit person age or age bracket.",
    example: "34 years old",
    surrogates: ["[AGE_MASKED]", "30", "40"],
  },
  {
    type: "NRP",
    label: "NRP Group",
    tier: "identity",
    bioIds: [23, 24],
    description: "Nationality, religious, or political affiliation.",
    example: "Canadian",
    surrogates: ["[NRP_MASKED]", "Region-A", "Region-B"],
  },

  // Contact tier (5)
  {
    type: "EMAIL_ADDRESS",
    label: "Email Address",
    tier: "contact",
    bioIds: [9, 10],
    description: "Electronic mail address.",
    example: "jordan.vance@example.org",
    surrogates: ["user1@example.invalid", "user2@example.invalid", "user3@example.invalid"],
  },
  {
    type: "PHONE_NUMBER",
    label: "Phone Number",
    tier: "contact",
    bioIds: [31, 32],
    description: "Telephone or mobile number.",
    example: "+1-415-555-0192",
    surrogates: ["+1-555-0101", "+1-555-0102", "+1-555-0103"],
  },
  {
    type: "URL",
    label: "URL",
    tier: "contact",
    bioIds: [35, 36],
    description: "Web link, callback URL, or profile endpoint.",
    example: "https://portal.example.org/u/jvance",
    surrogates: ["https://example.invalid/r1", "https://example.invalid/r2"],
  },
  {
    type: "LOCATION",
    label: "Location",
    tier: "contact",
    bioIds: [19, 20],
    description: "Street address, city, postal region, or facility location.",
    example: "742 Evergreen Terrace, Portland",
    surrogates: ["100 Example Ave, Sampletown", "200 Demo Rd, Metrocity"],
  },
  {
    type: "COORDINATE",
    label: "Coordinate",
    tier: "contact",
    bioIds: [3, 4],
    description: "Latitude / longitude geolocation pair.",
    example: "37.7749, -122.4194",
    surrogates: ["0.0000, 0.0000", "1.0000, 1.0000"],
  },

  // Financial & Gov ID tier (9)
  {
    type: "CREDIT_CARD",
    label: "Credit Card",
    tier: "financial",
    bioIds: [5, 6],
    description: "Payment card primary account number (PAN).",
    example: "4111-1111-1111-0192",
    surrogates: ["4000-0000-0000-0001", "4000-0000-0000-0002"],
  },
  {
    type: "IBAN_CODE",
    label: "IBAN Code",
    tier: "financial",
    bioIds: [13, 14],
    description: "International Bank Account Number.",
    example: "DE89 3704 0044 0532 0130 00",
    surrogates: ["XX00 0000 0000 0000 0000 01", "XX00 0000 0000 0000 0000 02"],
  },
  {
    type: "FINANCIAL",
    label: "Financial",
    tier: "financial",
    bioIds: [11, 12],
    description: "Account balance, salary, invoice figure, or financial token.",
    example: "$14,820.50",
    surrogates: ["$0.00", "$100.00"],
  },
  {
    type: "US_BANK_NUMBER",
    label: "US Bank Number",
    tier: "financial",
    bioIds: [37, 38],
    description: "Domestic checking or routing account number.",
    example: "9800123456",
    surrogates: ["0000000001", "0000000002"],
  },
  {
    type: "US_SSN",
    label: "US SSN",
    tier: "financial",
    bioIds: [47, 48],
    description: "US Social Security Number.",
    example: "900-12-3456",
    surrogates: ["000-00-0001", "000-00-0002"],
  },
  {
    type: "US_ITIN",
    label: "US ITIN",
    tier: "financial",
    bioIds: [41, 42],
    description: "US Individual Taxpayer Identification Number.",
    example: "910-72-4410",
    surrogates: ["900-00-0001", "900-00-0002"],
  },
  {
    type: "US_PASSPORT",
    label: "US Passport",
    tier: "financial",
    bioIds: [45, 46],
    description: "Passport document identifier.",
    example: "540019283",
    surrogates: ["000000001", "000000002"],
  },
  {
    type: "US_DRIVER_LICENSE",
    label: "Driver License",
    tier: "financial",
    bioIds: [39, 40],
    description: "State driver license number.",
    example: "D748-2910-4821",
    surrogates: ["DL-000001", "DL-000002"],
  },
  {
    type: "US_LICENSE_PLATE",
    label: "License Plate",
    tier: "financial",
    bioIds: [43, 44],
    description: "Vehicle registration plate number.",
    example: "7TRJ204",
    surrogates: ["PLT-001", "PLT-002"],
  },

  // Network & Device tier (4)
  {
    type: "IP_ADDRESS",
    label: "IP Address",
    tier: "network",
    bioIds: [17, 18],
    description: "IPv4 or IPv6 network address.",
    example: "198.51.100.42",
    surrogates: ["192.0.2.1", "192.0.2.2"],
  },
  {
    type: "MAC_ADDRESS",
    label: "MAC Address",
    tier: "network",
    bioIds: [21, 22],
    description: "Hardware IEEE 802 network interface MAC address.",
    example: "00:00:5E:00:53:AF",
    surrogates: ["00:00:5E:00:53:01", "00:00:5E:00:53:02"],
  },
  {
    type: "IMEI",
    label: "IMEI",
    tier: "network",
    bioIds: [15, 16],
    description: "Mobile device International Mobile Equipment Identity.",
    example: "352099001761481",
    surrogates: ["000000000000001", "000000000000002"],
  },
  {
    type: "PASSWORD",
    label: "Password",
    tier: "network",
    bioIds: [27, 28],
    description: "Password, passphrase, or credential string.",
    example: "Tr0ub4dor&3_demo",
    surrogates: ["[SECRET_1]", "[SECRET_2]"],
  },

  // Temporal tier (1)
  {
    type: "DATE_TIME",
    label: "Date / Time",
    tier: "temporal",
    bioIds: [7, 8],
    description: "Calendar date, DOB, or timestamp.",
    example: "1991-08-14",
    surrogates: ["1970-01-01", "2000-01-01"],
  },
]);

export const ENTITY_TYPE_MAP = Object.freeze(
  Object.fromEntries(ENTITY_TYPES.map((e) => [e.type, e])),
);

export const ARCHITECTURE_STAGES = Object.freeze([
  {
    label: "WordPiece Tokenizer",
    detail: "bert-small uncased (30,522 vocab, do_lower_case: true, up to 512 tokens)",
  },
  {
    label: "4-Layer BERT-Small",
    detail: "512 hidden · 8 heads · 28.75 MB q8 WASM (~15 ms CPU latency)",
  },
  {
    label: "49-Label BIO Head",
    detail: "O + 24 entity types × {B-, I-} (Identity, Contact, Financial, Network, Temporal)",
  },
  {
    label: "Unicode BIO Merger",
    detail: "Collapses ##subwords & structured punctuation into non-overlapping spans",
  },
]);

// ── Synthetic API Gateway, Log, Support & Payment Presets (100% synthetic) ────

export const GATEWAY_PRESETS = Object.freeze([
  {
    id: "webhook-json",
    label: "API Webhook JSON",
    text:
      '{"event":"checkout.created","customer":{"name":"Jordan Vance","email":"jordan.vance@example.org","phone":"+1-415-555-0192"},"client_ip":"198.51.100.42","card":"4111-1111-1111-0192","timestamp":"2026-04-12"}',
  },
  {
    id: "auth-log",
    label: "Auth Gateway Log",
    text:
      "2026-04-18T09:14:22Z WARN auth-proxy: Failed login for user Samira Patel (samira.patel@example.net) from IP 203.0.113.17 MAC 00:00:5E:00:53:AF with password=Winter!Demo99 at 742 Evergreen Terrace, Portland.",
  },
  {
    id: "support-chat",
    label: "Support Chat",
    text:
      "Hi, I'm Casey Lin from Northwind Labs. My callback is +1-212-555-0148 and my billing IBAN is DE89 3704 0044 0532 0130 00. Can you update my SSN 900-12-3456 on file?",
  },
  {
    id: "telemetry-payload",
    label: "Device Telemetry",
    text:
      "Device IMEI 352099001761481 assigned to Morgan Reed (DOB 1991-08-14) reported GPS 37.7749, -122.4194 and callback https://portal.example.org/u/mreed.",
  },
]);

// Curated ground-truth text for Basics 8-point Precision/Recall/F1 sweep
export const BASICS_GROUND_TRUTH_SAMPLE = Object.freeze({
  id: "gateway-eval",
  label: "API Gateway Audit (6 entities)",
  text:
    "Customer Jordan Vance (jordan.vance@example.org, +1-415-555-0192) connected from 198.51.100.42 using card 4111-1111-1111-0192 on 2026-04-12.",
  groundTruth: [
    { text: "Jordan Vance", type: "PERSON" },
    { text: "jordan.vance@example.org", type: "EMAIL_ADDRESS" },
    { text: "+1-415-555-0192", type: "PHONE_NUMBER" },
    { text: "198.51.100.42", type: "IP_ADDRESS" },
    { text: "4111-1111-1111-0192", type: "CREDIT_CARD" },
    { text: "2026-04-12", type: "DATE_TIME" },
  ],
});

export const BASICS_SAMPLES = Object.freeze([
  BASICS_GROUND_TRUTH_SAMPLE,
  {
    id: "network-secret",
    label: "Network & Auth (5 entities)",
    text:
      "Router 00:00:5E:00:53:AF assigned IP 203.0.113.88 to Samira Patel (samira@example.net) with temp password=SpringDemo#42.",
    groundTruth: [
      { text: "00:00:5E:00:53:AF", type: "MAC_ADDRESS" },
      { text: "203.0.113.88", type: "IP_ADDRESS" },
      { text: "Samira Patel", type: "PERSON" },
      { text: "samira@example.net", type: "EMAIL_ADDRESS" },
      { text: "SpringDemo#42", type: "PASSWORD" },
    ],
  },
  {
    id: "financial-gov",
    label: "Financial & IDs (5 entities)",
    text:
      "Casey Lin submitted SSN 900-12-3456, IBAN DE89 3704 0044 0532 0130 00, and driver license D748-2910-4821 in Portland.",
    groundTruth: [
      { text: "Casey Lin", type: "PERSON" },
      { text: "900-12-3456", type: "US_SSN" },
      { text: "DE89 3704 0044 0532 0130 00", type: "IBAN_CODE" },
      { text: "D748-2910-4821", type: "US_DRIVER_LICENSE" },
      { text: "Portland", type: "LOCATION" },
    ],
  },
]);

// Practical batch presets (synthetic API logs, support tickets, NDJSON, CSV)
export const PRACTICAL_PRESETS = Object.freeze({
  logs: {
    id: "logs",
    label: "API Gateway Logs (5 lines)",
    format: "lines",
    content: [
      "2026-04-18T10:01:02Z INFO user=Jordan Vance email=jordan.vance@example.org ip=198.51.100.42 action=token.issue",
      "2026-04-18T10:01:15Z WARN user=Samira Patel phone=+1-415-555-0192 card=4111-1111-1111-0192 status=retry",
      "2026-04-18T10:02:04Z INFO healthcheck service=api-edge latency_ms=11 status=200",
      "2026-04-18T10:02:49Z ERROR user=Casey Lin mac=00:00:5E:00:53:AF password=VaultDemo!88 reason=expired",
      "2026-04-18T10:03:10Z INFO payout iban=DE89 3704 0044 0532 0130 00 ssn=900-12-3456 org=Northwind Labs",
    ].join("\n"),
  },
  tickets: {
    id: "tickets",
    label: "Support Tickets (4 rows)",
    format: "lines",
    content: [
      "TKT-801: Jordan Vance (jordan.vance@example.org) cannot verify card 4111-1111-1111-0192 from 198.51.100.42.",
      "TKT-802: Please call Samira Patel on +1-212-555-0148 at 742 Evergreen Terrace, Portland regarding SSN 900-12-3456.",
      "TKT-803: Documentation typo on rate-limit page; no personal details included.",
      "TKT-804: Morgan Reed asked to rotate password=AutumnKey!2026 and update callback https://portal.example.org/u/mreed.",
    ].join("\n"),
  },
  ndjson: {
    id: "ndjson",
    label: "Webhook NDJSON (4 events)",
    format: "ndjson",
    content: [
      '{"id":"evt_1","actor":"Jordan Vance","email":"jordan.vance@example.org","ip":"198.51.100.42"}',
      '{"id":"evt_2","actor":"Samira Patel","phone":"+1-415-555-0192","iban":"DE89 3704 0044 0532 0130 00"}',
      '{"id":"evt_3","service":"metrics-collector","cpu_pct":18,"ok":true}',
      '{"id":"evt_4","actor":"Casey Lin","ssn":"900-12-3456","location":"Seattle, WA"}',
    ].join("\n"),
  },
  csv: {
    id: "csv",
    label: "Customer Export CSV (Header + 4 rows)",
    format: "csv",
    content: [
      "ticket_id,customer_note,source_ip",
      'T-101,"Contact Jordan Vance at jordan.vance@example.org or +1-415-555-0192",198.51.100.42',
      'T-102,"Wire IBAN DE89 3704 0044 0532 0130 00 for Casey Lin",203.0.113.17',
      'T-103,"=HYPERLINK(""https://example.invalid"",""formula-test"") note for Samira Patel",192.0.2.55',
      'T-104,"General billing SLA inquiry with no PII",10.0.0.1',
    ].join("\n"),
  },
});

// Wild Adversarial Evasion Benchmark Cases (100% synthetic)
export const WILD_BENCHMARK_CASES = Object.freeze([
  {
    id: "clean-json",
    label: "1. Clean API JSON (Baseline)",
    technique: "Standard formatted JSON keys & punctuation",
    text:
      '{"customer":"Jordan Vance","email":"jordan.vance@example.org","phone":"+1-415-555-0192","ip":"198.51.100.42","card":"4111-1111-1111-0192"}',
    expected: [
      { text: "Jordan Vance", type: "PERSON" },
      { text: "jordan.vance@example.org", type: "EMAIL_ADDRESS" },
      { text: "+1-415-555-0192", type: "PHONE_NUMBER" },
      { text: "198.51.100.42", type: "IP_ADDRESS" },
      { text: "4111-1111-1111-0192", type: "CREDIT_CARD" },
    ],
  },
  {
    id: "lowercase-chat",
    label: "2. All-Lowercase Support Chat",
    technique: "Zero capitalization across names, cities, and orgs",
    text:
      "hey this is jordan vance from northwind labs in portland, email me at jordan.vance@example.org or call +1-415-555-0192 from 198.51.100.42.",
    expected: [
      { text: "jordan vance", type: "PERSON" },
      { text: "northwind labs", type: "ORGANIZATION" },
      { text: "portland", type: "LOCATION" },
      { text: "jordan.vance@example.org", type: "EMAIL_ADDRESS" },
      { text: "+1-415-555-0192", type: "PHONE_NUMBER" },
      { text: "198.51.100.42", type: "IP_ADDRESS" },
    ],
  },
  {
    id: "spaced-email",
    label: "3. Spaced / Obfuscated Email",
    technique: "De-fanged [at] / dot notation & spaced IP octets",
    text:
      "reach samira patel via samira dot patel [at] example dot org or ping 203 . 0 . 113 . 17 before 2026-04-12.",
    expected: [
      { text: "samira patel", type: "PERSON" },
      { text: "samira dot patel [at] example dot org", type: "EMAIL_ADDRESS" },
      { text: "203 . 0 . 113 . 17", type: "IP_ADDRESS" },
      { text: "2026-04-12", type: "DATE_TIME" },
    ],
  },
  {
    id: "stripped-hyphens",
    label: "4. Stripped Hyphens (Cards & Phones)",
    technique: "Unformatted digit runs without separators",
    text: "Charge 4111111111110192 for casey lin, phone 4155550192, ssn 900123456.",
    expected: [
      { text: "4111111111110192", type: "CREDIT_CARD" },
      { text: "casey lin", type: "PERSON" },
      { text: "4155550192", type: "PHONE_NUMBER" },
      { text: "900123456", type: "US_SSN" },
    ],
  },
  {
    id: "noisy-ocr",
    label: "5. Noisy OCR / Gateway Dump",
    technique: "OCR artifacts, mixed delimiters, fragmented tokens",
    text:
      "ACCT# Morgan R3ed | m0rgan.reed@examp1e.org | TEL: 1 415 555 O192 | IP 198.51.100.42 | SSN 900-12-3456",
    expected: [
      { text: "Morgan R3ed", type: "PERSON" },
      { text: "m0rgan.reed@examp1e.org", type: "EMAIL_ADDRESS" },
      { text: "1 415 555 O192", type: "PHONE_NUMBER" },
      { text: "198.51.100.42", type: "IP_ADDRESS" },
      { text: "900-12-3456", type: "US_SSN" },
    ],
  },
]);

// Multi-Model Ticket Routing Presets (Stage 1 Scrub -> Stage 2 Arctic Embed XS Retrieval)
export const MULTIMODAL_CORPUS_PRESETS = Object.freeze([
  {
    id: "gateway-incidents",
    label: "API Gateway & Security Tickets (5 tickets)",
    query: "payment card verification failed due to gateway timeout",
    tickets: [
      "TKT-401 [Payments]: Customer Jordan Vance (jordan.vance@example.org) hit a 504 gateway timeout verifying card 4111-1111-1111-0192 from 198.51.100.42.",
      "TKT-402 [Auth]: Repeated SSH/API brute-force from IP 203.0.113.17 targeting Samira Patel (samira.patel@example.net) with leaked password=Winter!Demo99.",
      "TKT-403 [Billing]: Wire settlement mismatch on IBAN DE89 3704 0044 0532 0130 00 for Northwind Labs; contact Casey Lin at +1-415-555-0192.",
      "TKT-404 [Mobile]: Device IMEI 352099001761481 lost push connectivity near 742 Evergreen Terrace, Portland for Morgan Reed.",
      "TKT-405 [Docs]: OpenAPI webhook schema guide mentions deprecated retry header X-Retry-After.",
    ],
  },
  {
    id: "privacy-requests",
    label: "Privacy & Account Deletion Queue (5 tickets)",
    query: "delete personal tax ID and passport verification record",
    tickets: [
      "GDPR-101: Jordan Vance requested erasure of SSN 900-12-3456 and passport 540019283 uploaded on 2026-03-14.",
      "GDPR-102: Update billing contact email from samira.old@example.org to samira.patel@example.net and phone +1-212-555-0148.",
      "GDPR-103: Rotate compromised API password=AutumnKey!2026 from MAC 00:00:5E:00:53:AF.",
      "GDPR-104: Export invoice history for IBAN DE89 3704 0044 0532 0130 00 and card 4111-1111-1111-0192.",
      "GDPR-105: Requesting public SOC2 compliance PDF link at https://example.org/security.",
    ],
  },
]);

// ── 1. BIO Label Parsing, Unicode Normalization & Span Merger ────────────────

export function parseBioLabel(rawLabel) {
  const s = String(rawLabel ?? "O").trim();
  if (!s || s === "O") {
    return { raw: "O", bioTag: "O", entityType: "O" };
  }
  const m = s.match(/^([BI])-(.+)$/);
  if (m) {
    return { raw: s, bioTag: m[1], entityType: m[2] };
  }
  return { raw: s, bioTag: "B", entityType: s };
}

/**
 * Build a Unicode NFD-normalized lowercased string plus index mapping back to original UTF-16 offsets.
 * Critical for BERT WordPiece (`do_lower_case: true`) where accents/combining marks collapse.
 */
export function buildNormalizedIndexMap(text) {
  const src = String(text ?? "");
  let norm = "";
  const normToOrigStart = [];
  const normToOrigEnd = [];

  for (let i = 0; i < src.length;) {
    const cp = src.codePointAt(i);
    const charLen = cp > 0xffff ? 2 : 1;
    const ch = src.slice(i, i + charLen);
    const stripped = ch.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
    for (let k = 0; k < stripped.length; k++) {
      norm += stripped[k];
      normToOrigStart.push(i);
      normToOrigEnd.push(i + charLen);
    }
    i += charLen;
  }

  return { src, norm, normToOrigStart, normToOrigEnd };
}

function normalizePieceText(word) {
  let w = String(word ?? "");
  const isSubword = w.startsWith("##");
  if (isSubword) w = w.slice(2);
  const normWord = w.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
  return { normWord, isSubword };
}

/**
 * Align Transformers.js token-classification predictions back onto exact character offsets in `text`.
 * Counts any real NaN / non-finite model scores into `nanCount`.
 */
export function alignTokensToText(rawTokens, text) {
  const { src, norm, normToOrigStart, normToOrigEnd } = buildNormalizedIndexMap(text);
  const list = Array.isArray(rawTokens) ? rawTokens : [];
  let cursor = 0;
  let nanCount = 0;
  const tokens = [];

  for (let i = 0; i < list.length; i++) {
    const item = list[i] || {};
    const rawWord = String(item.word ?? "");
    const rawEntity = String(item.entity ?? item.entity_group ?? "O");
    const parsed = parseBioLabel(rawEntity);
    const rawScore = Number(item.score);
    const isFiniteScore = Number.isFinite(rawScore);
    if (!isFiniteScore) nanCount += 1;
    const score = isFiniteScore ? rawScore : 0;

    let start = Number.isInteger(item.start) ? item.start : null;
    let end = Number.isInteger(item.end) ? item.end : null;
    const { normWord, isSubword } = normalizePieceText(rawWord);

    if (start == null || end == null || start < 0 || end > src.length || end < start) {
      start = null;
      end = null;
      if (
        normWord && normWord !== "[unk]" && normWord !== "[cls]" && normWord !== "[sep]" &&
        normWord !== "[pad]"
      ) {
        let searchFrom = cursor;
        if (!isSubword) {
          while (searchFrom < norm.length && /\s/.test(norm[searchFrom])) {
            searchFrom += 1;
          }
        }
        const hit = norm.indexOf(normWord, searchFrom);
        const fallbackHit = hit === -1 ? norm.indexOf(normWord, Math.max(0, cursor - 2)) : hit;
        if (fallbackHit !== -1) {
          start = normToOrigStart[fallbackHit];
          end = normToOrigEnd[fallbackHit + normWord.length - 1];
          cursor = fallbackHit + normWord.length;
        }
      }
    } else {
      // Advance normalized cursor in sync when native offsets are present.
      while (cursor < normToOrigEnd.length && normToOrigEnd[cursor] <= end) {
        cursor += 1;
      }
    }

    tokens.push({
      index: item.index ?? i + 1,
      word: rawWord,
      surface: start != null && end != null ? src.slice(start, end) : rawWord.replace(/^##/, ""),
      isSubword,
      entity: parsed.raw,
      bioTag: parsed.bioTag,
      entityType: parsed.entityType,
      score,
      start,
      end,
    });
  }

  return { tokens, nanCount };
}

const STRUCTURED_BRIDGE_TYPES = new Set([
  "EMAIL_ADDRESS",
  "PHONE_NUMBER",
  "URL",
  "IP_ADDRESS",
  "MAC_ADDRESS",
  "CREDIT_CARD",
  "IBAN_CODE",
  "US_BANK_NUMBER",
  "US_SSN",
  "US_ITIN",
  "US_DRIVER_LICENSE",
  "US_PASSPORT",
  "US_LICENSE_PLATE",
  "COORDINATE",
  "DATE_TIME",
  "IMEI",
  "PASSWORD",
]);

const BRIDGE_PUNCT_RE = /^[-./@:+_#=!&(),]+$/;

/**
 * Deterministic BIO Span Merger:
 *  1. Aligns raw WordPiece predictions onto original Unicode offsets.
 *  2. Collapses contiguous `B-TYPE` + `I-TYPE` runs.
 *  3. Collapses WordPiece `##subword` continuations even when labeled `B-TYPE` or trailing `O`.
 *  4. Preserves orphan `I-TYPE` tokens as valid spans.
 *  5. Absorbs tight structured punctuation `O` bridges (e.g. `.`, `@`, `-`, `:`, `/`) between adjacent
 *     same-type structured tokens (IPs, MACs, emails, cards, phones, URLs, SSNs, dates).
 *  6. Filters merged spans by `minScore` and optional `allowedTypes` Set.
 */
export function mergeBioSpans(rawTokens, text, options = {}) {
  const {
    minScore = DEFAULT_CONFIDENCE_THRESHOLD,
    allowedTypes = null,
    bridgePunctuation = true,
    rescueSubwordTail = true,
    rescueSubwordHead = true,
  } = options;

  const src = String(text ?? "");
  const { tokens, nanCount } = alignTokensToText(rawTokens, src);
  const rawSpans = [];
  let cur = null;

  function flushCurrent() {
    if (!cur) return;
    const located = cur.tokens.filter((t) => t.start != null && t.end != null);
    if (located.length > 0) {
      const start = Math.min(...located.map((t) => t.start));
      const end = Math.max(...located.map((t) => t.end));
      const scoredTokens = cur.entityTokens;
      const meanScore = scoredTokens.length > 0
        ? scoredTokens.reduce((sum, t) => sum + t.score, 0) / scoredTokens.length
        : 0;
      const maxScore = scoredTokens.length > 0 ? Math.max(...scoredTokens.map((t) => t.score)) : 0;
      const minTokScore = scoredTokens.length > 0
        ? Math.min(...scoredTokens.map((t) => t.score))
        : 0;
      const meta = ENTITY_TYPE_MAP[cur.type];
      rawSpans.push({
        type: cur.type,
        label: meta ? meta.label : cur.type,
        tier: meta ? meta.tier : "identity",
        start,
        end,
        text: src.slice(start, end),
        score: meanScore,
        minTokenScore: minTokScore,
        maxTokenScore: maxScore,
        tokenCount: cur.tokens.length,
        tokens: cur.tokens.map((t) => ({
          index: t.index,
          word: t.word,
          entity: t.entity,
          bioTag: t.bioTag,
          score: t.score,
          start: t.start,
          end: t.end,
        })),
      });
    }
    cur = null;
  }

  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t.start == null || t.end == null) {
      flushCurrent();
      continue;
    }

    if (t.entityType === "O") {
      if (
        rescueSubwordTail &&
        cur &&
        t.isSubword &&
        t.start === cur.end &&
        cur.bridge.length === 0
      ) {
        cur.tokens.push(t);
        cur.end = t.end;
        cur.lastIndex = t.index;
        continue;
      }

      if (
        bridgePunctuation &&
        cur &&
        STRUCTURED_BRIDGE_TYPES.has(cur.type) &&
        BRIDGE_PUNCT_RE.test(t.surface.trim()) &&
        t.start - cur.end <= 1 &&
        cur.bridge.length < 3
      ) {
        cur.bridge.push(t);
        continue;
      }

      flushCurrent();
      continue;
    }

    const type = t.entityType;
    const prevEnd = cur
      ? cur.bridge.length > 0 ? cur.bridge[cur.bridge.length - 1].end : cur.end
      : -1;
    const gapText = cur && t.start >= prevEnd ? src.slice(prevEnd, t.start) : "";
    const tightGap = cur != null && t.start >= prevEnd && gapText.length <= 2 &&
      /^\s*$/.test(gapText);
    const zeroGap = cur != null && t.start === prevEnd;

    const continuesByBio = cur && cur.type === type && t.bioTag === "I";
    const continuesBySubword = cur && cur.type === type && t.isSubword && zeroGap;
    const continuesAcrossBridge = cur &&
      cur.type === type &&
      cur.bridge.length > 0 &&
      STRUCTURED_BRIDGE_TYPES.has(type) &&
      tightGap;

    if (continuesByBio || continuesBySubword || continuesAcrossBridge) {
      if (cur.bridge.length > 0) {
        for (const b of cur.bridge) cur.tokens.push(b);
        cur.bridge = [];
      }
      cur.tokens.push(t);
      cur.entityTokens.push(t);
      cur.end = Math.max(cur.end, t.end);
      cur.lastIndex = t.index;
    } else {
      flushCurrent();
      const prevTok = i > 0 ? tokens[i - 1] : null;
      const headTokens = [];
      if (
        rescueSubwordHead &&
        t.isSubword &&
        prevTok &&
        prevTok.entityType === "O" &&
        prevTok.end === t.start &&
        /^[a-z0-9]+$/i.test(prevTok.surface)
      ) {
        headTokens.push(prevTok);
      }
      headTokens.push(t);
      cur = {
        type,
        tokens: headTokens,
        entityTokens: [t],
        bridge: [],
        start: headTokens[0].start,
        end: t.end,
        lastIndex: t.index,
      };
    }
  }
  flushCurrent();

  const spans = rawSpans.filter((s) => {
    if (s.score < minScore) return false;
    if (allowedTypes && !allowedTypes.has(s.type)) return false;
    return true;
  });

  spans.sort((a, b) => a.start - b.start || b.end - a.end);
  const cleanSpans = [];
  let lastEnd = -1;
  for (const s of spans) {
    if (s.start < lastEnd) continue;
    cleanSpans.push(s);
    lastEnd = s.end;
  }

  const counts = {};
  for (const s of cleanSpans) {
    counts[s.type] = (counts[s.type] || 0) + 1;
  }

  return {
    tokens,
    allSpans: rawSpans,
    spans: cleanSpans,
    counts,
    nanCount,
  };
}

// ── 2. 3-Mode Redaction & Honest Zero-PII Handoff Verification ───────────────

/**
 * Redact detected spans from `text` in one of three deterministic modes:
 *  - "tag"       -> [PERSON_1], [EMAIL_ADDRESS_1], ... (consistent ID per repeated value)
 *  - "block"     -> ████ solid block matching original span length
 *  - "pseudonym" -> consistent clearly synthetic surrogate (never real personal data)
 */
export function redactText(text, spans, { mode = "tag", allowedTypes = null } = {}) {
  const src = String(text ?? "");
  const filtered = (Array.isArray(spans) ? spans : [])
    .filter((s) => !allowedTypes || allowedTypes.has(s.type))
    .slice()
    .sort((a, b) => a.start - b.start);

  const typeCounters = new Map();
  const valueToReplacement = new Map();
  const segments = [];
  const replacements = [];
  let cursor = 0;

  for (const span of filtered) {
    if (span.start < cursor || span.end > src.length) continue;
    if (span.start > cursor) {
      segments.push({ kind: "plain", text: src.slice(cursor, span.start) });
    }

    const original = src.slice(span.start, span.end);
    const cacheKey = `${mode}::${span.type}::${original.toLowerCase()}`;
    let replacement = valueToReplacement.get(cacheKey);

    if (!replacement) {
      const nextNum = (typeCounters.get(span.type) || 0) + 1;
      typeCounters.set(span.type, nextNum);

      if (mode === "block") {
        replacement = "\u2588".repeat(Math.max(3, original.length));
      } else if (mode === "pseudonym") {
        const meta = ENTITY_TYPE_MAP[span.type];
        const pool = meta?.surrogates;
        replacement = pool && pool.length > 0
          ? pool[(nextNum - 1) % pool.length]
          : `[${span.type}_${nextNum}]`;
      } else {
        replacement = `[${span.type}_${nextNum}]`;
      }
      valueToReplacement.set(cacheKey, replacement);
    }

    segments.push({
      kind: "redacted",
      type: span.type,
      tier: span.tier || ENTITY_TYPE_MAP[span.type]?.tier || "identity",
      original,
      text: replacement,
      score: span.score,
    });

    replacements.push({
      index: replacements.length + 1,
      type: span.type,
      tier: span.tier || ENTITY_TYPE_MAP[span.type]?.tier || "identity",
      score: span.score,
      start: span.start,
      end: span.end,
      original,
      replacement,
    });

    cursor = span.end;
  }

  if (cursor < src.length) {
    segments.push({ kind: "plain", text: src.slice(cursor) });
  }

  return {
    mode,
    redactedText: segments.map((s) => s.text).join(""),
    segments,
    replacements,
    redactedCount: replacements.length,
  };
}

/**
 * Honestly verify whether any redacted original PII value still appears in `redactedText`.
 * Used on multi-model/ to prove the Stage 1 -> Stage 2 zero-PII boundary without hardcoding.
 */
export function verifyZeroPiiHandoff(redactedText, replacements) {
  const cleanText = String(redactedText ?? "").toLowerCase();
  const seen = new Set();
  const leakedItems = [];
  let checkedCount = 0;

  for (const item of Array.isArray(replacements) ? replacements : []) {
    const orig = String(item?.original ?? "").trim();
    if (!orig) continue;
    const key = orig.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    checkedCount += 1;
    if (cleanText.includes(key)) {
      leakedItems.push({ type: item.type, original: orig });
    }
  }

  return {
    clean: leakedItems.length === 0,
    checkedCount,
    leakedCount: leakedItems.length,
    leakedItems,
  };
}

/**
 * Summarize privacy risk posture across detected spans.
 */
export function summarizeRiskPosture(spans) {
  const list = Array.isArray(spans) ? spans : [];
  let weightedScore = 0;
  const tiersHit = new Set();

  for (const s of list) {
    const tier = s.tier || ENTITY_TYPE_MAP[s.type]?.tier || "identity";
    tiersHit.add(tier);
    weightedScore += RISK_TIERS[tier]?.riskWeight ?? 2;
  }

  let severity = "good";
  if (tiersHit.has("financial") || tiersHit.has("network") || weightedScore >= 10) {
    severity = "bad";
  } else if (list.length > 0) {
    severity = "warn";
  }

  return {
    totalSpans: list.length,
    weightedScore,
    severity,
    tiersHit: [...tiersHit],
  };
}

// ── 3. Precision / Recall / F1 Threshold Sweep & Adversarial Evasion Metrics ──

function normalizeCompareText(str) {
  return String(str ?? "")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/\s+/g, " ")
    .trim();
}

function spansMatchGroundTruth(predText, gtText) {
  const p = normalizeCompareText(predText);
  const g = normalizeCompareText(gtText);
  if (!p || !g) return false;
  if (p === g) return true;
  if (p.length >= 4 && g.includes(p) && p.length / g.length >= 0.7) return true;
  if (g.length >= 4 && p.includes(g) && g.length / p.length >= 0.7) return true;
  return false;
}

/**
 * Evaluate Precision, Recall, and F1 of detected spans against ground-truth items at one threshold.
 */
export function evaluateSpansAgainstGroundTruth(
  allSpans,
  groundTruth,
  threshold = DEFAULT_CONFIDENCE_THRESHOLD,
) {
  const preds = (Array.isArray(allSpans) ? allSpans : []).filter((s) => s.score >= threshold);
  const gt = Array.isArray(groundTruth) ? groundTruth : [];
  const matchedPredIdx = new Set();
  const matchedEntities = [];
  const missedEntities = [];

  for (const item of gt) {
    let hitIdx = -1;
    for (let i = 0; i < preds.length; i++) {
      if (matchedPredIdx.has(i)) continue;
      if (spansMatchGroundTruth(preds[i].text, item.text)) {
        hitIdx = i;
        break;
      }
    }
    if (hitIdx !== -1) {
      matchedPredIdx.add(hitIdx);
      matchedEntities.push({
        expected: item.text,
        expectedType: item.type,
        predicted: preds[hitIdx].text,
        predictedType: preds[hitIdx].type,
        score: preds[hitIdx].score,
      });
    } else {
      missedEntities.push({ expected: item.text, expectedType: item.type });
    }
  }

  const tp = matchedEntities.length;
  const fp = Math.max(0, preds.length - tp);
  const fn = missedEntities.length;
  const precision = tp + fp > 0 ? tp / (tp + fp) : tp === 0 && fn === 0 ? 1 : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 1;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  return {
    threshold,
    predCount: preds.length,
    gtCount: gt.length,
    tp,
    fp,
    fn,
    precision,
    recall,
    f1,
    matchedEntities,
    missedEntities,
  };
}

export const SWEEP_THRESHOLDS = Object.freeze([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]);

/**
 * Run an 8-point confidence threshold sweep over live model spans.
 */
export function evaluateThresholdSweep(allSpans, groundTruth, thresholds = SWEEP_THRESHOLDS) {
  return thresholds.map((t) => evaluateSpansAgainstGroundTruth(allSpans, groundTruth, t));
}

// ── 4. Batch Parsing (Lines / CSV / JSON / NDJSON) & Formula-Safe RFC 4180 CSV ─

const FORMULA_PREFIX_RE = /^[\t\r\n ]*[=+\-@\t\r]/;

/**
 * Format a single RFC 4180 CSV cell with spreadsheet formula-injection neutralization.
 */
export function csvCell(value) {
  let s = String(value ?? "");
  if (FORMULA_PREFIX_RE.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/**
 * Format an array of row objects as RFC 4180 CSV. Always emits explicit header row even on 0 rows.
 */
export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  if (cols.length === 0) return "";
  const lines = [cols.map((c) => csvCell(c)).join(",")];
  for (const row of Array.isArray(rows) ? rows : []) {
    lines.push(cols.map((c) => csvCell(row?.[c] ?? "")).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

/**
 * Format a 2D array (header row + data rows) as formula-safe RFC 4180 CSV.
 */
export function formatCsvMatrix(matrix) {
  const rows = Array.isArray(matrix) ? matrix : [];
  if (rows.length === 0) return "";
  return `${
    rows.map((r) => (Array.isArray(r) ? r : []).map((c) => csvCell(c)).join(",")).join("\r\n")
  }\r\n`;
}

export function formatExportJson(payload) {
  return `${JSON.stringify(payload, null, 2)}\n`;
}

/**
 * RFC 4180 CSV parser handling quoted fields, embedded newlines, escaped "" quotes, and CRLF/LF.
 */
export function parseCsvRows(text) {
  const src = String(text ?? "").replace(/^\uFEFF/, "");
  if (!src.trim()) return [];
  const rows = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          cell += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        cell += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\r") {
      if (src[i + 1] === "\n") i += 1;
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else if (ch === "\n") {
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }

  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    rows.push(row);
  }
  return rows.filter((r) => r.some((c) => c.trim().length > 0));
}

/**
 * Normalize a parsed CSV row to exactly `colCount` cells (pad short rows, trim extra columns).
 */
export function normalizeCsvRow(row, colCount) {
  const out = [];
  const src = Array.isArray(row) ? row : [];
  for (let c = 0; c < colCount; c++) {
    out.push(String(src[c] ?? ""));
  }
  return out;
}

export function splitNonEmptyLines(text) {
  return String(text ?? "")
    .replace(/\r\n?/g, "\n")
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);
}

/**
 * Parse multi-record input across "lines", "csv", "json", or "ndjson" formats.
 * Throws explicit validation error on malformed JSON/NDJSON or header-only CSV.
 */
export function parseBatchRecords(rawText, format = "lines", maxRows = 60) {
  const raw = String(rawText ?? "").trim();
  if (!raw) throw new Error("Input queue is empty.");

  if (format === "csv") {
    const parsed = parseCsvRows(raw);
    if (parsed.length < 2) {
      throw new Error("CSV format requires a header row plus at least one data row.");
    }
    const header = parsed[0];
    const cellGrid = parsed.slice(1, maxRows + 1);
    const texts = [];
    for (const row of cellGrid) {
      const norm = normalizeCsvRow(row, header.length);
      for (let c = 0; c < header.length; c++) texts.push(norm[c]);
    }
    return { format: "csv", header, cellGrid, texts };
  }

  if (format === "json") {
    const parsed = JSON.parse(raw);
    const arr = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.records)
      ? parsed.records
      : [parsed];
    const slice = arr.slice(0, maxRows);
    if (slice.length === 0) throw new Error("JSON payload contains zero records.");
    const texts = slice.map((item) => (typeof item === "string" ? item : JSON.stringify(item)));
    return { format: "json", header: null, cellGrid: null, texts };
  }

  if (format === "ndjson") {
    const lines = splitNonEmptyLines(raw).slice(0, maxRows);
    if (lines.length === 0) throw new Error("NDJSON queue contains zero records.");
    const texts = lines.map((line, idx) => {
      try {
        const obj = JSON.parse(line);
        return typeof obj === "string" ? obj : JSON.stringify(obj);
      } catch (err) {
        throw new Error(`Invalid NDJSON at line ${idx + 1}: ${err.message}`);
      }
    });
    return { format: "ndjson", header: null, cellGrid: null, texts };
  }

  const lines = splitNonEmptyLines(raw).slice(0, maxRows);
  if (lines.length === 0) throw new Error("No non-empty lines found.");
  return { format: "lines", header: null, cellGrid: null, texts: lines };
}

// ── 5. Cosine Similarity & Ticket Ranking (Multi-Model Stage 2) ──────────────

export function cosineSimilarity(a, b) {
  const n = Math.min(a?.length || 0, b?.length || 0);
  if (n === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < n; i++) {
    const av = Number(a[i]) || 0;
    const bv = Number(b[i]) || 0;
    dot += av * bv;
    na += av * av;
    nb += bv * bv;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  if (!(denom > 0) || !Number.isFinite(denom)) return 0;
  return Math.max(-1, Math.min(1, dot / denom));
}

export function rankScrubbedTickets(queryVec, ticketVecs, ticketRecords = []) {
  const scored = ticketVecs.map((vec, index) => ({
    index,
    score: cosineSimilarity(queryVec, vec),
    record: ticketRecords[index] || {},
  }));
  scored.sort((a, b) => b.score - a.score || a.index - b.index);
  return scored.map((row, idx) => ({ ...row, rank: idx + 1 }));
}
